"""Secure authentication, Argon2id password hashing, DB-backed rate limiting, and session management."""

from __future__ import annotations

import hashlib
import logging
import re
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from sqlalchemy import desc, func, select
from sqlalchemy.exc import IntegrityError

from src.config import config
from src.database import session_scope
from src.models import AuthSession, LoginAttempt, User, utcnow

logger = logging.getLogger("machineguard.auth")

_EMAIL_RE = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_HASHER = PasswordHasher()  # Argon2id (OWASP recommended default parameters)
# Precomputed dummy Argon2id hash for timing equalization on unknown emails
_DUMMY_HASH = _HASHER.hash("Dummy!TimingEqualizer#2026")

DEMO_BANNER_TEXT = (
    "DEMO MODE — You are exploring a demonstration workspace. Changes are not saved to a personal account."
)


@dataclass
class AuthResult:
    ok: bool
    message: str
    user: dict[str, Any] | None = None
    session_token: str | None = None
    expires_at: datetime | None = None
    error_code: str | None = None


def normalize_email(email: str) -> str:
    return (email or "").strip().lower()


def validate_email_format(email: str) -> tuple[bool, str]:
    norm = normalize_email(email)
    if not norm:
        return False, "Email address is required."
    if len(norm) > 254:
        return False, "Email address is too long."
    if not _EMAIL_RE.match(norm):
        return False, "Please enter a valid email address (e.g., engineer@company.com)."
    return True, norm


def evaluate_password_strength(password: str) -> tuple[int, str, list[str]]:
    """Return (score 0..4, label, unmet_requirements) for honest password strength feedback."""
    pw = password or ""
    missing: list[str] = []
    if len(pw) < 8:
        missing.append("At least 8 characters")
    if not re.search(r"[A-Z]", pw):
        missing.append("One uppercase letter (A-Z)")
    if not re.search(r"[a-z]", pw):
        missing.append("One lowercase letter (a-z)")
    if not re.search(r"\d", pw):
        missing.append("One number (0-9)")
    if not re.search(r"[^A-Za-z0-9]", pw):
        missing.append("One special character (!@#$%...)")

    passed = 5 - len(missing)
    if len(pw) >= 12 and passed == 5:
        return 4, "Strong", []
    if passed == 5:
        return 3, "Good", []
    if passed >= 3:
        return 2, "Fair", missing
    if len(pw) > 0:
        return 1, "Weak", missing
    return 0, "Empty", missing


def validate_password_policy(password: str) -> tuple[bool, str]:
    if not password:
        return False, "Password is required."
    if len(password) > 128:
        return False, "Password must be 128 characters or fewer."
    _score, _label, missing = evaluate_password_strength(password)
    if missing:
        return False, "Password must include: " + ", ".join(missing) + "."
    return True, ""


def hash_password(password: str) -> str:
    return _HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> tuple[bool, bool]:
    """Return (verified, needs_rehash)."""
    try:
        ok = _HASHER.verify(password_hash, password)
        return ok, _HASHER.check_needs_rehash(password_hash)
    except (VerifyMismatchError, InvalidHashError):
        return False, False


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _user_to_dict(user: User) -> dict[str, Any]:
    return {
        "id": user.id,
        "user_uid": user.user_uid,
        "full_name": user.full_name,
        "email": user.email,
        "role": user.role,
        "account_status": user.account_status,
        "email_verified": user.email_verified,
        "created_at": user.created_at,
        "updated_at": user.updated_at,
        "last_login_at": user.last_login_at,
    }


def _check_rate_limit(normalized_email: str) -> tuple[bool, str]:
    """Enforce DB-backed sliding-window login rate limiting."""
    max_attempts = max(1, int(config.auth_rate_limit_max_attempts))
    window_min = max(1, int(config.auth_rate_limit_window_min))
    cutoff = utcnow() - timedelta(minutes=window_min)
    with session_scope() as db:
        failed_count = int(
            db.scalar(
                select(func.count(LoginAttempt.id)).where(
                    LoginAttempt.identifier == normalized_email,
                    LoginAttempt.succeeded.is_(False),
                    LoginAttempt.attempted_at >= cutoff,
                )
            )
            or 0
        )
        if failed_count >= max_attempts:
            oldest = db.scalar(
                select(LoginAttempt.attempted_at)
                .where(
                    LoginAttempt.identifier == normalized_email,
                    LoginAttempt.succeeded.is_(False),
                    LoginAttempt.attempted_at >= cutoff,
                )
                .order_by(LoginAttempt.attempted_at)
                .limit(1)
            )
            wait_min = window_min
            if oldest is not None:
                ts = oldest if oldest.tzinfo else oldest.replace(tzinfo=timezone.utc)
                remaining = int((ts + timedelta(minutes=window_min) - utcnow()).total_seconds() // 60) + 1
                wait_min = max(1, min(window_min, remaining))
            return False, f"Too many failed sign-in attempts. Please wait {wait_min} minute(s) and try again."
    return True, ""


def _record_login_attempt(normalized_email: str, succeeded: bool) -> None:
    with session_scope() as db:
        db.add(LoginAttempt(identifier=normalized_email, succeeded=succeeded, attempted_at=utcnow()))


def create_session(user_id: int, *, remember_me: bool = False) -> tuple[str, datetime]:
    """Create a cryptographically random opaque session token; store only its SHA-256 hash."""
    raw_token = secrets.token_urlsafe(32)
    token_hash = _hash_token(raw_token)
    ttl = (
        timedelta(days=max(1, int(config.auth_remember_days)))
        if remember_me
        else timedelta(hours=max(1, int(config.auth_session_hours)))
    )
    now = utcnow()
    expires_at = now + ttl
    with session_scope() as db:
        db.add(
            AuthSession(
                token_hash=token_hash,
                user_id=user_id,
                remember_me=bool(remember_me),
                expires_at=expires_at,
                created_at=now,
                last_seen_at=now,
            )
        )
    return raw_token, expires_at


def validate_session(raw_token: str | None) -> dict[str, Any] | None:
    """Validate an opaque session token against SQLite auth_sessions and return user dict or None."""
    if not raw_token or not isinstance(raw_token, str) or len(raw_token) < 20:
        return None
    token_hash = _hash_token(raw_token)
    now = utcnow()
    with session_scope() as db:
        sess = db.scalar(select(AuthSession).where(AuthSession.token_hash == token_hash))
        if sess is None or sess.revoked_at is not None:
            return None
        exp = sess.expires_at if sess.expires_at.tzinfo else sess.expires_at.replace(tzinfo=timezone.utc)
        if exp <= now:
            return None
        user = db.get(User, sess.user_id)
        if user is None or user.account_status != "active":
            return None
        last_seen = sess.last_seen_at
        if last_seen is None:
            sess.last_seen_at = now
        else:
            ls_aware = last_seen if last_seen.tzinfo else last_seen.replace(tzinfo=timezone.utc)
            if (now - ls_aware).total_seconds() >= 300:
                sess.last_seen_at = now
        return {
            **_user_to_dict(user),
            "session_expires_at": exp,
            "remember_me": sess.remember_me,
        }


def revoke_session(raw_token: str | None) -> bool:
    """Invalidate a session server-side immediately on logout."""
    if not raw_token:
        return False
    token_hash = _hash_token(raw_token)
    with session_scope() as db:
        sess = db.scalar(select(AuthSession).where(AuthSession.token_hash == token_hash))
        if sess is None:
            return False
        sess.revoked_at = utcnow()
        return True


def register_user(
    *,
    full_name: str,
    email: str,
    password: str,
    confirm_password: str,
    accepted_terms: bool,
    remember_me: bool = False,
) -> AuthResult:
    """Validate inputs, hash password with Argon2id, persist user, and open a session if allowed."""
    clean_name = (full_name or "").strip()
    if len(clean_name) < 2:
        return AuthResult(False, "Full name must be at least 2 characters.", error_code="invalid_name")
    if len(clean_name) > 128:
        return AuthResult(False, "Full name must be 128 characters or fewer.", error_code="invalid_name")

    ok_email, email_or_err = validate_email_format(email)
    if not ok_email:
        return AuthResult(False, email_or_err, error_code="invalid_email")
    norm_email = email_or_err

    ok_pw, pw_err = validate_password_policy(password)
    if not ok_pw:
        return AuthResult(False, pw_err, error_code="weak_password")

    if password != confirm_password:
        return AuthResult(False, "Passwords do not match.", error_code="password_mismatch")

    if not accepted_terms:
        return AuthResult(False, "You must accept the Terms of Use and Privacy Policy to continue.", error_code="terms_required")

    pw_hash = hash_password(password)
    require_verify = bool(config.auth_require_email_verification)
    initial_status = "pending_verification" if require_verify else "active"
    now = utcnow()

    with session_scope() as db:
        existing = db.scalar(select(User.id).where(User.email == norm_email))
        if existing is not None:
            return AuthResult(False, "An account with this email address is already registered.", error_code="duplicate_email")
        user = User(
            user_uid=str(uuid.uuid4()),
            full_name=clean_name,
            email=norm_email,
            password_hash=pw_hash,
            role="user",
            account_status=initial_status,
            email_verified=False,
            terms_accepted_at=now,
            created_at=now,
            updated_at=now,
            last_login_at=now if not require_verify else None,
        )
        db.add(user)
        try:
            db.flush()
        except IntegrityError:
            return AuthResult(False, "An account with this email address is already registered.", error_code="duplicate_email")
        db.refresh(user)
        user_dict = _user_to_dict(user)

    if require_verify:
        return AuthResult(
            True,
            "Account created, but email verification is enabled and requires a configured SMTP delivery service before sign-in.",
            user=user_dict,
            error_code="verification_required",
        )

    token, exp = create_session(user_dict["id"], remember_me=remember_me)
    return AuthResult(
        True,
        "Account created successfully. Welcome to MachineGuard AI!",
        user=user_dict,
        session_token=token,
        expires_at=exp,
    )


def authenticate_user(email: str, password: str, *, remember_me: bool = False) -> AuthResult:
    """Authenticate an existing account with Argon2id verification and rate limiting."""
    ok_email, email_or_err = validate_email_format(email)
    if not ok_email:
        return AuthResult(False, email_or_err, error_code="invalid_email")
    norm_email = email_or_err

    if not password:
        return AuthResult(False, "Password is required.", error_code="missing_password")

    allowed, limit_msg = _check_rate_limit(norm_email)
    if not allowed:
        return AuthResult(False, limit_msg, error_code="rate_limited")

    with session_scope() as db:
        user = db.scalar(select(User).where(User.email == norm_email))
        if user is None:
            # Equalize timing with a dummy Argon2id check
            verify_password(_DUMMY_HASH, password)
            _record_login_attempt(norm_email, False)
            return AuthResult(
                False,
                "No account is registered with that email address. Please create an account first.",
                error_code="user_not_found",
            )

        if user.account_status == "pending_verification":
            _record_login_attempt(norm_email, False)
            return AuthResult(
                False,
                "This account is pending email verification. Contact your administrator once SMTP delivery is configured.",
                error_code="pending_verification",
            )
        if user.account_status != "active":
            _record_login_attempt(norm_email, False)
            return AuthResult(
                False,
                "This account has been disabled. Please contact your workspace administrator.",
                error_code="account_disabled",
            )

        ok, needs_rehash = verify_password(user.password_hash, password)
        if not ok:
            _record_login_attempt(norm_email, False)
            return AuthResult(False, "Incorrect password. Please double-check your credentials.", error_code="invalid_credentials")

        if needs_rehash:
            user.password_hash = hash_password(password)
        user.last_login_at = utcnow()
        db.flush()
        db.refresh(user)
        user_dict = _user_to_dict(user)

    _record_login_attempt(norm_email, True)
    token, exp = create_session(user_dict["id"], remember_me=remember_me)
    return AuthResult(
        True,
        f"Welcome back, {user_dict['full_name']}!",
        user=user_dict,
        session_token=token,
        expires_at=exp,
    )


def request_password_reset(email: str) -> tuple[bool, str]:
    """Non-enumerating password reset handler. Never claims an email was sent without SMTP."""
    ok_email, msg_or_email = validate_email_format(email)
    if not ok_email:
        return False, msg_or_email
    # Deliberately identical response whether or not the email exists (prevents user enumeration)
    return (
        True,
        "If an account matches that address, password reset requires a configured SMTP email service. "
        "No email was sent from this environment because outbound email delivery is not configured.",
    )


def expire_session_for_test(raw_token: str) -> None:
    """Helper used exclusively in tests to simulate an expired server-side session."""
    token_hash = _hash_token(raw_token)
    with session_scope() as db:
        sess = db.scalar(select(AuthSession).where(AuthSession.token_hash == token_hash))
        if sess is not None:
            sess.expires_at = utcnow() - timedelta(seconds=5)


def make_demo_user() -> dict[str, Any]:
    """Return an ephemeral demo user descriptor (never stored in SQLite users table)."""
    return {
        "id": None,
        "user_uid": "demo-ephemeral",
        "full_name": "Demo Visitor",
        "email": "demo@sandbox.local",
        "role": "demo",
        "account_status": "demo",
        "email_verified": False,
    }


def list_user_sessions(user_id: int) -> list[dict[str, Any]]:
    with session_scope() as db:
        rows = db.scalars(
            select(AuthSession)
            .where(AuthSession.user_id == user_id)
            .order_by(desc(AuthSession.created_at))
            .limit(20)
        ).all()
        return [
            {
                "id": r.id,
                "remember_me": r.remember_me,
                "created_at": r.created_at,
                "expires_at": r.expires_at,
                "revoked_at": r.revoked_at,
                "last_seen_at": r.last_seen_at,
            }
            for r in rows
        ]
