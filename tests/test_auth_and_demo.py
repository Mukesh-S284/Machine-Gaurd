"""Comprehensive security & functional tests for auth, sessions, rate limiting, ownership isolation, and demo mode."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.main import app
from src.auth import (
    authenticate_user,
    evaluate_password_strength,
    expire_session_for_test,
    register_user,
    request_password_reset,
    revoke_session,
    validate_session,
)
from src.database import create_machine, list_machines, list_alerts
from src.demo_data import (
    get_demo_alerts,
    get_demo_dashboard_metrics,
    get_demo_detections,
    get_demo_machines,
)
from src.models import User
from src.database import session_scope


def test_registration_validation_and_argon2id_hashing(isolated_env) -> None:
    # Invalid email
    r = register_user(
        full_name="Test Eng", email="not-an-email", password="Strong!Password1", confirm_password="Strong!Password1", accepted_terms=True
    )
    assert r.ok is False and r.error_code == "invalid_email"

    # Weak password
    score, label, missing = evaluate_password_strength("abc")
    assert score <= 1 and label == "Weak" and len(missing) > 0
    r_weak = register_user(
        full_name="Test Eng", email="eng@example.com", password="weak", confirm_password="weak", accepted_terms=True
    )
    assert r_weak.ok is False and r_weak.error_code == "weak_password"

    # Mismatched passwords
    r_mis = register_user(
        full_name="Test Eng", email="eng@example.com", password="Strong!Password1", confirm_password="Strong!Password2", accepted_terms=True
    )
    assert r_mis.ok is False and r_mis.error_code == "password_mismatch"

    # Terms unchecked
    r_terms = register_user(
        full_name="Test Eng", email="eng@example.com", password="Strong!Password1", confirm_password="Strong!Password1", accepted_terms=False
    )
    assert r_terms.ok is False and r_terms.error_code == "terms_required"

    # Valid registration (email normalized + Argon2id hash never plaintext!)
    ok = register_user(
        full_name="Priya Nair",
        email="  Priya.Nair@Example.COM ",
        password="Strong!Password1",
        confirm_password="Strong!Password1",
        accepted_terms=True,
    )
    assert ok.ok is True and ok.user is not None and ok.session_token is not None
    assert ok.user["email"] == "priya.nair@example.com"

    with session_scope() as db:
        u = db.get(User, ok.user["id"])
        assert u is not None
        assert u.password_hash.startswith("$argon2id$")
        assert "Strong!Password1" not in u.password_hash

    # Duplicate email rejected (case-insensitive)
    dup = register_user(
        full_name="Priya Duplicate",
        email="priya.nair@example.com",
        password="Strong!Password1",
        confirm_password="Strong!Password1",
        accepted_terms=True,
    )
    assert dup.ok is False and dup.error_code == "duplicate_email"


def test_login_rate_limit_sessions_expiry_and_password_reset(isolated_env) -> None:
    reg = register_user(
        full_name="Alex Rivera",
        email="alex@plant.io",
        password="Safe#Machine99",
        confirm_password="Safe#Machine99",
        accepted_terms=True,
    )
    assert reg.ok is True and reg.session_token

    # Unregistered email
    miss = authenticate_user("nobody@plant.io", "Safe#Machine99")
    assert miss.ok is False and miss.error_code == "user_not_found"

    # Wrong password
    bad = authenticate_user("alex@plant.io", "WrongPass!1")
    assert bad.ok is False and bad.error_code == "invalid_credentials"

    # Correct credentials
    good = authenticate_user("ALEX@plant.io", "Safe#Machine99", remember_me=True)
    assert good.ok is True and good.session_token is not None
    assert validate_session(good.session_token)["email"] == "alex@plant.io"

    # Session revocation on logout
    assert revoke_session(good.session_token) is True
    assert validate_session(good.session_token) is None

    # Session expiration check
    tok_exp = authenticate_user("alex@plant.io", "Safe#Machine99").session_token
    assert tok_exp is not None
    expire_session_for_test(tok_exp)
    assert validate_session(tok_exp) is None

    # Non-enumerating password reset responses are identical
    ok1, msg1 = request_password_reset("alex@plant.io")
    ok2, msg2 = request_password_reset("nonexistent@plant.io")
    assert ok1 is True and ok2 is True and msg1 == msg2
    assert "no email was sent" in msg1.lower()

    # Rate limit triggers after 5 failed attempts
    for _ in range(5):
        authenticate_user("alex@plant.io", "BadPass!999")
    blocked = authenticate_user("alex@plant.io", "Safe#Machine99")
    assert blocked.ok is False and blocked.error_code == "rate_limited"


def test_user_data_isolation_and_demo_separation(isolated_env) -> None:
    u1 = register_user(full_name="User One", email="u1@mg.test", password="Strong!User1", confirm_password="Strong!User1", accepted_terms=True)
    u2 = register_user(full_name="User Two", email="u2@mg.test", password="Strong!User2", confirm_password="Strong!User2", accepted_terms=True)
    assert u1.ok and u2.ok and u1.user and u2.user

    # User 1 & User 2 can both register MTR-001 independently with zero collision or visibility leak
    m1 = create_machine(machine_code="MTR-001", name="User1 Motor", category_slug="electric_motors", owner_user_id=u1.user["id"])
    m2 = create_machine(machine_code="MTR-001", name="User2 Motor", category_slug="electric_motors", owner_user_id=u2.user["id"])

    assert [m["name"] for m in list_machines(owner_user_id=u1.user["id"])] == ["User1 Motor"]
    assert [m["name"] for m in list_machines(owner_user_id=u2.user["id"])] == ["User2 Motor"]

    # Demo dataset is strictly separate from real SQLite user records
    demo_m = get_demo_machines()
    demo_d = get_demo_detections()
    demo_a = get_demo_alerts()
    demo_k = get_demo_dashboard_metrics()
    assert len(demo_m) >= 5 and all(m["is_demo"] for m in demo_m)
    assert len(demo_d) >= 5 and all(d["is_demo"] for d in demo_d)
    assert len(demo_a) >= 2 and all(a["is_demo"] for a in demo_a)
    assert demo_k["monitored_machines"] == 0  # never fakes active mic session
    assert len(list_machines(owner_user_id=u1.user["id"])) == 1
    assert list_alerts(owner_user_id=u1.user["id"]) == []
    assert m1["id"] != m2["id"]


def test_fastapi_auth_and_scoped_machine_access(isolated_env) -> None:
    client = TestClient(app)

    # Unauthenticated /auth/me fails 401
    assert client.get("/auth/me").status_code == 401

    r1 = client.post(
        "/auth/register",
        json={
            "full_name": "API User A",
            "email": "api_a@mg.test",
            "password": "Strong!ApiUser1",
            "confirm_password": "Strong!ApiUser1",
            "accepted_terms": True,
        },
    )
    assert r1.status_code == 201
    tok_a = r1.json()["access_token"]
    hdr_a = {"Authorization": f"Bearer {tok_a}"}

    r2 = client.post(
        "/auth/register",
        json={
            "full_name": "API User B",
            "email": "api_b@mg.test",
            "password": "Strong!ApiUser2",
            "confirm_password": "Strong!ApiUser2",
            "accepted_terms": True,
        },
    )
    assert r2.status_code == 201
    hdr_b = {"Authorization": f"Bearer {r2.json()['access_token']}"}

    assert client.get("/auth/me", headers=hdr_a).json()["email"] == "api_a@mg.test"

    # User A creates machine; User B cannot read, update, or delete it
    mc = client.post(
        "/machines",
        json={"machine_code": "PRIV-1", "name": "Private Motor", "category_slug": "electric_motors"},
        headers=hdr_a,
    )
    assert mc.status_code == 201
    mid = mc.json()["id"]
    assert client.get(f"/machines/{mid}", headers=hdr_b).status_code == 404
    assert client.put(f"/machines/{mid}", json={"name": "Hijacked"}, headers=hdr_b).status_code == 404
    assert client.delete(f"/machines/{mid}", headers=hdr_b).status_code == 404
    assert client.get("/machines", headers=hdr_b).json() == []

    # Logout invalidates token immediately
    assert client.post("/auth/logout", headers=hdr_a).status_code == 200
    assert client.get("/auth/me", headers=hdr_a).status_code == 401
