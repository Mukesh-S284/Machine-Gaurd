"""Integration tests for model registry compatibility, unavailable model handling, and upload-to-prediction."""

from __future__ import annotations

from src.alerts import maybe_create_alert
from src.database import create_machine, list_alerts
from src.model_registry import get_category_model_status, load_model_for_category
from src.prediction import analyze_uploaded_wav, predict_audio_array
from tests.conftest import make_sine_signal, make_wav_bytes


def test_model_unavailable_handled_honestly(isolated_env) -> None:
    status = get_category_model_status("compressors")
    assert status["available"] is False
    assert status["status"] == "Training Required"

    sig = make_sine_signal(220.0, 2.0, 16000)
    res = predict_audio_array(sig, 16000, "compressors")
    assert res.model_available is False
    assert res.prediction == "Model Unavailable"
    assert res.confidence is None


def test_full_upload_to_prediction_pipeline(isolated_env, trained_test_model) -> None:
    machine = create_machine(machine_code="FAN-101", name="Test Cooling Fan", category_slug="fans_blowers")
    bundle, msg = load_model_for_category("fans_blowers")
    assert bundle is not None, msg

    normal_wav = make_wav_bytes(make_sine_signal(180.0, 2.0, 16000, noise_std=0.005, seed=1), 16000)
    res_n, meta_n, _ = analyze_uploaded_wav(
        normal_wav,
        "fan_normal.wav",
        category_slug="fans_blowers",
        machine_id=machine["id"],
        machine_code=machine["machine_code"],
        persist=True,
    )
    assert res_n.model_available is True
    assert res_n.prediction == "Normal"
    assert res_n.saved_detection is not None
    assert meta_n.duration_sec >= 1.99

    abnormal_wav = make_wav_bytes(make_sine_signal(1850.0, 2.0, 16000, noise_std=0.25, seed=99), 16000)
    res_a, _meta_a, _ = analyze_uploaded_wav(
        abnormal_wav,
        "fan_abnormal.wav",
        category_slug="fans_blowers",
        machine_id=machine["id"],
        machine_code=machine["machine_code"],
        persist=True,
    )
    assert res_a.prediction == "Abnormal"
    assert res_a.created_alert is not None
    assert res_a.confidence_is_calibrated is False

    # Cooldown prevents duplicate alert on immediate repeat
    dup = maybe_create_alert(
        machine_id=machine["id"],
        machine_code=machine["machine_code"],
        category_slug="fans_blowers",
        detection_id=res_a.saved_detection["id"],
        prediction="Abnormal",
        confidence=0.95,
        anomaly_score=0.95,
        cooldown_sec=300,
    )
    assert dup is None
    assert len(list_alerts(machine_id=machine["id"])) == 1


def test_unevaluated_model_blocked_from_predictions(isolated_env, trained_test_model) -> None:
    import json
    from pathlib import Path
    from src.model_registry import clear_model_cache

    meta_path = Path(trained_test_model["registry"]["metadata_path"])
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["evaluation_completed"] = False
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    clear_model_cache()

    status = get_category_model_status("fans_blowers")
    assert status["available"] is False
    assert status["status"] == "Evaluation Required"

    res = predict_audio_array(make_sine_signal(220.0, 2.0, 16000), 16000, "fans_blowers")
    assert res.model_available is False
    assert res.prediction == "Model Unavailable"


def test_schema_mismatch_model_flagged_eval_required(isolated_env, trained_test_model) -> None:
    import json
    from pathlib import Path
    from src.model_registry import clear_model_cache

    meta_path = Path(trained_test_model["registry"]["metadata_path"])
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["feature_names"] = ["tampered_feature_0"]
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    clear_model_cache()

    status = get_category_model_status("fans_blowers")
    assert status["available"] is False
    assert status["status"] == "Evaluation Required"
    assert "mismatch" in status["message"].lower()


def test_missing_registered_artifact_reports_unavailable(isolated_env, trained_test_model) -> None:
    from pathlib import Path
    from src.model_registry import clear_model_cache

    Path(trained_test_model["artifact"]).unlink()
    clear_model_cache()

    status = get_category_model_status("fans_blowers")
    assert status["available"] is False
    assert status["status"] == "Model Not Available"
