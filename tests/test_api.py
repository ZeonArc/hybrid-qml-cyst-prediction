"""API behaviour: validation, error codes, readiness, Grad-CAM payload, CORS, frontend contract."""
from __future__ import annotations

import base64
import io
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend import config
from backend.config import Settings
from backend.main import create_app
from backend.schemas import PredictionResponse
from tests.conftest import image_bytes, synthetic_image

FRONTEND_TYPES = Path(__file__).resolve().parent.parent / "frontend" / "src" / "types" / "prediction.ts"
ORIGIN = "http://localhost:5173"


def make_settings(checkpoint: Path, **kw) -> Settings:
    base = dict(checkpoint_path=checkpoint, max_upload_mb=0.05, cors_origins=(ORIGIN,), device="cpu",
                gradcam_default=True, log_level="WARNING")
    base.update(kw)
    return Settings(**base)


@pytest.fixture(scope="module")
def client(smoke_checkpoint):
    with TestClient(create_app(make_settings(smoke_checkpoint, max_upload_mb=1))) as c:
        yield c


@pytest.fixture()
def small_limit_client(smoke_checkpoint):
    with TestClient(create_app(make_settings(smoke_checkpoint, max_upload_mb=0.05))) as c:
        yield c


@pytest.fixture()
def no_model_client(tmp_path):
    with TestClient(create_app(make_settings(tmp_path / "missing.pth"))) as c:
        yield c


def post(client, data: bytes, name="scan.png", ctype="image/png", field="file", **params):
    return client.post("/api/v1/predict", files={field: (name, data, ctype)}, params=params)


def png(label=1, size=96) -> bytes:
    return image_bytes(synthetic_image(label, size=size), "PNG")


# ------------------------------------------------------------------ info endpoints
def test_root_and_health(client):
    assert client.get("/").json()["service"].startswith("Hybrid QML")
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_ready"] is True and h["detail"] is None


def test_model_info_reports_architecture_and_smoke_flag(client):
    info = client.get("/api/v1/model-info").json()
    assert info["classes"] == list(config.CLASS_DISPLAY_NAMES)
    assert info["architecture"]["n_qubits"] == 4 and info["architecture"]["n_layers"] == 3
    assert info["parameters"]["quantum_circuit"] == 36
    assert info["checkpoint"]["is_smoke_test"] is True
    assert "dicom" in info["supported_formats"]


# ------------------------------------------------------------------ prediction
def test_predict_png_returns_full_contract(client):
    r = post(client, png())
    assert r.status_code == 200, r.text
    body = r.json()
    PredictionResponse(**body)  # schema-valid
    assert body["diagnosis"] in config.CLASS_DISPLAY_NAMES
    assert body["diagnosis"] == config.CLASS_DISPLAY_NAMES[body["class_index"]]
    probs = body["class_probabilities"]
    assert list(probs) == list(config.CLASS_DISPLAY_NAMES)
    assert sum(probs.values()) == pytest.approx(100, abs=0.1)
    assert body["confidence_percent"] == pytest.approx(max(probs.values()))
    q = body["quantum_telemetry"]
    assert q["num_qubits"] == 4 and q["num_layers"] == 3
    assert len(q["encoding_angles_rad"]) == len(q["pauli_z_expectations"]) == 4
    assert all(abs(a) <= np.pi + 1e-3 for a in q["encoding_angles_rad"])
    assert all(-1 <= z <= 1 for z in q["pauli_z_expectations"])
    assert body["inference_latency_ms"] > 0
    assert body["is_smoke_test_checkpoint"] is True
    assert r.headers["cache-control"] == "no-store"


def test_gradcam_payload_is_a_valid_png_data_uri(client):
    body = post(client, png()).json()
    for key in ("gradcam_image_base64", "preprocessed_image_base64"):
        uri = body[key]
        assert uri.startswith("data:image/png;base64,")
        img = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
        assert img.format == "PNG" and img.size == (224, 224)
    assert body["gradcam_error"] is None


def test_gradcam_can_be_disabled(client):
    body = post(client, png(), gradcam="false").json()
    assert body["gradcam_image_base64"] is None and body["preprocessed_image_base64"]


def test_jpeg_and_grayscale_accepted(client):
    jpg = image_bytes(synthetic_image(2), "JPEG")
    assert post(client, jpg, "a.jpg", "image/jpeg").status_code == 200
    gray = image_bytes(synthetic_image(0).convert("L"), "PNG")
    assert post(client, gray).status_code == 200


def test_filename_and_mime_type_are_not_trusted(client):
    assert post(client, png(), name="weird.txt", ctype="text/plain").status_code == 200
    assert post(client, b"not an image at all", name="x.png", ctype="image/png").status_code == 415


def test_dicom_upload(client):
    from tests.test_preprocessing import _dicom_bytes

    r = post(client, _dicom_bytes(np.full((48, 48), 1064, dtype=np.uint16)), "s.dcm", "application/dicom")
    assert r.status_code == 200, r.text


# ------------------------------------------------------------------ validation errors
def test_corrupt_image_422(client):
    good = png()
    r = post(client, good[: len(good) // 2])
    assert r.status_code == 422 and "detail" in r.json()
    assert "Traceback" not in r.text


def test_empty_file_400(client):
    assert post(client, b"").status_code == 400


def test_missing_or_wrongly_named_field_422(client):
    assert client.post("/api/v1/predict").status_code == 422
    assert post(client, png(), field="image").status_code == 422


def test_oversized_upload_413_from_content_length_middleware(small_limit_client):
    # limit is 0.05 MB (52 428 B); a 400 kB body is rejected before the handler runs
    noise = np.random.default_rng(0).integers(0, 255, (400, 400, 3), dtype=np.uint8)
    big = image_bytes(Image.fromarray(noise), "PNG")
    assert len(big) > 300_000
    r = post(small_limit_client, big)
    assert r.status_code == 413 and "too large" in r.json()["detail"].lower()


def test_oversized_upload_413_from_handler_check(small_limit_client):
    # between the limit and limit + multipart slack: only the handler's real-size check catches it
    r = post(small_limit_client, b"\x89PNG\r\n\x1a\n" + b"\0" * 60_000)
    assert r.status_code == 413


def test_upload_just_under_limit_is_not_rejected_for_size(small_limit_client):
    assert post(small_limit_client, png(size=64)).status_code == 200


def test_error_messages_do_not_leak_paths_or_stack_traces(client):
    r = post(client, b"\x89PNG\r\n\x1a\n" + b"junk" * 50)
    assert r.status_code == 422
    assert "\\" not in r.text and "Traceback" not in r.text and ".py" not in r.text


# ------------------------------------------------------------------ readiness
def test_missing_checkpoint_gives_503_not_random_predictions(no_model_client):
    h = no_model_client.get("/health").json()
    assert h["status"] == "ok" and h["model_ready"] is False and "not found" in h["detail"].lower()
    r = post(no_model_client, png())
    assert r.status_code == 503 and "not ready" in r.json()["detail"].lower()
    assert no_model_client.get("/api/v1/model-info").json()["model_ready"] is False


def test_corrupt_checkpoint_keeps_server_up_but_not_ready(tmp_path):
    bad = tmp_path / "bad.pth"
    bad.write_bytes(b"garbage")
    with TestClient(create_app(make_settings(bad))) as c:
        assert c.get("/health").json()["model_ready"] is False
        assert post(c, png()).status_code == 503


# ------------------------------------------------------------------ CORS
def test_cors_allows_configured_origin_only(client):
    ok = client.options("/api/v1/predict", headers={"Origin": ORIGIN, "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == ORIGIN
    bad = client.options("/api/v1/predict", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


# ------------------------------------------------------------------ frontend contract
def _ts_property_names(source: str) -> set[str]:
    return set(re.findall(r"^\s*(\w+)\??\s*:", source, flags=re.MULTILINE))


def _model_fields(model) -> set[str]:
    names = set(model.model_fields)
    for f in model.model_fields.values():
        for arg in [f.annotation, *getattr(f.annotation, "__args__", ())]:
            if hasattr(arg, "model_fields"):
                names |= _model_fields(arg)
    return names


def test_typescript_types_cover_every_backend_response_field():
    if not FRONTEND_TYPES.exists():
        pytest.skip("frontend/src/types/prediction.ts not present")
    ts_names = _ts_property_names(FRONTEND_TYPES.read_text(encoding="utf-8"))
    missing = _model_fields(PredictionResponse) - ts_names
    assert not missing, f"TypeScript types are missing backend fields: {sorted(missing)}"


# ------------------------------------------------------------------ held-out evaluation in model-info
def _report(accuracy: float, f1: float) -> dict:
    rep = {n: {"precision": 0.5, "recall": 0.4, "f1-score": 0.45, "support": 10} for n in config.CLASS_NAMES}
    return {"class_names": list(config.CLASS_NAMES), "n_samples": 30, "accuracy": accuracy, "f1_macro": f1,
            "roc_auc_ovr_macro": 0.8, "roc_auc_per_class": {n: 0.8 for n in config.CLASS_NAMES},
            "classification_report": rep, "confusion_matrix": [[4, 3, 3], [3, 4, 3], [3, 3, 4]]}


@pytest.fixture()
def evaluated_checkpoint(tmp_path, tiny_model):
    from backend.qml_architecture import save_checkpoint

    path = tmp_path / "evaluated.pth"
    save_checkpoint(path, tiny_model, metrics={"test": {"accuracy": 0.4, "f1_macro": 0.45}}, provenance="unit-test")
    return path


def test_model_info_serves_evaluation_matching_the_checkpoint(tmp_path, evaluated_checkpoint):
    import json

    report = tmp_path / "metrics.json"
    report.write_text(json.dumps(_report(0.4, 0.45)), encoding="utf-8")
    with TestClient(create_app(make_settings(evaluated_checkpoint, eval_report_path=report))) as c:
        ev = c.get("/api/v1/model-info").json()["evaluation"]
    assert ev["n_samples"] == 30 and ev["accuracy"] == 0.4
    assert [p["class_name"] for p in ev["per_class"]] == list(config.CLASS_DISPLAY_NAMES)
    assert ev["per_class"][2]["recall"] == 0.4 and len(ev["confusion_matrix"]) == 3


def test_model_info_refuses_evaluation_from_another_model(tmp_path, evaluated_checkpoint):
    import json

    report = tmp_path / "metrics.json"
    report.write_text(json.dumps(_report(0.9, 0.88)), encoding="utf-8")  # numbers of a different model
    with TestClient(create_app(make_settings(evaluated_checkpoint, eval_report_path=report))) as c:
        info = c.get("/api/v1/model-info").json()
    assert info["evaluation"] is None and "does not match" in info["evaluation_note"]


def test_model_info_without_report_explains_why(tmp_path, evaluated_checkpoint):
    with TestClient(create_app(make_settings(evaluated_checkpoint, eval_report_path=tmp_path / "none.json"))) as c:
        info = c.get("/api/v1/model-info").json()
    assert info["evaluation"] is None and info["evaluation_note"]
