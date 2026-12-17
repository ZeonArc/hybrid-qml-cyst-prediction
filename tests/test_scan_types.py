"""Several scan types (modality + organ + label set), one model each, selected with ?scan_type=."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from backend import config, scan_types
from backend.main import create_app
from backend.qml_architecture import CheckpointError, HybridCystQNN, load_checkpoint, save_checkpoint
from backend.scan_types import DEFAULT_SCAN_TYPE, KINDS, SCAN_TYPES, ScanType, get_scan_type
from backend.schemas import ModelInfoResponse, ScanTypeStatus
from tests.conftest import fast_cfg, image_bytes, synthetic_image
from tests.test_api import FRONTEND_TYPES, ORIGIN, _model_fields, _ts_property_names, make_settings


# ------------------------------------------------------------------ registry
def test_registry_is_consistent():
    assert DEFAULT_SCAN_TYPE in SCAN_TYPES
    for key, s in SCAN_TYPES.items():
        assert s.key == key
        assert len(s.class_names) == len(s.display_names) == len(s.short_names) == len(s.kinds) >= 2
        assert len(set(s.class_names)) == len(s.class_names), f"{key}: duplicate folder names"
        assert set(s.kinds) <= set(KINDS)
    # every model has its own checkpoint, so a model is never served for another scan type
    paths = [s.checkpoint_path for s in SCAN_TYPES.values()]
    assert len(set(paths)) == len(paths)


def test_kidney_scan_type_keeps_the_original_classes_and_paths():
    s = get_scan_type(None)
    assert s.key == "kidney_ct"
    assert s.class_names == config.CLASS_NAMES and s.display_names == config.CLASS_DISPLAY_NAMES
    assert s.checkpoint_path == config.DEFAULT_CHECKPOINT and s.data_dir == config.DATASET_DIR


def test_unknown_scan_type_is_rejected():
    with pytest.raises(KeyError):
        get_scan_type("brain_mri_nonexistent")


def test_bad_registry_entry_is_rejected():
    base = get_scan_type(None)
    with pytest.raises(ValueError):
        dataclasses.replace(base, key="x", kinds=("normal", "cyst"))          # length mismatch
    with pytest.raises(ValueError):
        dataclasses.replace(base, key="x", kinds=("normal", "cyst", "weird"))  # unknown kind


def test_checkpoint_is_refused_for_a_different_scan_type(tmp_path, smoke_checkpoint):
    """A 3-class kidney checkpoint must never be served as the 2-class PCOS model."""
    with pytest.raises(CheckpointError):
        load_checkpoint(smoke_checkpoint, expected_class_names=SCAN_TYPES["ovary_us_pcos"].class_names)


# ------------------------------------------------------------------ API
@pytest.fixture()
def two_model_client(tmp_path, smoke_checkpoint, monkeypatch):
    """Kidney model from settings + a tiny 2-class PCOS model; the 8-class ovarian model stays untrained."""
    pcos = SCAN_TYPES["ovary_us_pcos"]
    torch.manual_seed(1)
    model = HybridCystQNN(dataclasses.replace(fast_cfg(), num_classes=2)).eval()
    ckpt = tmp_path / "pcos.pth"
    save_checkpoint(ckpt, model, class_names=pcos.class_names, provenance="unit test", is_smoke_test=True)
    monkeypatch.setitem(SCAN_TYPES, "ovary_us_pcos", dataclasses.replace(
        pcos, checkpoint_path=ckpt, eval_report_path=tmp_path / "none.json"))
    otu = SCAN_TYPES["ovary_us_otu"]
    monkeypatch.setitem(SCAN_TYPES, "ovary_us_otu", dataclasses.replace(
        otu, checkpoint_path=tmp_path / "missing.pth", eval_report_path=tmp_path / "none.json"))
    with TestClient(create_app(make_settings(smoke_checkpoint, max_upload_mb=1))) as c:
        yield c


def test_scan_types_endpoint_lists_readiness(two_model_client):
    body = two_model_client.get("/api/v1/scan-types").json()
    by_key = {s["key"]: s for s in body}
    assert set(by_key) == set(SCAN_TYPES)
    assert by_key["kidney_ct"]["model_ready"] and by_key["kidney_ct"]["is_default"]
    assert by_key["ovary_us_pcos"]["model_ready"]
    assert not by_key["ovary_us_otu"]["model_ready"] and by_key["ovary_us_otu"]["detail"]
    assert by_key["ovary_us_pcos"]["modality"] == "Ultrasound"


def test_predict_uses_the_selected_scan_types_classes(two_model_client):
    files = {"file": ("u.png", image_bytes(synthetic_image(64, seed=3)), "image/png")}
    r = two_model_client.post("/api/v1/predict?scan_type=ovary_us_pcos&gradcam=false", files=files)
    assert r.status_code == 200, r.text
    body = r.json()
    assert list(body["class_probabilities"]) == list(SCAN_TYPES["ovary_us_pcos"].display_names)
    assert body["diagnosis"] in SCAN_TYPES["ovary_us_pcos"].display_names
    # default (no scan_type) is still the kidney CT model
    r2 = two_model_client.post("/api/v1/predict?gradcam=false", files=files)
    assert list(r2.json()["class_probabilities"]) == list(config.CLASS_DISPLAY_NAMES)


def test_untrained_scan_type_answers_503_and_unknown_404(two_model_client):
    files = {"file": ("u.png", image_bytes(synthetic_image(64, seed=4)), "image/png")}
    assert two_model_client.post("/api/v1/predict?scan_type=ovary_us_otu", files=files).status_code == 503
    assert two_model_client.post("/api/v1/predict?scan_type=nope", files=files).status_code == 404
    assert two_model_client.get("/api/v1/model-info?scan_type=nope").status_code == 404


def test_model_info_reports_the_scan_type(two_model_client):
    info = two_model_client.get("/api/v1/model-info?scan_type=ovary_us_pcos").json()
    assert info["scan_type"]["key"] == "ovary_us_pcos" and info["classes"] == list(SCAN_TYPES["ovary_us_pcos"].display_names)
    assert two_model_client.get("/api/v1/model-info").json()["scan_type"]["key"] == DEFAULT_SCAN_TYPE


def test_typescript_types_cover_scan_type_fields():
    if not FRONTEND_TYPES.exists():
        pytest.skip("frontend/src/types/prediction.ts not present")
    ts_names = _ts_property_names(FRONTEND_TYPES.read_text(encoding="utf-8"))
    missing = (_model_fields(ScanTypeStatus) | _model_fields(ModelInfoResponse)) - ts_names
    assert not missing, f"TypeScript types are missing backend fields: {sorted(missing)}"


# ------------------------------------------------------------------ training for a non-kidney scan type
def test_training_a_two_class_scan_type_end_to_end(tmp_path):
    """Plumbing only (synthetic images): data folders, model width, checkpoint and report follow the scan type."""
    from backend.evaluate import save_evaluation  # noqa: F401  (import check)
    from backend.train_hybrid import TrainConfig, run_training

    scan = SCAN_TYPES["ovary_us_pcos"]
    root = tmp_path / "data"
    n = 0
    for split, k in {"train": 6, "val": 3, "test": 3}.items():
        for label, name in enumerate(scan.class_names):
            folder = root / split / name
            folder.mkdir(parents=True)
            for _ in range(k):
                n += 1
                synthetic_image(label, seed=n, size=64).save(folder / f"{name}_{n:03d}.png")
    ckpt = tmp_path / "pcos.pth"
    cfg = TrainConfig(data_dir=root, scan_type=scan.key, epochs=1, batch_size=4, out_dir=tmp_path / "out",
                      checkpoint_path=ckpt, device="cpu", smoke_test=True,
                      model=dataclasses.replace(fast_cfg(), num_classes=scan.num_classes))
    result = run_training(cfg)
    assert result["test"]["class_names"] == list(scan.class_names)
    model, meta = load_checkpoint(ckpt, expected_class_names=scan.class_names)
    assert meta["class_names"] == list(scan.class_names) and model.cfg.num_classes == 2


def test_training_refuses_a_model_width_that_does_not_match_the_scan_type(tmp_path):
    from backend.train_hybrid import TrainConfig, run_training

    cfg = TrainConfig(data_dir=tmp_path, scan_type="ovary_us_otu", epochs=1, device="cpu", model=fast_cfg())
    with pytest.raises(RuntimeError, match="classes"):
        run_training(cfg)


# ------------------------------------------------------------------ dataset importers
def _fake_otu(root: Path, n_train: int = 24, n_test: int = 8) -> Path:
    from PIL import Image

    (root / "images").mkdir(parents=True)
    (root / "annotations").mkdir()
    train, test = [], []
    for i in range(n_train + n_test):
        Image.new("RGB", (8, 8), (i, i, i)).save(root / "images" / f"{i}.JPG")
        Image.new("RGB", (8, 8)).save(root / "annotations" / f"{i}.PNG")  # masks must be ignored
        (train if i < n_train else test).append(f"{i}.JPG {i % 8}")
    (root / "train_cls.txt").write_text("\n".join(train))
    (root / "val_cls.txt").write_text("\n".join(test))
    return root


def test_mmotu_official_split_keeps_released_test_set_and_stratifies_val(tmp_path):
    from backend.import_datasets import split_mmotu_official

    src = _fake_otu(tmp_path / "OTU_2d")
    summary = split_mmotu_official(src, tmp_path / "out", val_fraction=0.25, seed=0)
    c = summary["counts"]
    assert sum(c["test"].values()) == 8 and sum(c["train"].values()) + sum(c["val"].values()) == 24
    assert all(c["val"][name] >= 1 for name in SCAN_TYPES["ovary_us_otu"].class_names)
    files = {s: {p.name for p in (tmp_path / "out" / s).rglob("*.JPG")} for s in ("train", "val", "test")}
    assert not (files["train"] & files["test"]) and not (files["val"] & files["test"]) and not (files["train"] & files["val"])
    assert files["test"] == {f"{i}.JPG" for i in range(24, 32)}


def test_pcos_import_maps_kaggle_folders_and_keeps_both_copies(tmp_path):
    from PIL import Image

    from backend.import_datasets import import_pcos

    src = tmp_path / "pcos"
    for split in ("train", "test"):
        for c in ("infected", "notinfected"):
            (src / "data" / split / c).mkdir(parents=True)
            Image.new("RGB", (8, 8)).save(src / "data" / split / c / "img_1.jpg")
    counts = import_pcos(src, tmp_path / "out")
    assert counts == {"PCOS": 2, "Normal": 2}  # copies kept; prepare_dataset merges them by content hash
