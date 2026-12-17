"""Model construction, shapes, bounds, gradients, checkpoints and Grad-CAM."""
from __future__ import annotations

import base64
import copy
import io
import math

import numpy as np
import pennylane as qml
import pytest
import torch
from PIL import Image

from backend import config
from backend.gradcam_utils import (
    GradCamError,
    compute_gradcam,
    encode_png_base64,
    generate_gradcam_base64,
    overlay_heatmap,
)
from backend.qml_architecture import (
    CheckpointError,
    HybridCystQNN,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)
from backend.config import ModelConfig
from tests.conftest import fast_cfg


def batch(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, 224, 224, generator=g)


# ------------------------------------------------------------------ shapes / bounds
@pytest.mark.parametrize("bs", [1, 3])
def test_forward_shapes_batch_one_and_many(tiny_model, bs):
    logits, z, angles = tiny_model(batch(bs))
    assert logits.shape == (bs, 3)
    assert z.shape == (bs, 4)
    assert angles.shape == (bs, 4)
    assert all(t.dtype == torch.float32 for t in (logits, z, angles))


def test_expectation_values_and_angles_are_bounded(tiny_model):
    _, z, angles = tiny_model(batch(4))
    assert torch.all(z >= -1 - 1e-5) and torch.all(z <= 1 + 1e-5)
    assert torch.all(angles.abs() <= math.pi + 1e-5)


def test_quantum_parameter_count_is_36_and_shapes(tiny_model):
    assert count_parameters(tiny_model)["quantum_circuit"] == 36
    assert tuple(tiny_model.quantum_layer.layer.weights.shape) == (3, 4, 3)


@pytest.mark.parametrize("n_qubits,n_layers", [(2, 1), (4, 2), (6, 1), (8, 1)])
def test_qubit_and_depth_configurations(n_qubits, n_layers):
    model = HybridCystQNN(fast_cfg(n_qubits=n_qubits, n_layers=n_layers)).eval()
    logits, z, angles = model(batch(2))
    assert z.shape == (2, n_qubits) and angles.shape == (2, n_qubits) and logits.shape == (2, 3)
    assert tuple(model.quantum_layer.layer.weights.shape) == (n_layers, n_qubits, 3)
    assert model.classifier.in_features == n_qubits


def test_single_linear_bottleneck_matches_spec_section_4_1():
    model = HybridCystQNN(fast_cfg(bottleneck_hidden=0)).eval()
    assert isinstance(model.bottleneck[0], torch.nn.Linear) and model.bottleneck[0].out_features == 4
    assert model(batch(1))[0].shape == (1, 3)


def test_classical_head_baseline_shares_the_bottleneck():
    model = HybridCystQNN(fast_cfg(head="classical")).eval()
    assert model.quantum_layer is None
    logits, feats, angles = model(batch(2))
    assert logits.shape == (2, 3)
    assert torch.allclose(feats, angles / math.pi)


def test_invalid_head_rejected():
    with pytest.raises(ValueError):
        HybridCystQNN(fast_cfg(head="nope"))


def test_hadamard_encoding_behaviour_matches_documentation():
    """<Z> after H+RY(theta) is -sin(theta); without H it is cos(theta) (see qml_architecture docstring)."""
    dev = qml.device("default.qubit", wires=1)

    @qml.qnode(dev)
    def with_h(t):
        qml.Hadamard(0)
        qml.RY(t, 0)
        return qml.expval(qml.PauliZ(0))

    @qml.qnode(dev)
    def without_h(t):
        qml.RY(t, 0)
        return qml.expval(qml.PauliZ(0))

    for t in (-2.0, -0.5, 0.0, 1.0, 3.0):
        assert float(with_h(t)) == pytest.approx(-math.sin(t), abs=1e-7)
        assert float(without_h(t)) == pytest.approx(math.cos(t), abs=1e-7)


# ------------------------------------------------------------------ training behaviour
def test_gradient_flow_reaches_quantum_and_layer4_but_not_frozen_layers():
    model = HybridCystQNN(fast_cfg()).train()
    x, y = batch(4), torch.tensor([0, 1, 2, 0])
    loss = torch.nn.functional.cross_entropy(model(x)[0], y)
    loss.backward()
    assert torch.isfinite(loss)
    q = model.quantum_layer.layer.weights.grad
    assert q is not None and torch.isfinite(q).all() and q.abs().sum() > 0
    for name in ("classifier.weight", "bottleneck.0.weight", "backbone.layer4.1.conv2.weight"):
        g = dict(model.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0, name
    assert model.backbone.layer1[0].conv1.weight.grad is None  # frozen


def test_loss_decreases_on_a_fixed_batch():
    torch.manual_seed(1)
    model = HybridCystQNN(fast_cfg()).train()
    x, y = batch(6, seed=3), torch.tensor([0, 1, 2, 0, 1, 2])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    losses = []
    for _ in range(12):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x)[0], y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_frozen_backbone_batchnorm_stays_in_eval_mode():
    model = HybridCystQNN(fast_cfg()).train()
    assert model.backbone.bn1.training is False
    assert model.backbone.layer2[0].bn1.training is False
    assert model.backbone.layer4[0].bn1.training is True
    before = model.backbone.bn1.running_mean.clone()
    model(batch(2))
    assert torch.equal(before, model.backbone.bn1.running_mean)


# ------------------------------------------------------------------ checkpoints
def test_checkpoint_roundtrip_preserves_outputs(tmp_path, tiny_model):
    path = tmp_path / "m.pth"
    save_checkpoint(path, tiny_model, provenance="unit-test", is_smoke_test=True)
    loaded, meta = load_checkpoint(path)
    x = batch(2)
    with torch.no_grad():
        a, b = tiny_model(x)[0], loaded(x)[0]
    assert torch.allclose(a, b, atol=1e-5)
    assert meta["is_smoke_test"] is True and meta["class_names"] == list(config.CLASS_NAMES)


def test_missing_checkpoint_raises_clear_error(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "nope.pth")


def test_garbage_checkpoint_raises(tmp_path):
    p = tmp_path / "bad.pth"
    p.write_bytes(b"this is not a checkpoint")
    with pytest.raises(CheckpointError):
        load_checkpoint(p)


def test_class_order_mismatch_is_refused(tmp_path, tiny_model):
    p = tmp_path / "m.pth"
    save_checkpoint(p, tiny_model, class_names=("Cyst", "Normal", "Tumor"))
    with pytest.raises(CheckpointError, match="class order"):
        load_checkpoint(p)


# ------------------------------------------------------------------ Grad-CAM
def test_gradcam_map_is_valid_and_side_effect_free():
    model = HybridCystQNN(fast_cfg()).train()  # intentionally in train mode
    layer = model.backbone.layer4[-1]
    res = compute_gradcam(model, batch(1))
    assert res.cam.shape == (224, 224) and res.cam.dtype == np.float32
    assert np.isfinite(res.cam).all() and 0.0 <= res.cam.min() and res.cam.max() <= 1.0
    assert len(layer._forward_hooks) == 0 and len(layer._backward_hooks) == 0  # hook removed
    assert model.training is True                                              # mode restored
    assert all(p.grad is None for p in model.parameters())                     # no grad pollution
    assert res.target_class == int(res.logits.argmax())


def test_gradcam_works_inside_no_grad_and_eval(tiny_model):
    with torch.no_grad():
        res = compute_gradcam(tiny_model, batch(1), target_class=2)
    assert res.target_class == 2 and tiny_model.training is False


def test_gradcam_rejects_batches_and_bad_class(tiny_model):
    with pytest.raises(GradCamError):
        compute_gradcam(tiny_model, batch(2))
    with pytest.raises(GradCamError):
        compute_gradcam(tiny_model, batch(1), target_class=7)


def test_gradcam_overlay_is_valid_base64_png(tiny_model):
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (224, 224, 3), dtype=np.uint8))
    b64 = generate_gradcam_base64(tiny_model, batch(1), img)
    decoded = Image.open(io.BytesIO(base64.b64decode(b64)))
    assert decoded.format == "PNG" and decoded.size == (224, 224)


def test_overlay_handles_nan_and_size_mismatch():
    base = np.zeros((100, 120, 3), dtype=np.uint8)
    cam = np.full((7, 7), np.nan, dtype=np.float32)
    out = overlay_heatmap(base, cam)
    assert out.shape == base.shape and out.dtype == np.uint8
    assert encode_png_base64(out)


# ------------------------------------------------------------------ spec-default configuration
def test_spec_default_config_lightning_qubit_best_diff_method():
    """The documented default (lightning.qubit, diff_method='best') must work end to end."""
    model = HybridCystQNN(ModelConfig(pretrained=False))  # no overrides
    assert type(model.quantum_layer.qnode.device).__name__ == "LightningQubit"
    for bs in (1, 3):  # batch of one must keep its batch dimension
        model.eval()
        with torch.no_grad():
            logits, z, _ = model(batch(bs))
        assert logits.shape == (bs, 3) and z.shape == (bs, 4)
    model.train()
    loss = torch.nn.functional.cross_entropy(model(batch(4))[0], torch.tensor([0, 1, 2, 0]))
    loss.backward()
    grad = model.quantum_layer.layer.weights.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    model.eval()
    assert compute_gradcam(model, batch(1)).cam.shape == (224, 224)


# ------------------------------------------------------------------ CUDA (skipped without a GPU)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_classical_part_on_gpu_quantum_simulator_stays_on_cpu():
    model = HybridCystQNN(ModelConfig(pretrained=False)).to("cuda")
    # device moves must not push the simulator weights to the GPU
    assert next(model.quantum_layer.layer.parameters()).device.type == "cpu"
    assert next(model.backbone.parameters()).device.type == "cuda"
    assert next(model.classifier.parameters()).device.type == "cuda"

    model.train()
    x, y = batch(4).cuda(), torch.tensor([0, 1, 2, 0]).cuda()
    logits, z, angles = model(x)
    assert logits.device.type == z.device.type == angles.device.type == "cuda"
    assert logits.shape == (4, 3) and z.shape == (4, 4)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    q = model.quantum_layer.layer.weights.grad
    assert q is not None and q.device.type == "cpu" and torch.isfinite(q).all() and q.abs().sum() > 0
    assert torch.isfinite(model.backbone.layer4[1].conv2.weight.grad).all()

    model.eval()
    res = compute_gradcam(model, batch(1).cuda())
    assert res.cam.shape == (224, 224) and np.isfinite(res.cam).all()
    with torch.no_grad():
        assert model(batch(1).cuda())[1].shape == (1, 4)  # batch of one keeps its dimension on GPU too


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_checkpoint_roundtrip(tmp_path):
    model = HybridCystQNN(fast_cfg()).to("cuda").eval()
    path = tmp_path / "gpu.pth"
    save_checkpoint(path, model)
    loaded, _ = load_checkpoint(path, device="cuda")
    x = batch(2).cuda()
    with torch.no_grad():
        assert torch.allclose(model(x)[0], loaded(x)[0], atol=1e-4)
