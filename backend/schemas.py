"""Pydantic response models. The TypeScript types in frontend/src/types/prediction.ts
mirror these field names exactly (checked by tests/test_api.py)."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class QuantumTelemetry(BaseModel):
    num_qubits: int
    num_layers: int
    encoding_angles_rad: list[float] = Field(description="Bottleneck angles fed to the RY embedding, in [-pi, pi]")
    pauli_z_expectations: list[float] = Field(description="<Z_i> per qubit, in [-1, 1]. Not class probabilities.")


class LatencyBreakdown(BaseModel):
    preprocess_ms: float
    model_ms: float
    render_ms: float


class PredictionResponse(BaseModel):
    diagnosis: str = Field(description="Predicted class (research output, not a clinical diagnosis)")
    class_index: int
    confidence_percent: float
    class_probabilities: dict[str, float] = Field(description="Softmax probabilities in percent, keyed by class name")
    quantum_telemetry: Optional[QuantumTelemetry] = Field(
        default=None, description="null when the loaded checkpoint uses the classical baseline head")
    gradcam_image_base64: Optional[str] = Field(
        default=None, description="PNG data URI of the Grad-CAM overlay; null if disabled or failed")
    gradcam_error: Optional[str] = None
    preprocessed_image_base64: str = Field(description="PNG data URI of the 224x224 CLAHE image the model received")
    inference_latency_ms: float = Field(description="Server-side time: decode + preprocess + model (+ Grad-CAM)")
    latency_breakdown_ms: LatencyBreakdown
    is_smoke_test_checkpoint: bool = Field(
        description="True if the loaded checkpoint was produced by a pipeline smoke test; predictions are meaningless")


class HealthResponse(BaseModel):
    status: str
    model_ready: bool
    detail: Optional[str] = None
    device: Optional[str] = None


class ModelInfoResponse(BaseModel):
    model_ready: bool
    detail: Optional[str] = None
    device: Optional[str] = None
    classes: list[str]
    scan_type: Optional[dict] = Field(None, description="Scan type this model serves: key, modality, organ, classes")
    architecture: Optional[dict] = None
    parameters: Optional[dict] = None
    image_size: int
    max_upload_mb: float
    supported_formats: list[str]
    checkpoint: Optional[dict] = None
    evaluation: Optional[dict] = Field(
        default=None, description="Held-out test metrics of the loaded checkpoint (only if verified against it)")
    evaluation_note: Optional[str] = None


class ScanTypeStatus(BaseModel):
    key: str
    title: str
    modality: str
    organ: str
    classes: list[str]
    short_names: list[str]
    kinds: list[str] = Field(description="normal | cyst | solid per class (used for colour only)")
    source: str
    note: Optional[str] = None
    model_ready: bool
    detail: Optional[str] = None
    is_default: bool
