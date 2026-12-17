"""FastAPI service for the hybrid classical-quantum cyst classifier.

    uvicorn backend.main:app --host 127.0.0.1 --port 8000

Research prototype only: outputs are not a medical diagnosis. Uploaded scans are processed
in memory and are never written to disk; filenames and image content are never logged.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from . import __version__, config
from .config import Settings, load_settings
from .gradcam_utils import InvalidImageError, UnsupportedFormatError
from .inference import InferenceService, ModelNotReadyError
from .scan_types import DEFAULT_SCAN_TYPE, SCAN_TYPES, UnknownScanTypeError, get_scan_type
from .schemas import HealthResponse, ModelInfoResponse, PredictionResponse, ScanTypeStatus

logger = logging.getLogger("qml.api")
PREDICT_PATH = "/api/v1/predict"
MULTIPART_OVERHEAD_BYTES = 64 * 1024


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # One model per scan type; a scan type without a checkpoint is listed as not ready (never guessed).
    services = {key: InferenceService(settings, scan) for key, scan in SCAN_TYPES.items()}
    service = services[DEFAULT_SCAN_TYPE]

    def pick(scan_type: str | None) -> InferenceService:
        try:
            return services[get_scan_type(scan_type).key]
        except UnknownScanTypeError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc

    def load_all() -> None:
        for s in services.values():
            s.load()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await run_in_threadpool(load_all)  # missing checkpoints -> not ready, server still starts
        yield

    app = FastAPI(
        title="Hybrid QML Cyst Disease Prediction API",
        version=__version__,
        description="ResNet-18 + 4-qubit variational quantum classifier. EXPERIMENTAL research prototype; "
                    "not a medical device and not for clinical use.",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.services = services
    app.state.settings = settings

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def reject_oversized(request: Request, call_next):
        """Cheap early rejection using Content-Length (the handler re-checks the real size)."""
        if request.method == "POST" and request.url.path == PREDICT_PATH:
            length = request.headers.get("content-length")
            if length and length.isdigit() and int(length) > settings.max_upload_bytes + MULTIPART_OVERHEAD_BYTES:
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"File too large. Maximum size is {settings.max_upload_mb:g} MB."},
                )
        return await call_next(request)

    @app.exception_handler(Exception)
    async def unhandled(_request: Request, exc: Exception):
        logger.error("Unhandled error: %s", type(exc).__name__, exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})

    # ------------------------------------------------------------------ #
    @app.get("/")
    async def root() -> dict:
        return {
            "service": "Hybrid QML Cyst Disease Prediction API",
            "version": __version__,
            "status": "research prototype - not for clinical use",
            "docs": "/docs",
            "endpoints": ["GET /health", "GET /api/v1/scan-types", "GET /api/v1/model-info?scan_type=",
                          f"POST {PREDICT_PATH}?scan_type="],
        }

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Always 200 while the server is up; `model_ready` tells whether a checkpoint is loaded."""
        return HealthResponse(
            status="ok", model_ready=service.ready, detail=service.error,
            device=str(service.device) if service.device else None,
        )

    @app.get("/api/v1/scan-types", response_model=list[ScanTypeStatus])
    async def scan_types() -> list[dict]:
        """Every registered scan type, and whether a trained model is loaded for it."""
        return [{**s.scan.public(), "model_ready": s.ready, "detail": s.error, "is_default": key == DEFAULT_SCAN_TYPE}
                for key, s in services.items()]

    @app.get("/api/v1/model-info", response_model=ModelInfoResponse)
    async def model_info(scan_type: str | None = Query(None, description="Scan type key (default: kidney_ct)")) -> dict:
        return pick(scan_type).info()

    @app.post(PREDICT_PATH, response_model=PredictionResponse)
    async def predict(
        response: Response,
        file: UploadFile = File(..., description="PNG, JPEG or DICOM scan (field name must be 'file')"),
        gradcam: bool | None = Query(None, description="Override the server default for Grad-CAM"),
        scan_type: str | None = Query(None, description="Scan type key (default: kidney_ct)"),
    ) -> dict:
        service = pick(scan_type)
        if not service.ready:
            raise HTTPException(status_code=503, detail=f"Model not ready: {service.error}")

        limit = settings.max_upload_bytes
        chunks, size = [], 0
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise HTTPException(status_code=413, detail=f"File too large. Maximum size is {settings.max_upload_mb:g} MB.")
            chunks.append(chunk)
        raw = b"".join(chunks)
        if not raw:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        use_gradcam = settings.gradcam_default if gradcam is None else gradcam
        try:
            result = await run_in_threadpool(service.predict, raw, use_gradcam)
        except UnsupportedFormatError as exc:
            raise HTTPException(status_code=415, detail=str(exc)) from exc
        except InvalidImageError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ModelNotReadyError as exc:
            raise HTTPException(status_code=503, detail=f"Model not ready: {exc}") from exc
        response.headers["Cache-Control"] = "no-store"  # scans/results must not be cached
        return result

    return app


app = create_app()
