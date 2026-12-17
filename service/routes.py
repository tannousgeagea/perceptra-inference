"""API route handlers for perceptra-inference."""

import logging
import secrets
import time
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status

from perceptra_inference.exceptions import ModelNotLoadedError, ModelLoadError
from perceptra_inference.models import (
    DetectionResult,
    HealthResponse,
    LoadModelRequest,
    UnloadModelResponse,
)
from perceptra_inference.utils.image_io import load_image

logger = logging.getLogger(__name__)

router = APIRouter()


# ---------------------------------------------------------------------------
# Dependency helpers
# ---------------------------------------------------------------------------

async def get_registry(request: Request):
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        raise HTTPException(status_code=503, detail="Model registry not initialised")
    return registry


async def verify_api_key(request: Request) -> None:
    """Every route but the health check. No keys configured: refused, unless anonymous use was switched on."""
    config = request.app.state.config
    keys = config.server.api_keys
    if isinstance(keys, str):  # never a substring test
        keys = [k.strip() for k in keys.split(",") if k.strip()]
    if not keys:
        if config.server.allow_anonymous:
            return
        raise HTTPException(
            status_code=503,
            detail="No API keys are configured for this service (INFERENCE_SERVER_API_KEYS).",
        )
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    token = auth_header[len("Bearer "):].encode()
    if not any(secrets.compare_digest(token, key.encode()) for key in keys):
        raise HTTPException(status_code=403, detail="Invalid API key")


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@router.get("/healthz", response_model=HealthResponse, tags=["health"])
async def healthz(registry=Depends(get_registry), request: Request = None):
    return HealthResponse(
        status="ok",
        loaded_models=registry.loaded_version_ids(),
        device=registry.device,
    )


# ---------------------------------------------------------------------------
# Model lifecycle
# ---------------------------------------------------------------------------

@router.post(
    "/models/load",
    status_code=status.HTTP_201_CREATED,
    tags=["models"],
    dependencies=[Depends(verify_api_key)],
)
async def load_model(body: LoadModelRequest, registry=Depends(get_registry)):
    """Download an ONNX model from a presigned URL and register it for inference."""
    try:
        registry.load_model(
            version_id=body.version_id,
            storage_url=body.storage_url,
            task=body.task,
            class_names=body.class_names,
        )
    except ModelLoadError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception:
        # The reason stays in the log: it can quote what was at the other end of the address.
        logger.exception("Unexpected error loading model %s", body.version_id)
        raise HTTPException(status_code=500, detail="Failed to load model.")

    return {"version_id": body.version_id, "status": "loaded"}


@router.delete(
    "/models/{version_id}",
    response_model=UnloadModelResponse,
    tags=["models"],
    dependencies=[Depends(verify_api_key)],
)
async def unload_model(version_id: str, registry=Depends(get_registry)):
    """Unload a model from the registry and free its memory."""
    registry.unload_model(version_id)
    return UnloadModelResponse(version_id=version_id)


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

@router.post(
    "/infer/{model_version_id}",
    response_model=DetectionResult,
    tags=["inference"],
    dependencies=[Depends(verify_api_key)],
)
async def infer(
    model_version_id: str,
    file: UploadFile = File(...),
    confidence_threshold: Optional[float] = Query(0.25, ge=0.0, le=1.0),
    max_detections: Optional[int] = Query(100, ge=1, le=1000),
    registry=Depends(get_registry),
    request: Request = None,
):
    """Run object detection on an uploaded image using the specified model version."""
    limit = request.app.state.config.server.max_image_size_mb * 1024 * 1024
    raw_bytes = await file.read(limit + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file upload")
    if len(raw_bytes) > limit:
        raise HTTPException(status_code=413, detail="Image is larger than this service accepts")

    try:
        image = load_image(raw_bytes)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {e}")

    t0 = time.perf_counter()
    try:
        predictions = registry.predict(
            version_id=model_version_id,
            image=image,
            confidence_threshold=confidence_threshold,
            max_detections=max_detections,
        )
    except ModelNotLoadedError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.exception("Inference failed for model %s", model_version_id)
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")

    inference_ms = (time.perf_counter() - t0) * 1000
    logger.debug("Inference: model=%s detections=%d time=%.1fms",
                 model_version_id, len(predictions), inference_ms)

    return DetectionResult(
        model_version_id=model_version_id,
        predictions=predictions,
        inference_time_ms=round(inference_ms, 2),
    )
