"""FastAPI application entry point for BriefReady."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.config import PROJECT_ROOT, get_settings, get_setup_steps, is_api_key_configured
from backend.gemini_service import (
    AIConfigurationError,
    AIProviderError,
    AIResponseValidationError,
    analyse_with_gemini,
)
from backend.schemas import AnalyseRequest, AnalyseResponse, HealthResponse
from backend.validator import validate_and_enrich

logger = logging.getLogger("briefready")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

FRONTEND_DIR = PROJECT_ROOT / "frontend"

app = FastAPI(
    title="BriefReady API",
    description="Transform vague client project requests into structured, editable project briefs.",
    version="1.0.0",
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Apply lightweight, safe default HTTP headers."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.get("/api/health", response_model=HealthResponse, tags=["system"])
def health_check() -> HealthResponse:
    """Check backend status and whether the Gemini API key is configured.

    Never exposes the actual API key value.
    """
    settings = get_settings()
    configured = is_api_key_configured(settings)

    return HealthResponse(
        status="ok",
        app=settings.app_name,
        tagline=settings.app_tagline,
        ai_configured=configured,
        model=settings.gemini_model,
        setup_message=(
            None
            if configured
            else (
                "Gemini API key is not configured yet. Follow the setup steps below "
                "to connect BriefReady to Gemini."
            )
        ),
        setup_steps=[] if configured else get_setup_steps(),
    )


@app.post("/api/analyse", response_model=AnalyseResponse, tags=["analysis"])
def analyse_project(payload: AnalyseRequest):
    """Analyse a client project request using Gemini and validate every output item."""
    settings = get_settings()

    if not is_api_key_configured(settings):
        return JSONResponse(
            status_code=503,
            content={
                "error_code": "API_KEY_NOT_CONFIGURED",
                "message": (
                    "Gemini API key is not configured yet. BriefReady does not use fake AI "
                    "results — add your real Gemini API key to the backend `.env` file to "
                    "run an analysis."
                ),
                "setup_steps": get_setup_steps(),
            },
        )

    try:
        ai_payload = analyse_with_gemini(payload.project_request, settings)
    except AIConfigurationError as exc:
        return JSONResponse(
            status_code=503,
            content={
                "error_code": "API_KEY_NOT_CONFIGURED",
                "message": str(exc),
                "setup_steps": get_setup_steps(),
            },
        )
    except AIProviderError as exc:
        detail: dict[str, object] = {
            "error_code": exc.error_code,
            "message": str(exc),
        }
        headers: dict[str, str] = {}
        if exc.retry_after_seconds is not None and exc.retry_after_seconds > 0:
            detail["retry_after_seconds"] = exc.retry_after_seconds
            headers["Retry-After"] = str(exc.retry_after_seconds)
        raise HTTPException(
            status_code=exc.status_code,
            detail=detail,
            headers=headers or None,
        ) from exc
    except AIResponseValidationError as exc:
        raise HTTPException(
            status_code=502,
            detail={
                "error_code": "AI_INVALID_OUTPUT",
                "message": str(exc),
            },
        ) from exc

    return validate_and_enrich(
        payload=ai_payload,
        original_request=payload.project_request,
        model_used=settings.gemini_model,
        min_meaningful_words=settings.min_meaningful_words,
    )


# Serve the frontend static application at `/`.
# Mounted after `/api/*` so API routes always take priority.
if FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
else:
    logger.warning("Frontend directory not found at %s", FRONTEND_DIR)
