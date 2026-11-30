# ruff: noqa: E402
"""
FraudSpotter Production FastAPI Application.
"""

import sys
from pathlib import Path

# Ensure repository root and src are on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import batch, explain, health, info, predict
from backend.app.config import settings
from backend.app.core.exceptions import (
    FraudSpotterException,
    fraudspotter_exception_handler,
    global_exception_handler,
)
from backend.app.core.logging import get_logger
from backend.app.services.prediction_service import prediction_service

logger = get_logger("fraudspotter.main")

app = FastAPI(
    title=settings.API_TITLE,
    description=settings.API_DESCRIPTION,
    version=settings.API_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

# Register custom exception handlers
app.add_exception_handler(FraudSpotterException, fraudspotter_exception_handler)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    logger.warning(f"ValueError on {request.url.path}: {str(exc)}")
    return JSONResponse(
        status_code=400,
        content={
            "error": "BadRequest",
            "message": str(exc),
            "path": str(request.url.path),
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.warning(f"Request validation failure on {request.url.path}: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={
            "error": "ValidationError",
            "message": "Invalid request parameters or payload formatting.",
            "details": jsonable_encoder(exc.errors()),
            "path": str(request.url.path),
        },
    )


app.add_exception_handler(Exception, global_exception_handler)


# Mount API routers
app.include_router(health.router)
app.include_router(info.router)
app.include_router(predict.router)
app.include_router(batch.router)
app.include_router(explain.router)


@app.on_event("startup")
async def startup_event():
    logger.info("Starting up FraudSpotter API server...")
    if prediction_service.is_ready():
        logger.info(
            f"Production inference engine is ACTIVE on runtime '{prediction_service.active_runtime}'."
        )
    else:
        logger.warning("Inference engine not ready at startup.")


@app.on_event("shutdown")
async def shutdown_event():
    logger.info("Shutting down FraudSpotter API server.")


@app.get("/", tags=["Root"])
def root():
    """Root landing endpoint with system status and documentation links."""
    return {
        "project": "FraudSpotter",
        "description": "Explainable Fake News Classification System",
        "status": "online",
        "version": settings.API_VERSION,
        "runtime": prediction_service.active_runtime,
        "docs_url": "/docs",
        "model_info_url": "/model/info",
    }
