"""
Centralized exception handling for FraudSpotter API.
"""

from fastapi import Request
from fastapi.responses import JSONResponse

from backend.app.core.logging import get_logger

logger = get_logger("fraudspotter.exceptions")


class FraudSpotterException(Exception):
    """Base exception for FraudSpotter domain errors."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class ModelNotLoadedException(FraudSpotterException):
    def __init__(self, message: str = "Model inference engine is not initialized."):
        super().__init__(message=message, status_code=503)


class InvalidInputException(FraudSpotterException):
    def __init__(self, message: str = "Submitted input text fails validation."):
        super().__init__(message=message, status_code=422)


class ExplanationFailedException(FraudSpotterException):
    def __init__(self, message: str = "Failed to generate model explanation."):
        super().__init__(message=message, status_code=500)


async def fraudspotter_exception_handler(request: Request, exc: FraudSpotterException):
    logger.warning(f"Handled FraudSpotterException on {request.url.path}: {exc.message}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.__class__.__name__,
            "message": exc.message,
            "path": str(request.url.path),
        },
    )


async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled exception on {request.url.path}: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred during processing. Please verify input parameters.",
            "path": str(request.url.path),
        },
    )
