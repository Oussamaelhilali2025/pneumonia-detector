"""
middleware/validation.py — Validation des fichiers image uploadés.
Version corrigée pour Starlette moderne (pas de double lecture du body).
"""

import io
import logging

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("pneumonia_api.validation")

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/jpg", "image/png"}
MAX_FILE_SIZE_MB    = 10
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MIN_DIMENSION_PX    = 32


class ImageValidationMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # N'intercepter que POST /predict
        if not (request.url.path.startswith("/predict") and
                request.method == "POST"):
            return await call_next(request)

        # Vérification taille via Content-Length header uniquement
        content_length = request.headers.get("content-length")
        if content_length and int(content_length) > MAX_FILE_SIZE_BYTES:
            return _error(413, f"Fichier trop volumineux. Maximum : {MAX_FILE_SIZE_MB} MB")

        # Laisser FastAPI gérer — validation légère seulement
        response = await call_next(request)
        return response


def _error(status_code: int, detail: str) -> JSONResponse:
    logger.warning(f"Validation échouée [{status_code}] : {detail}")
    return JSONResponse(
        status_code=status_code,
        content={"detail": detail, "status_code": status_code},
    )