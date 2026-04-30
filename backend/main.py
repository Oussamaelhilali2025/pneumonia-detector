"""
main.py — Point d'entrée FastAPI pour la détection de pneumonie.
Lance avec : uvicorn main:app --reload --port 8000
Swagger     : http://localhost:8000/docs
ReDoc       : http://localhost:8000/redoc
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import uvicorn
import logging
import os

from routes.predict import router as predict_router
from routes.explain import router as explain_router
from routes.report  import router as report_router
from middleware.validation import ImageValidationMiddleware

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("pneumonia_api")

# ── Lifespan (chargement modèle au démarrage) ─────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 Démarrage de l'API Pneumonia Detector")
    # Pré-chargement du modèle (évite le cold-start sur la 1ère requête)
    from routes.predict import load_model
    load_model()
    logger.info("✅ Modèle chargé en mémoire")
    yield
    logger.info("🛑 Arrêt de l'API")

# ── Application ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Pneumonia Detection API",
    description=(
        "API de détection automatique de pneumonie sur radiographies thoraciques.\n\n"
        "## Endpoints principaux\n"
        "- **POST /predict** — Upload d'image + inférence (ResNet50 ou MobileNetV2)\n"
        "- **GET /explain/{id}** — Heatmap Grad-CAM encodée base64\n"
        "- **GET /report/{id}** — Rapport médical NLP structuré\n\n"
        "## Formats acceptés\n"
        "JPEG, PNG — taille max 10 MB — dimensions min 32×32 px"
    ),
    version="1.0.0",
    contact={"name": "Équipe IA Médicale", "email": "ai@hospital.com"},
    license_info={"name": "MIT"},
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Restreindre en production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Middleware de validation des images ───────────────────────────────────────
app.add_middleware(ImageValidationMiddleware)

# ── Routes ────────────────────────────────────────────────────────────────────
app.include_router(predict_router, prefix="/predict", tags=["Inférence"])
app.include_router(explain_router, prefix="/explain", tags=["Explainability"])
app.include_router(report_router,  prefix="/report",  tags=["Rapport NLP"])

# ── Fichiers statiques du frontend ───────────────────────────────────────────
# Désactivé en dev local : ouvrez frontend/index.html directement dans Chrome.
# À réactiver uniquement avec Docker + Nginx (le frontend est servi par Nginx).
# frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend")
# if os.path.isdir(frontend_dir):
#     app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")

# ── Endpoint racine ───────────────────────────────────────────────────────────
@app.get("/health", tags=["Système"], summary="Vérification de l'état de l'API")
async def health_check():
    """Retourne le statut de l'API et la version du modèle chargé."""
    from routes.predict import MODEL_NAME
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "version": "1.0.0",
        "docs": "/docs",
    }

# ── Gestionnaire d'erreurs global ─────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Erreur non gérée : {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Erreur interne du serveur", "error": str(exc)},
    )

# ── Lancement direct ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
