"""
routes/predict.py — Endpoint POST /predict
Reçoit une image, effectue l'inférence et retourne le diagnostic.
Compatible Keras 3 + format SavedModel (config.json + model.weights.h5)
"""

import io
import uuid
import logging
import numpy as np
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from fastapi.responses import JSONResponse
from PIL import Image

logger = logging.getLogger("pneumonia_api.predict")

router = APIRouter()

# ── Cache en mémoire des prédictions ─────────────────────────────────────────
_prediction_cache: dict = {}

# ── Config modèle ─────────────────────────────────────────────────────────────
IMG_SIZE   = (224, 224)
MODEL_NAME = "ResNet50"
MODEL_PATH = "models/resnet50_final.keras"      # dossier contenant config.json + model.weights.h5
_model     = None


def load_model():
    global _model
    import os
    import keras
    if not os.path.exists(MODEL_PATH):
        logger.warning(f"Modèle introuvable : {MODEL_PATH} — mode démo activé")
        _model = None
        return
    logger.info(f"Chargement de {MODEL_PATH}...")
    _model = keras.saving.load_model(MODEL_PATH)
    logger.info(f"✅ Modèle {MODEL_NAME} chargé depuis {MODEL_PATH}")


def _preprocess_image(pil_image: Image.Image) -> np.ndarray:
    """Resize 224x224, normalisation [0,1], ajout dimension batch."""
    img = pil_image.convert("RGB")
    img = img.resize(IMG_SIZE, Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # (1, 224, 224, 3)


def _mock_prediction() -> float:
    """Prédiction aléatoire si le modèle n'est pas chargé (mode démo)."""
    import random
    return random.uniform(0.1, 0.95)


def _run_inference(img_array: np.ndarray) -> float:
    """
    Lance l'inférence avec TFSMLayer.
    TFSMLayer retourne un dict — on extrait la sortie automatiquement.
    """
    import tensorflow as tf

    tensor = tf.constant(img_array, dtype=tf.float32)
    output = _model(tensor)

    # TFSMLayer retourne un dict {clé: tensor}
    if isinstance(output, dict):
        value = list(output.values())[0]
    else:
        value = output

    value = tf.squeeze(value).numpy()

    # Scalaire ou tableau
    if hasattr(value, '__len__'):
        return float(value[0])
    return float(value)


@router.post(
    "/",
    summary="Analyser une radiographie thoracique",
    response_description="Résultat de classification avec identifiant de session",
)
async def predict(
    file: UploadFile = File(..., description="Image JPEG ou PNG de la radiographie"),
    model: Optional[str] = Query(default="ResNet50", description="Backbone utilisé"),
):
    """
    Analyse une radiographie thoracique et retourne :
    - label : NORMAL ou PNEUMONIA
    - confidence : probabilité en % (0-100)
    - prediction_id : pour /explain et /report
    - risk_level : LOW | MODERATE | HIGH
    """
    # ── Lecture de l'image ────────────────────────────────────────────────────
    try:
        contents = await file.read()
        pil_image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=422, detail="Image corrompue ou illisible")

    # ── Inférence ─────────────────────────────────────────────────────────────
    img_array = _preprocess_image(pil_image)

    if _model is not None:
        try:
            pred_prob = _run_inference(img_array)
        except Exception as e:
            logger.error(f"Erreur inférence : {e}")
            pred_prob = _mock_prediction()
    else:
        logger.warning("Modèle non chargé — prédiction fictive")
        pred_prob = _mock_prediction()

    # ── Interprétation ────────────────────────────────────────────────────────
    label = "PNEUMONIA" if pred_prob >= 0.5 else "NORMAL"
    confidence = pred_prob if label == "PNEUMONIA" else 1.0 - pred_prob

    if confidence >= 0.90:
        risk_level = "HIGH" if label == "PNEUMONIA" else "LOW"
    elif confidence >= 0.70:
        risk_level = "MODERATE"
    else:
        risk_level = "LOW"

    # ── Stockage en cache pour /explain et /report ────────────────────────────
    prediction_id = str(uuid.uuid4())
    _prediction_cache[prediction_id] = {
        "id"         : prediction_id,
        "label"      : label,
        "pred_prob"  : pred_prob,
        "confidence" : round(confidence * 100, 2),
        "risk_level" : risk_level,
        "img_array"  : img_array,
        "pil_image"  : pil_image,
        "filename"   : file.filename,
        "timestamp"  : datetime.utcnow().isoformat(),
        "model_used" : model or MODEL_NAME,
    }

    logger.info(
        f"Prédiction [{prediction_id[:8]}] → {label} "
        f"({confidence:.1%}) | fichier: {file.filename}"
    )

    return JSONResponse(content={
        "prediction_id": prediction_id,
        "label"        : label,
        "confidence"   : round(confidence * 100, 2),
        "pred_prob"    : round(pred_prob, 4),
        "risk_level"   : risk_level,
        "model_used"   : model or MODEL_NAME,
        "filename"     : file.filename,
        "timestamp"    : datetime.utcnow().isoformat(),
        "links": {
            "explain": f"/explain/{prediction_id}",
            "report" : f"/report/{prediction_id}",
        },
    })


# ── Accès au cache (utilisé par /explain et /report) ─────────────────────────
def get_prediction(prediction_id: str) -> dict:
    """Retourne les données d'une prédiction ou lève 404."""
    entry = _prediction_cache.get(prediction_id)
    if entry is None:
        raise HTTPException(
            status_code=404,
            detail=f"Prédiction '{prediction_id}' introuvable ou expirée",
        )
    return entry