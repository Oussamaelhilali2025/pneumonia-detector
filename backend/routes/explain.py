"""
routes/explain.py — Endpoint GET /explain/{prediction_id}
Génère la heatmap Grad-CAM et la retourne encodée en base64.
"""

import io
import base64
import logging
import numpy as np

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from routes.predict import get_prediction

logger = logging.getLogger("pneumonia_api.explain")

router = APIRouter()


def _get_last_conv_layer(model) -> str:
    """Trouve la dernière couche Conv2D du modèle."""
    import tensorflow as tf
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    raise ValueError("Aucune couche Conv2D trouvée dans le modèle")


def _compute_gradcam(model, img_array: np.ndarray, last_conv_layer_name: str):
    """
    Calcule la heatmap Grad-CAM.

    Retourne
    --------
    heatmap : np.ndarray float32 [0,1] de shape (H_conv, W_conv)
    """
    import tensorflow as tf

    grad_model = tf.keras.Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array, training=False)
        loss = predictions[:, 0]

    grads        = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out     = conv_outputs[0]
    heatmap      = conv_out @ pooled_grads[..., tf.newaxis]
    heatmap      = tf.squeeze(heatmap)
    heatmap      = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def _superimpose(pil_image, heatmap: np.ndarray, alpha: float = 0.4) -> bytes:
    """
    Superpose la heatmap colorisée sur l'image originale.
    Retourne l'image résultante en bytes PNG.
    """
    import cv2
    from PIL import Image
    import matplotlib.cm as cm

    # Image originale en RGB uint8
    orig = np.array(pil_image.convert("RGB").resize((224, 224)))

    # Heatmap → colormap JET → uint8
    colormap    = cm.get_cmap("jet")
    h_resized   = cv2.resize(heatmap, (224, 224))
    heatmap_rgb = (colormap(h_resized)[:, :, :3] * 255).astype(np.uint8)

    # Fusion alpha-blending
    superimposed = cv2.addWeighted(orig, 1 - alpha, heatmap_rgb, alpha, 0)

    # Côte à côte : original | heatmap | fusion
    combined = np.concatenate([orig, heatmap_rgb, superimposed], axis=1)

    buf = io.BytesIO()
    Image.fromarray(combined).save(buf, format="PNG")
    return buf.getvalue()


def _mock_heatmap_b64() -> str:
    """Heatmap fictive (gradient simple) quand le modèle n'est pas chargé."""
    from PIL import Image
    import numpy as np

    # Gradient factice simulant une heatmap
    arr = np.zeros((224, 224 * 3, 3), dtype=np.uint8)
    for x in range(224):
        intensity = int(255 * x / 224)
        arr[:, x + 224, 0] = intensity          # rouge
        arr[:, x + 448, :] = [intensity, 50, 100 - intensity // 3]
    arr[:, :224, :] = 128

    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@router.get(
    "/{prediction_id}",
    summary="Heatmap Grad-CAM d'une prédiction",
    response_description="Image base64 PNG (original | heatmap | superposition)",
)
async def explain(prediction_id: str, alpha: float = 0.4):
    """
    Génère la visualisation **Grad-CAM** pour expliquer la décision du modèle.

    - `heatmap_b64` : image PNG encodée base64 (3 panneaux côte à côte)
    - `last_conv_layer` : nom de la couche convolutionnelle utilisée
    - `alpha` : niveau de transparence appliqué (0.0–1.0)

    Utilisez le `prediction_id` retourné par **POST /predict**.
    """
    entry = get_prediction(prediction_id)

    try:
        # Essai avec le vrai modèle
        from routes.predict import _model
        if _model is not None:
            last_conv = _get_last_conv_layer(_model)
            heatmap   = _compute_gradcam(_model, entry["img_array"], last_conv)
            img_bytes = _superimpose(entry["pil_image"], heatmap, alpha=alpha)
            heatmap_b64 = base64.b64encode(img_bytes).decode()
        else:
            raise RuntimeError("Modèle non disponible")

    except Exception as e:
        logger.warning(f"Grad-CAM impossible ({e}) — heatmap fictive")
        heatmap_b64 = _mock_heatmap_b64()
        last_conv   = "conv5_block3_3_conv (simulé)"

    logger.info(f"Grad-CAM générée pour [{prediction_id[:8]}]")

    return JSONResponse(content={
        "prediction_id"  : prediction_id,
        "label"          : entry["label"],
        "heatmap_b64"    : heatmap_b64,
        "image_format"   : "image/png",
        "layout"         : "original | heatmap | superposition",
        "last_conv_layer": last_conv,
        "alpha"          : alpha,
        "usage": (
            "Pour afficher l'image, utilisez : "
            "<img src='data:image/png;base64,{heatmap_b64}'>"
        ),
    })
