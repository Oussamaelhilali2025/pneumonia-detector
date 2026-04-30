"""
routes/report.py — Endpoint GET /report/{prediction_id}
Génère un rapport médical NLP structuré à partir de la prédiction.
"""

import logging
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from routes.predict import get_prediction

logger = logging.getLogger("pneumonia_api.report")

router = APIRouter()

# ── Templates de rapport ──────────────────────────────────────────────────────
TEMPLATES = {
    "NORMAL": {
        "title"         : "Radiographie thoracique — Résultat normal",
        "finding"       : (
            "L'analyse de la radiographie thoracique ne révèle aucun infiltrat "
            "ni opacité évocatrice de pneumonie. Les champs pulmonaires présentent "
            "une aération symétrique et homogène. Aucune consolidation alvéolaire, "
            "aucun épanchement pleural et aucune adénopathie hilaire n'est identifié."
        ),
        "impression"    : (
            "Radiographie thoracique dans les limites de la normale. "
            "Aucun signe radiologique de pneumonie identifié."
        ),
        "recommendation": (
            "Aucune investigation complémentaire requise en l'absence de "
            "symptômes cliniques. Surveillance clinique habituelle recommandée. "
            "En cas d'apparition de symptômes (fièvre, toux productive, dyspnée), "
            "une réévaluation clinique et paraclinique sera nécessaire."
        ),
        "urgency"       : "NON URGENT",
        "urgency_color" : "green",
    },
    "PNEUMONIA": {
        "title"         : "Radiographie thoracique — Pneumonie suspectée",
        "finding"       : (
            "L'analyse de la radiographie thoracique révèle des opacités pulmonaires "
            "compatibles avec un foyer infectieux. Des zones de condensation ou "
            "d'infiltrats sont détectées, évocatrices d'une pneumonie bactérienne "
            "ou virale. Une atteinte parenchymateuse significative est identifiée, "
            "nécessitant une corrélation clinique immédiate."
        ),
        "impression"    : (
            "PNEUMONIE SUSPECTÉE. Des anomalies radiologiques significatives "
            "nécessitant une prise en charge médicale immédiate ont été identifiées. "
            "La corrélation avec le tableau clinique et biologique est indispensable."
        ),
        "recommendation": (
            "Consultation médicale urgente recommandée. Bilan biologique "
            "(NFS, CRP, PCT, hémocultures si fièvre > 38.5°C) à réaliser. "
            "Mise en route d'un traitement antibiotique empirique à envisager "
            "selon le tableau clinique, l'âge et les comorbidités du patient. "
            "Une hospitalisation peut être nécessaire selon le score PSI/PORT."
        ),
        "urgency"       : "URGENT — CONSULTATION MÉDICALE REQUISE",
        "urgency_color" : "red",
    },
}


def _confidence_label(confidence: float) -> str:
    if confidence >= 90:
        return "Très élevée"
    elif confidence >= 75:
        return "Élevée"
    elif confidence >= 60:
        return "Modérée"
    else:
        return "Faible — validation clinique indispensable"


def _generate_gpt2_complement(pred_prob: float, label: str) -> str:
    """
    Enrichissement GPT-2 du rapport (optionnel).
    Retourne une chaîne vide si transformers n'est pas disponible.
    """
    try:
        from transformers import pipeline, set_seed
        set_seed(42)

        lbl    = "pneumonia" if pred_prob >= 0.5 else "normal"
        prompt = (
            f"The chest X-ray analysis indicates {lbl} with "
            f"{pred_prob:.1%} probability. The radiologist should consider:"
        )
        gen    = pipeline("text-generation", model="gpt2", device=-1)
        result = gen(prompt, max_length=120, num_return_sequences=1,
                     temperature=0.7, do_sample=True, truncation=True)
        text   = result[0]["generated_text"].replace(prompt, "").strip()
        # Limiter à 2 phrases
        sentences = text.split(".")
        return ". ".join(sentences[:2]).strip() + "."
    except Exception as e:
        logger.debug(f"GPT-2 non disponible : {e}")
        return ""


@router.get(
    "/{prediction_id}",
    summary="Rapport médical NLP structuré",
    response_description="Rapport structuré avec findings, impression et recommandations",
)
async def get_report(
    prediction_id: str,
    patient_name : Optional[str] = Query(None, description="Nom du patient"),
    patient_age  : Optional[str] = Query(None, description="Âge du patient"),
    patient_sex  : Optional[str] = Query(None, description="Sexe du patient (M/F)"),
    use_gpt2     : bool          = Query(False, description="Activer l'enrichissement GPT-2"),
):
    """
    Génère un **rapport médical structuré** à partir de la prédiction.

    - `findings` : analyse radiologique détaillée
    - `impression` : conclusion diagnostique
    - `recommendation` : conduite à tenir
    - `urgency` : niveau d'urgence (NON URGENT / URGENT)

    Utilisez le `prediction_id` retourné par **POST /predict**.
    """
    entry    = get_prediction(prediction_id)
    label    = entry["label"]
    pred_prob = entry["pred_prob"]
    conf     = entry["confidence"]
    template = TEMPLATES[label]

    # Complément GPT-2 (optionnel)
    gpt2_text = ""
    if use_gpt2:
        gpt2_text = _generate_gpt2_complement(pred_prob, label)

    report_data = {
        "prediction_id"   : prediction_id,
        "generated_at"    : datetime.utcnow().isoformat() + "Z",
        "patient": {
            "name": patient_name or "Anonyme",
            "age" : patient_age  or "N/A",
            "sex" : patient_sex  or "N/A",
        },
        "ai_analysis": {
            "label"            : label,
            "confidence_pct"   : conf,
            "confidence_level" : _confidence_label(conf),
            "pred_probability" : round(pred_prob, 4),
            "model_used"       : entry.get("model_used", "ResNet50"),
        },
        "report": {
            "title"          : template["title"],
            "finding"        : template["finding"],
            "impression"     : template["impression"],
            "recommendation" : template["recommendation"],
            "urgency"        : template["urgency"],
            "urgency_color"  : template["urgency_color"],
            "gpt2_complement": gpt2_text,
        },
        "disclaimer": (
            "Ce rapport est généré par un système d'intelligence artificielle "
            "et ne remplace pas le diagnostic d'un médecin radiologue qualifié. "
            "Une validation clinique est indispensable avant toute décision thérapeutique."
        ),
    }

    logger.info(
        f"Rapport généré pour [{prediction_id[:8]}] → {label} | "
        f"GPT-2: {use_gpt2}"
    )

    return JSONResponse(content=report_data)
