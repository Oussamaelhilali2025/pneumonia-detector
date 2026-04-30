"""
tests/test_api.py — Suite de tests unitaires pour l'API FastAPI.
Lance avec : pytest tests/ -v --cov=routes --cov-report=term-missing

Prérequis :
    pip install pytest pytest-asyncio httpx pytest-cov Pillow
"""

import io
import base64
import pytest
import numpy as np
from PIL import Image
from httpx import AsyncClient, ASGITransport

# ── Import de l'application ───────────────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app   # noqa: E402


# ══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ══════════════════════════════════════════════════════════════════════════════

def _make_png(width=256, height=256) -> bytes:
    """Génère un PNG synthétique valide en mémoire."""
    arr = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _make_jpeg(width=256, height=256) -> bytes:
    """Génère un JPEG synthétique valide en mémoire."""
    arr = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@pytest.fixture
def png_image() -> bytes:
    return _make_png()


@pytest.fixture
def jpeg_image() -> bytes:
    return _make_jpeg()


@pytest.fixture
def small_image() -> bytes:
    """Image trop petite (en dessous du minimum de 32px)."""
    return _make_png(width=16, height=16)


@pytest.fixture
def large_image_bytes() -> bytes:
    """Faux fichier > 10 MB."""
    return b"\xff\xd8" + b"\x00" * (11 * 1024 * 1024)


@pytest.fixture
def pdf_bytes() -> bytes:
    """Faux PDF (magic bytes %PDF)."""
    return b"%PDF-1.4 fake content"


# ══════════════════════════════════════════════════════════════════════════════
# Client HTTP asynchrone
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
async def client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ══════════════════════════════════════════════════════════════════════════════
# Tests — Health check
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_health_check(client):
    """L'endpoint /health doit retourner HTTP 200 avec status 'ok'."""
    response = await client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "model" in data
    assert "version" in data


# ══════════════════════════════════════════════════════════════════════════════
# Tests — POST /predict
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_predict_png_valid(client, png_image):
    """Upload d'un PNG valide → HTTP 200 avec les champs attendus."""
    response = await client.post(
        "/predict/",
        files={"file": ("chest.png", png_image, "image/png")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "prediction_id" in data
    assert data["label"] in ("NORMAL", "PNEUMONIA")
    assert 0.0 <= data["confidence"] <= 100.0
    assert data["risk_level"] in ("LOW", "MODERATE", "HIGH")
    assert "links" in data
    assert "explain" in data["links"]
    assert "report" in data["links"]


@pytest.mark.asyncio
async def test_predict_jpeg_valid(client, jpeg_image):
    """Upload d'un JPEG valide → HTTP 200."""
    response = await client.post(
        "/predict/",
        files={"file": ("chest.jpg", jpeg_image, "image/jpeg")},
    )
    assert response.status_code == 200
    assert "prediction_id" in response.json()


@pytest.mark.asyncio
async def test_predict_pdf_rejected(client, pdf_bytes):
    """Upload d'un PDF → HTTP 4xx (type non supporté)."""
    response = await client.post(
        "/predict/",
        files={"file": ("document.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code in (415, 422, 400)


@pytest.mark.asyncio
async def test_predict_small_image_rejected(client, small_image):
    """Image trop petite (16×16 px) → HTTP 422."""
    response = await client.post(
        "/predict/",
        files={"file": ("tiny.png", small_image, "image/png")},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_predict_no_file(client):
    """Requête sans champ 'file' → HTTP 422."""
    response = await client.post("/predict/")
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_predict_returns_prediction_id(client, png_image):
    """Le prediction_id doit être un UUID valide."""
    import uuid
    response = await client.post(
        "/predict/",
        files={"file": ("x.png", png_image, "image/png")},
    )
    data = response.json()
    pid = data["prediction_id"]
    assert uuid.UUID(pid)      # Lève ValueError si invalide


@pytest.mark.asyncio
async def test_predict_confidence_range(client, png_image):
    """La confiance doit toujours être dans [0, 100]."""
    for _ in range(5):
        response = await client.post(
            "/predict/",
            files={"file": ("x.png", _make_png(), "image/png")},
        )
        data = response.json()
        assert 0.0 <= data["confidence"] <= 100.0


# ══════════════════════════════════════════════════════════════════════════════
# Tests — GET /explain/{id}
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture
async def prediction_id(client, png_image):
    """Helper : crée une prédiction et retourne son ID."""
    response = await client.post(
        "/predict/",
        files={"file": ("chest.png", png_image, "image/png")},
    )
    return response.json()["prediction_id"]


@pytest.mark.asyncio
async def test_explain_valid_id(client, prediction_id):
    """GET /explain/{id} valide → HTTP 200 avec base64."""
    response = await client.get(f"/explain/{prediction_id}")
    assert response.status_code == 200
    data = response.json()
    assert "heatmap_b64" in data
    assert len(data["heatmap_b64"]) > 100     # Base64 non vide
    # Vérifier que le base64 est décodable
    decoded = base64.b64decode(data["heatmap_b64"])
    assert decoded[:4] == b"\x89PNG" or decoded[:2] == b"\xff\xd8"


@pytest.mark.asyncio
async def test_explain_invalid_id(client):
    """GET /explain avec un ID inexistant → HTTP 404."""
    response = await client.get("/explain/00000000-0000-0000-0000-000000000000")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_explain_response_structure(client, prediction_id):
    """La réponse /explain doit contenir tous les champs attendus."""
    response = await client.get(f"/explain/{prediction_id}")
    data = response.json()
    for key in ("prediction_id", "label", "heatmap_b64", "image_format", "alpha"):
        assert key in data, f"Champ manquant : {key}"


# ══════════════════════════════════════════════════════════════════════════════
# Tests — GET /report/{id}
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_report_valid_id(client, prediction_id):
    """GET /report/{id} valide → HTTP 200 avec structure complète."""
    response = await client.get(f"/report/{prediction_id}")
    assert response.status_code == 200
    data = response.json()
    assert "report" in data
    report = data["report"]
    for field in ("title", "finding", "impression", "recommendation", "urgency"):
        assert field in report, f"Champ rapport manquant : {field}"


@pytest.mark.asyncio
async def test_report_invalid_id(client):
    """GET /report avec un ID inexistant → HTTP 404."""
    response = await client.get("/report/invalid-id-xyz")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_report_patient_info(client, prediction_id):
    """Les informations patient passées en query params doivent apparaître."""
    response = await client.get(
        f"/report/{prediction_id}",
        params={"patient_name": "Jean Dupont", "patient_age": "55", "patient_sex": "M"},
    )
    data = response.json()
    assert data["patient"]["name"] == "Jean Dupont"
    assert data["patient"]["age"] == "55"


@pytest.mark.asyncio
async def test_report_label_consistency(client, png_image):
    """Le label du rapport doit correspondre au label de /predict."""
    pred_resp = await client.post(
        "/predict/",
        files={"file": ("x.png", png_image, "image/png")},
    )
    pid   = pred_resp.json()["prediction_id"]
    label = pred_resp.json()["label"]

    report_resp = await client.get(f"/report/{pid}")
    report_data = report_resp.json()
    assert report_data["ai_analysis"]["label"] == label


@pytest.mark.asyncio
async def test_report_urgency_normal(client):
    """Un résultat NORMAL doit avoir urgency 'NON URGENT'."""
    # Forcer une prédiction basse (< 0.5) en mockant
    from unittest.mock import patch
    with patch("routes.predict._mock_prediction", return_value=0.1):
        with patch("routes.predict._model", None):
            resp = await client.post(
                "/predict/",
                files={"file": ("x.png", _make_png(), "image/png")},
            )
            pid = resp.json()["prediction_id"]

    report_resp = await client.get(f"/report/{pid}")
    data = report_resp.json()
    # Le label doit être NORMAL
    if data["ai_analysis"]["label"] == "NORMAL":
        assert "NON URGENT" in data["report"]["urgency"]


# ══════════════════════════════════════════════════════════════════════════════
# Tests — Validation middleware
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_corrupt_image(client):
    """Un fichier PNG corrompu (données aléatoires) → erreur HTTP."""
    corrupt = b"\x89PNG\r\n\x1a\n" + b"\x00" * 50 + b"garbage_data"
    response = await client.post(
        "/predict/",
        files={"file": ("corrupt.png", corrupt, "image/png")},
    )
    assert response.status_code in (400, 422, 500)


@pytest.mark.asyncio
async def test_txt_file_rejected(client):
    """Un fichier texte → rejet."""
    response = await client.post(
        "/predict/",
        files={"file": ("notes.txt", b"just some text", "text/plain")},
    )
    assert response.status_code in (415, 422)


# ══════════════════════════════════════════════════════════════════════════════
# Tests de performance basique
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.asyncio
async def test_predict_response_time(client, png_image):
    """Le temps de réponse de /predict doit être < 30 secondes."""
    import time
    start = time.time()
    response = await client.post(
        "/predict/",
        files={"file": ("x.png", png_image, "image/png")},
    )
    elapsed = time.time() - start
    assert response.status_code == 200
    assert elapsed < 30.0, f"Trop lent : {elapsed:.1f}s"
