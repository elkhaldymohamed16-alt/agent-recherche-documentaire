"""Tests de l'API FastAPI et de l'interface chat (fichiers ajoutés)."""
from fastapi.testclient import TestClient

from api.main import app


def test_health_retourne_ok_et_corpus():
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["nb_documents"] == 5
    assert data["nb_passages"] >= 10
    assert data["seuil_abstention"] == 0.18


def test_interface_html_est_servie():
    with TestClient(app) as client:
        resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Hello <span>Amine</span>" in resp.text
    assert "/ask" in resp.text


def test_ask_factuelle_markdown_retourne_citation():
    with TestClient(app) as client:
        resp = client.post(
            "/ask",
            json={
                "question": "Quelle autorité supervise la loi 09-08 au Maroc ?"
            },
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstention"] is False
    assert data["citations"][0]["source"] == "03-conformite-loi-09-08-rgpd.md"
    assert data["score_max"] >= data["seuil_abstention"]


def test_ask_question_pdf_retourne_citation():
    q = "Quel code HTTP renvoie l'API pour une entrée vide ou composée d'espaces ?"
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": q})
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstention"] is False
    sources = [c["source"] for c in data["citations"]]
    assert "04-guide-fastapi-tests.pdf" in sources


def test_ask_question_hors_corpus_s_abstient():
    with TestClient(app) as client:
        resp = client.post(
            "/ask",
            json={"question": "Quelle est la météo prévue demain à Casablanca ?"},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstention"] is True
    assert data["citations"] == []
    assert data["score_max"] < data["seuil_abstention"]


def test_ask_question_vide_retourne_422():
    with TestClient(app) as client:
        resp = client.post("/ask", json={"question": "   "})
    assert resp.status_code == 422
