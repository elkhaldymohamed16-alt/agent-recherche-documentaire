import json
from itertools import combinations
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.config import charger_config
from src.evaluator import _sources_attendues
from src.trainer import _split_par_groupes


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize(
    "payload",
    [
        {"top_k": 0},
        {"top_k": 6},
        {"mode": "invalid"},
        {"question": "x" * 501},
        {"corpus": "../"},
    ],
)
def test_invalid(client, payload):
    assert client.post("/ask", json={"question": "RAG", **payload}).status_code == 422


def test_groups():
    groups = np.repeat(np.arange(100), 4)
    folds = _split_par_groupes(groups)
    assert sum(map(len, folds)) == len(groups)
    for a, b in combinations(folds, 2):
        assert not set(groups[a]).intersection(groups[b])
    with pytest.raises(ValueError):
        _split_par_groupes(np.zeros(20))


def test_multi():
    assert _sources_attendues({"source_attendue": "a.pdf + b.md"}) == {"a.pdf", "b.md"}


def test_extended(client):
    cfg = charger_config()
    questions = json.loads(
        (cfg.training_dir / "eval_extended_questions.json").read_text()
    )
    manifest = json.loads((cfg.training_dir / "dataset_manifest.json").read_text())
    excluded = set(manifest["excluded_from_reranker"])
    assert len(excluded) == len(questions) == 60
    assert all((q["source_attendue"] or q["question"]) in excluded for q in questions)
    h = client.get("/health?corpus=extended").json()
    assert h["nb_documents"] == 120 and h["modele"] and h["routeur"]
    q = questions[0]
    r = client.post(
        "/ask",
        json={
            "question": q["question"],
            "corpus": "extended",
            "mode": "hybrid",
            "top_k": 1,
        },
    ).json()
    assert r["seuil_abstention"] == r["seuil"]
    assert len(r["citations"]) == 1
    c = r["citations"][0]
    assert c["source"] == q["source_attendue"]
    assert c["proba_pertinence"] is not None
    assert "bm25" in c["scores_detail"]


@pytest.mark.parametrize("key,n", [("sample", 20), ("extended", 60)])
def test_reports(client, key, n):
    reports = client.get("/metrics", params={"corpus": key}).json()
    assert len(reports) == 6
    for e in reports:
        assert e["nb_questions"] == n and e["citations_inventees"] == 0
        assert "details" not in e
        assert 0 <= e["couverture_complete_at_3"] <= e["recall_at_3"] <= 1


def test_assets(client):
    for name in ["style.css", "app.js"]:
        assert client.get("/assets/" + name).status_code == 200
