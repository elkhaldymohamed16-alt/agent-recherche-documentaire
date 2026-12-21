from typing import Literal
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field


router = APIRouter()
Corpus = Literal["sample", "extended"]
Mode = Literal["tfidf", "hybrid", "bm25", "lsa", "ml"]


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    question: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=5)
    mode: Mode | None = None
    corpus: Corpus = "sample"


def catalogue(request, corpus):
    service = request.app.state.catalogue
    if corpus not in service.indexes:
        raise HTTPException(503, "Corpus à générer")
    return service


@router.get("/health")
def health(request: Request, corpus: Corpus = "sample"):
    return catalogue(request, corpus).health(corpus)


@router.get("/metrics")
def metrics(request: Request, corpus: Corpus = "sample"):
    service = catalogue(request, corpus)
    if corpus not in service.rapports:
        raise HTTPException(503, "Évaluation à lancer")
    return service.rapports[corpus]


@router.post("/ask")
def ask(payload: Question, request: Request):
    service = catalogue(request, payload.corpus)
    mode = payload.mode or service.cfg.retrieval_mode
    if mode in {"ml", "hybrid"} and not service.ranker.model_bundle:
        raise HTTPException(503, "Modèle à entraîner")
    result = service.ranker.repondre(
        payload.question, service.indexes[payload.corpus], payload.top_k, mode
    )
    return {
        **result.to_dict(),
        "seuil_abstention": result.seuil,
        "corpus": payload.corpus,
    }
