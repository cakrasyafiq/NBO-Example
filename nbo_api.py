"""
NBO REST API
============
Expose model predictions over HTTP.

Run:
  uvicorn nbo_api:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os
from typing import List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from nbo_model import get_nbo

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "nbo_model_artifacts")


class RecommendRequest(BaseModel):
    email: str = Field(..., description="User email")
    basket: List[str] = Field(default_factory=list, description="Current basket item names")
    top_n: int = Field(default=5, ge=1, le=20, description="Number of recommendations")


class Recommendation(BaseModel):
    item: str
    score: float
    reason: str


class RecommendResponse(BaseModel):
    email: str
    basket: List[str]
    recommendations: List[Recommendation]


app = FastAPI(title="NBO Prediction API", version="1.0.0")


@app.on_event("startup")
def startup_load_models() -> None:
    """Load model artifacts one time when the API starts."""
    app.state.user_item_matrix = joblib.load(os.path.join(ARTIFACTS_DIR, "user_item_matrix.pkl"))
    app.state.similarity_df = joblib.load(os.path.join(ARTIFACTS_DIR, "similarity_matrix.pkl"))

    rules_path = os.path.join(ARTIFACTS_DIR, "association_rules.pkl")
    if os.path.exists(rules_path):
        app.state.rules = joblib.load(rules_path)
    else:
        app.state.rules = pd.DataFrame()

    menu = pd.read_csv(os.path.join(BASE_DIR, "datasets\\Menu.csv"), encoding="utf-8-sig")
    menu.columns = [c.replace("\ufeff", "").strip() for c in menu.columns]
    app.state.menu = menu


@app.get("/")
def root() -> dict:
    return {
        "message": "NBO Prediction API is running",
        "docs": "/docs",
        "health": "/health",
        "recommend": "/recommend",
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> dict:
    # Return a tiny response so browser auto-fetch does not log 404 noise.
    return {}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/recommend", response_model=RecommendResponse)
def recommend(payload: RecommendRequest) -> RecommendResponse:
    user_item_matrix = app.state.user_item_matrix

    if payload.email not in user_item_matrix.index:
        raise HTTPException(
            status_code=404,
            detail=f"User '{payload.email}' not found in trained data.",
        )

    recommendations = get_nbo(
        payload.email,
        payload.basket,
        user_item_matrix,
        app.state.similarity_df,
        app.state.rules,
        app.state.menu,
        top_n=payload.top_n,
    )

    return RecommendResponse(
        email=payload.email,
        basket=payload.basket,
        recommendations=[
            Recommendation(item=item, score=score, reason=reason)
            for item, score, reason in recommendations
        ],
    )
