"""FastAPI service for SoundScout (Spotify audience + catalogue intelligence).

Run locally:
    uvicorn api.main:app --reload --port 8000
Docs:
    http://localhost:8000/docs
"""
from __future__ import annotations

import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    ARRequest,
    CampaignRequest,
    GenreRequest,
    TrackRequest,
)
from src.ar_score import ARScorer
from src.config import (
    AGE_ORDER,
    CLEAN_TRACKS,
    CLEAN_USERS,
    METRICS_FILE,
    ML_GENRES,
    MODELS,
    REPORTS,
    TRACK_GENRES,
)
from src.features import AUDIO_ONLY, TRACK_CATEGORICAL, TRACK_NUMERIC
from src.features import user_feature_frame
from src.segment_intel import campaign_advice, campaign_snapshot
from src.timeline import year_slice

app = FastAPI(
    title="SoundScout API",
    version="1.0.0",
    description="Audience personas, genre/popularity prediction, A&R scoring "
                "and campaign planning on top of the Spotify survey + catalogue.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# lazy resources
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def users() -> pd.DataFrame:
    return pd.read_csv(CLEAN_USERS, low_memory=False)


@lru_cache(maxsize=1)
def tracks() -> pd.DataFrame:
    return pd.read_csv(CLEAN_TRACKS, low_memory=False)


@lru_cache(maxsize=1)
def bundles() -> dict:
    return {
        "user_genre": joblib.load(MODELS / "user_genre_model.joblib"),
        "popularity": joblib.load(MODELS / "track_popularity_model.joblib"),
        "hit": joblib.load(MODELS / "track_hit_model.joblib"),
        "genre": joblib.load(MODELS / "track_genre_model.joblib"),
    }


@lru_cache(maxsize=1)
def ar_scorer() -> ARScorer:
    b = bundles()
    return ARScorer(tracks(), b["popularity"], b["hit"], b["genre"])


def _track_frame(payload: dict) -> pd.DataFrame:
    row = {k: payload.get(k) for k in TRACK_NUMERIC + ["playlist_genre"]}
    row["key"] = int(payload.get("key", 5))
    row["mode"] = int(payload.get("mode", 1))
    row["release_year"] = int(payload.get("release_year", 2019))
    return pd.DataFrame([row])[TRACK_NUMERIC + TRACK_CATEGORICAL]


def _check_genre(genre: str) -> None:
    if genre not in TRACK_GENRES:
        raise HTTPException(422, f"playlist_genre must be one of {TRACK_GENRES}")


# --------------------------------------------------------------------------
# endpoints
# --------------------------------------------------------------------------
@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "users": int(len(users())),
        "tracks": int(len(tracks())),
        "models": sorted(bundles()),
    }


@app.get("/metrics")
def metrics() -> dict:
    if not METRICS_FILE.exists():
        raise HTTPException(404, "model_metrics.json not found")
    return json.loads(METRICS_FILE.read_text(encoding="utf-8"))


@app.get("/personas")
def personas() -> dict:
    path = REPORTS / "personas.json"
    if not path.exists():
        raise HTTPException(404, "personas.json not found — run src.personas")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/timeline")
def timeline_endpoint(y0: int = 1990, y1: int = 2020) -> dict:
    if y0 > y1:
        raise HTTPException(422, "y0 must be <= y1")
    snap = year_slice(tracks(), y0, y1)
    if not snap.get("tracks"):
        raise HTTPException(404, "no tracks in this window")
    return snap


@app.post("/predict/genre")
def predict_genre(req: GenreRequest) -> dict:
    if req.age_group not in AGE_ORDER:
        raise HTTPException(422, f"age_group must be one of {AGE_ORDER}")
    row = req.model_dump()
    row["age_index"] = AGE_ORDER.index(req.age_group)
    frame = user_feature_frame(pd.DataFrame([row]))
    bundle = bundles()["user_genre"]
    proba = bundle["pipeline"].predict_proba(frame)[0]
    pairs = sorted(
        ({"genre": str(c), "probability": round(float(p), 4)}
         for c, p in zip(bundle["classes"], proba)),
        key=lambda x: x["probability"], reverse=True,
    )
    return {
        "top_genre": pairs[0]["genre"],
        "confidence": pairs[0]["probability"],
        "probabilities": pairs,
        "note": "Taste is weakly predictable from the survey: accuracy is "
                "close to the majority-class baseline. Use the score as a "
                "weak signal, not a decision.",
    }


@app.post("/predict/track")
def predict_track(req: TrackRequest) -> dict:
    _check_genre(req.playlist_genre)
    frame = _track_frame(req.model_dump())
    b = bundles()
    popularity = float(b["popularity"]["pipeline"].predict(frame)[0])
    hit = float(b["hit"]["pipeline"].predict_proba(frame)[0, 1])
    proba = b["genre"]["model"].predict_proba(frame[AUDIO_ONLY])[0]
    classes = list(b["genre"]["classes"])
    top = int(np.argmax(proba))
    return {
        "popularity": round(popularity, 1),
        "hit_probability": round(hit, 4),
        "hit": bool(hit >= 0.5),
        "predicted_genre": classes[top],
        "genre_probabilities": {
            c: round(float(p), 4) for c, p in zip(classes, proba)
        },
    }


@app.post("/ar-score")
def ar_score(req: ARRequest) -> dict:
    _check_genre(req.playlist_genre)
    payload = req.model_dump()
    genre = payload.pop("playlist_genre")
    return ar_scorer().score(payload, genre)


@app.post("/campaign/plan")
def campaign_plan(req: CampaignRequest) -> dict:
    bad = [g for g in req.genders if g not in ("Female", "Male", "Others")]
    if bad:
        raise HTTPException(422, f"unknown genders: {bad}")
    if req.genre and req.genre not in ML_GENRES:
        raise HTTPException(422, f"genre must be one of {ML_GENRES}")
    snap = campaign_snapshot(
        users(), req.ages or None, req.genders or None, req.genre,
    )
    if snap["n_users"] < 50:
        raise HTTPException(404, "segment is too small (< 50 respondents)")
    return {
        "segment": snap,
        "advice": campaign_advice(snap, req.genre),
        "disclaimer": "Survey sample, not the full Spotify population. "
                      "Ad metrics are proxies (no impressions/clicks in data).",
    }
