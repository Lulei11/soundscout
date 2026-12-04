"""API smoke tests (FastAPI TestClient)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.main import app  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["users"] == 28546
    assert body["tracks"] == 28352


def test_personas_endpoint():
    body = client.get("/personas").json()
    assert body["k"] == 5
    assert len(body["personas"]) == 5
    assert sum(p["share_pct"] for p in body["personas"]) == pytest.approx(100, abs=2)


def test_predict_genre():
    r = client.post("/predict/genre", json={"age_group": "20~35", "gender": "Female"})
    assert r.status_code == 200
    body = r.json()
    assert body["top_genre"]
    assert 0 <= body["confidence"] <= 1
    assert len(body["probabilities"]) == 9
    total = sum(p["probability"] for p in body["probabilities"])
    assert total == pytest.approx(1, abs=1e-3)


def test_predict_track():
    r = client.post("/predict/track", json={"playlist_genre": "pop", "energy": 0.8})
    assert r.status_code == 200
    body = r.json()
    assert -20 < body["popularity"] < 130
    assert 0 <= body["hit_probability"] <= 1
    assert body["predicted_genre"] in ("pop", "rap", "rock", "latin", "r&b", "edm")
    assert sum(body["genre_probabilities"].values()) == pytest.approx(1, abs=1e-3)


def test_ar_score_contract():
    r = client.post("/ar-score", json={"playlist_genre": "pop", "energy": 0.8})
    assert r.status_code == 200
    body = r.json()
    for key in ("ar_score", "popularity", "hit_probability", "advice",
                "percentiles", "similar_hits", "verdict"):
        assert key in body
    assert 0 <= body["ar_score"] <= 100
    assert len(body["percentiles"]) >= 8
    assert body["similar_hits"]


def test_campaign_plan():
    r = client.post("/campaign/plan", json={
        "ages": ["20~35"], "genders": ["Female"], "genre": "Pop",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["segment"]["n_users"] > 100
    assert body["advice"]
    assert body["segment"]["genres"]


def test_timeline_and_validation():
    assert client.get("/timeline?y0=2015&y1=2019").status_code == 200
    assert client.get("/timeline?y0=2020&y1=2010").status_code == 422
    bad = client.post("/predict/track", json={"playlist_genre": "polka"})
    assert bad.status_code == 422
