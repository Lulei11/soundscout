"""Pipeline + model sanity tests.

Run:  python -m pytest -q
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import (
    CLEAN_TRACKS,
    CLEAN_USERS,
    EXTERNAL_DIR,
    FIGURES,
    METRICS_FILE,
    ML_GENRES,
    MODELS,
    RAW_TRACKS,
    RAW_USERS,
    REPORTS,
)
from src.features import (
    AUDIO_ONLY,
    TRACK_CATEGORICAL,
    TRACK_NUMERIC,
    USER_FEATURES,
    default_user_row,
    user_feature_frame,
)
from src.prepare_data import (
    _clean_frequency,
    _clean_plan,
    clean_tracks,
    clean_users,
    normalise_genre,
)


# --------------------------------------------------------------------------
# cleaning helpers
# --------------------------------------------------------------------------
@pytest.mark.parametrize("raw,expected", [
    ("pop", "Pop"),
    (" Pop ", "Pop"),
    ("classical", "Classical"),
    ("Electronic/Dance", "Electronic/Dance"),
    ("Kpop", "K-Pop"),
    ("trending songs random", "Trending (random)"),
])
def test_normalise_genre_single(raw, expected):
    primary, genres = normalise_genre(raw)
    assert primary == expected
    assert genres == [expected]


def test_normalise_genre_multi_select():
    primary, genres = normalise_genre("Classical & melody, dance")
    assert primary == "Classical"
    assert set(genres) == {"Classical", "Melody", "Electronic/Dance"}


def test_normalise_genre_unknown():
    assert normalise_genre(None) == ("Unknown", [])
    assert normalise_genre("") == ("Unknown", [])


@pytest.mark.parametrize("raw,expected", [
    ("Free (ad-supported)", "Free"),
    ("Student Plan-Rs 59/month", "Student"),
    ("Family Plan-Rs 179/month", "Family"),
    ("Individual Plan- Rs 119/month", "Individual"),
    ("Premium (paid subscription)", "Premium"),
])
def test_clean_plan(raw, expected):
    assert _clean_plan(raw) == expected


def test_clean_frequency_splits_context():
    assert _clean_frequency("Daily") == ("Daily", "")
    freq, context = _clean_frequency("While Traveling")
    assert freq == "Context only"
    assert context == "While Traveling"


# --------------------------------------------------------------------------
# cleaning on real raw slices
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def users_slice() -> pd.DataFrame:
    raw = pd.read_excel(RAW_USERS, nrows=300)
    return clean_users(raw)


@pytest.fixture(scope="module")
def tracks_slice() -> pd.DataFrame:
    raw = pd.read_csv(RAW_TRACKS, nrows=800)
    return clean_tracks(raw)


def test_clean_users_schema(users_slice):
    for col in ["age_group", "gender", "genre_primary", "genre_list",
                "mood_primary", "listening_freq", "plan", "rec_rating",
                "uses_smartphone", "device_primary"]:
        assert col in users_slice.columns
    assert users_slice["gender"].isin(["Female", "Male", "Others"]).all()
    assert users_slice["rec_rating"].between(1, 5).all()


def test_clean_tracks_schema(tracks_slice):
    assert tracks_slice["track_id"].is_unique
    assert tracks_slice["duration_min"].between(0.3, 15).all()
    assert tracks_slice["playlist_genre"].isin(
        ["pop", "rap", "rock", "latin", "r&b", "edm"]).all()
    assert tracks_slice["release_year"].between(1950, 2021).all()


# --------------------------------------------------------------------------
# cleaned artifacts
# --------------------------------------------------------------------------
def test_clean_files_exist():
    assert CLEAN_USERS.exists(), "run python -m src.prepare_data"
    assert CLEAN_TRACKS.exists(), "run python -m src.prepare_data"


def test_clean_dataset_sizes():
    users = pd.read_csv(CLEAN_USERS, low_memory=False)
    tracks = pd.read_csv(CLEAN_TRACKS, low_memory=False)
    assert len(users) == 28546
    assert len(tracks) == 28352
    assert users["genre_primary"].isin(ML_GENRES).sum() == 27598
    assert tracks["track_id"].is_unique


def test_genre_shares_sum_to_100():
    users = pd.read_csv(CLEAN_USERS, low_memory=False)
    real = users[users["genre_primary"].isin(ML_GENRES)]
    shares = real["genre_primary"].value_counts(normalize=True)
    assert abs(shares.sum() - 1.0) < 1e-9


# --------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def model_bundle():
    paths = {
        "user": MODELS / "user_genre_model.joblib",
        "pop": MODELS / "track_popularity_model.joblib",
        "hit": MODELS / "track_hit_model.joblib",
        "genre": MODELS / "track_genre_model.joblib",
        "clusters": MODELS / "track_clusters.joblib",
    }
    if not all(p.exists() for p in paths.values()):
        pytest.skip("models missing — run python -m src.train_models")
    return {k: joblib.load(p) for k, p in paths.items()}


def test_user_model_predicts(model_bundle):
    row = user_feature_frame(pd.DataFrame([default_user_row()]))
    bundle = model_bundle["user"]
    proba = bundle["pipeline"].predict_proba(row)
    assert proba.shape == (1, len(bundle["classes"]))
    assert np.isclose(proba.sum(), 1.0, atol=1e-6)
    assert proba.max() <= 1.0
    assert set(bundle["classes"]).issubset(set(ML_GENRES))


def test_popularity_model_range(model_bundle):
    from src.features import track_feature_frame

    tracks = pd.read_csv(CLEAN_TRACKS, nrows=20)
    pred = model_bundle["pop"]["pipeline"].predict(track_feature_frame(tracks))
    assert len(pred) == 20
    assert np.isfinite(pred).all()
    assert (pred > -20).all() and (pred < 130).all()


def test_hit_model_probabilities(model_bundle):
    from src.features import track_feature_frame

    tracks = pd.read_csv(CLEAN_TRACKS, nrows=20)
    proba = model_bundle["hit"]["pipeline"].predict_proba(track_feature_frame(tracks))
    assert proba.shape == (20, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_track_genre_model(model_bundle):
    from src.features import audio_feature_frame

    tracks = pd.read_csv(CLEAN_TRACKS, nrows=20)
    bundle = model_bundle["genre"]
    proba = bundle["model"].predict_proba(audio_feature_frame(tracks))
    assert proba.shape == (20, len(bundle["classes"]))
    assert list(audio_feature_frame(tracks).columns) == bundle["features"]


def test_metrics_file_is_consistent():
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    for name in ["user_genre_classifier", "track_popularity_regressor",
                 "track_hit_classifier", "track_genre_classifier",
                 "track_clusters"]:
        assert name in metrics["models"]
    genre = metrics["models"]["track_genre_classifier"]["scores"]
    assert genre["accuracy"] > 0.45
    assert genre["accuracy"] > 2 * genre["baseline_accuracy"]
    hits = metrics["models"]["track_hit_classifier"]["scores"]
    assert 0.65 <= hits["roc_auc"] <= 1.0
    pop = metrics["models"]["track_popularity_regressor"]["scores"]
    assert pop["r2"] > 0.05


def test_insights_report_exists():
    report = FIGURES.parent / "insights.md"
    assert report.exists(), "run python -m src.analysis"
    text = report.read_text(encoding="utf-8")
    assert "Топ жанров" in text or "топ жанров" in text.lower()
    assert "Cramér" in text


# --------------------------------------------------------------------------
# hypotheses + external data
# --------------------------------------------------------------------------
def test_hypotheses_report_contract():
    path = REPORTS / "hypotheses.json"
    assert path.exists(), "run python -m src.hypotheses"
    data = json.loads(path.read_text(encoding="utf-8"))
    hyps = data["hypotheses"]
    assert len(hyps) >= 10
    assert data["n_hypotheses"] == len(hyps)
    allowed = {"Подтверждается", "Частично подтверждается",
               "Опровергается", "Нет данных"}
    for h in hyps:
        assert set(h) >= {"id", "title", "verdict", "metric", "evidence",
                          "caveat", "action", "source"}
        assert h["verdict"] in allowed
    verdicts = {h["verdict"] for h in hyps}
    assert "Опровергается" in verdicts and "Нет данных" in verdicts
    assert (REPORTS / "hypotheses.md").exists()
    assert (FIGURES / "47_hypotheses.png").exists()


def test_external_datasets_are_labeled():
    habits = EXTERNAL_DIR / "habits2026" / "music_streaming_habits_2026.csv"
    global_trends = (EXTERNAL_DIR / "global_trends" /
                     "Global_Music_Streaming_Listener_Preferences.csv")
    assert habits.exists() and global_trends.exists()
    h = pd.read_csv(habits)
    g = pd.read_csv(global_trends)
    assert {"platform", "subscription", "discover_weekly_user"} <= set(h.columns)
    assert {"Streaming Platform", "Subscription Type"} <= set(g.columns)
    assert h["platform"].isin(["Spotify", "Apple Music"]).sum() > 1000



# --------------------------------------------------------------------------
# recommender
# --------------------------------------------------------------------------
def test_content_recommender():
    from src.recommend import ContentRecommender

    tracks = pd.read_csv(CLEAN_TRACKS, nrows=1500)
    rec = ContentRecommender(tracks)
    out = rec.similar_to_index(0, k=5)
    assert len(out) == 5
    assert (out["similarity"] <= 1.0 + 1e-9).all()
    assert out["track_name"].notna().all()
