"""Feature definitions shared by training, tests and the dashboard."""
from __future__ import annotations

import pandas as pd

from src.config import AUDIO_FEATURES

# --- user taste model -----------------------------------------------------
USER_CATEGORICAL = [
    "age_group",
    "gender",
    "plan",
    "usage_period",
    "content_pref",
    "mood_primary",
    "listening_freq",
    "discovery_method",
    "podcast_freq",
    "device_primary",
    "time_slot",
]
USER_NUMERIC = ["age_index", "rec_rating"]
USER_FEATURES = USER_CATEGORICAL + USER_NUMERIC

# --- track models ---------------------------------------------------------
TRACK_NUMERIC = AUDIO_FEATURES + ["key", "mode", "release_year"]
TRACK_CATEGORICAL = ["playlist_genre"]
TRACK_POP_FEATURES = TRACK_NUMERIC + TRACK_CATEGORICAL

AUDIO_ONLY = AUDIO_FEATURES + ["key", "mode"]


def user_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Select and type-cast the columns used by the taste model."""
    out = df[USER_FEATURES].copy()
    out["age_index"] = pd.to_numeric(out["age_index"], errors="coerce").fillna(2)
    out["rec_rating"] = pd.to_numeric(out["rec_rating"], errors="coerce").fillna(3)
    for col in USER_CATEGORICAL:
        out[col] = out[col].astype(str).fillna("Unknown")
    return out


def track_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df[TRACK_POP_FEATURES].copy()
    for col in TRACK_NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["playlist_genre"] = out["playlist_genre"].astype(str)
    return out


def audio_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df[AUDIO_ONLY].copy()
    for col in AUDIO_ONLY:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def default_user_row() -> dict:
    """A neutral profile used for feature-importance demos and tests."""
    return {
        "age_group": "20~35",
        "gender": "Female",
        "plan": "Free",
        "usage_period": "1 year to 2 years",
        "content_pref": "Music",
        "mood_primary": "Relaxation and stress relief",
        "listening_freq": "Daily",
        "discovery_method": "Recommendations",
        "podcast_freq": "Rarely",
        "device_primary": "Smartphone",
        "time_slot": "Evening",
        "age_index": 2,
        "rec_rating": 4,
    }
