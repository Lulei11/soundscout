"""Clean the two raw Spotify datasets and write tidy CSVs.

Raw sources
-----------
1. Spotify user research survey (28,546 respondents) - age, gender,
   favourite genre, subscription, listening habits.
   https://www.kaggle.com/datasets/coulsonlll/spotify-user-behavior-survey-data
2. TidyTuesday Spotify Songs (32,833 playlist-track rows) - audio features,
   popularity, playlist genre.
   https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-01-21

Run:  python -m src.prepare_data
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from src.config import (
    AGE_MID,
    AGE_ORDER,
    CLEAN_TRACKS,
    CLEAN_USERS,
    FREQ_ORDER,
    GENRE_ORDER,
    PLAN_ORDER,
    RAW_TRACKS,
    RAW_USERS,
    USAGE_ORDER,
    ensure_dirs,
)

# --------------------------------------------------------------------------
# Genre normalisation
# --------------------------------------------------------------------------
GENRE_MAP = {
    "melody": "Melody",
    "rap": "Rap",
    "pop": "Pop",
    "rock": "Rock",
    "classical": "Classical",
    "jazz": "Jazz",
    "electronic/dance": "Electronic/Dance",
    "dance": "Electronic/Dance",
    "kpop": "K-Pop",
    "k-pop": "K-Pop",
    "old songs": "Old Songs",
    "all": "All",
    "trending songs random": "Trending (random)",
}


def _norm_token(token: str) -> str:
    token = re.sub(r"\s+", " ", token.strip().lower())
    return GENRE_MAP.get(token, token.title())


def normalise_genre(raw: str) -> tuple[str, list[str]]:
    """Return (primary genre, list of mentioned genres).

    Multi-select answers such as "Classical & melody, dance" are split on
    "&" and ","; the first mentioned genre becomes the primary label.
    """
    if not isinstance(raw, str):
        return "Unknown", []
    text = raw.strip()
    parts = [p for p in re.split(r"[&,]", text) if p.strip()]
    genres: list[str] = []
    for part in parts:
        g = _norm_token(part)
        if g and g not in genres:
            genres.append(g)
    if not genres:
        return "Unknown", []
    primary = genres[0]
    if primary not in GENRE_ORDER:
        primary = "Other"
    return primary, genres


# --------------------------------------------------------------------------
# Users
# --------------------------------------------------------------------------
def _clean_plan(value: str) -> str:
    v = str(value).lower()
    if "free" in v:
        return "Free"
    if "student" in v:
        return "Student"
    if "family" in v:
        return "Family"
    if "individual" in v:
        return "Individual"
    if "premium" in v:
        return "Premium"
    return "Other"


def _clean_frequency(value: str) -> tuple[str, str]:
    """Split the mixed listening-frequency column into frequency + context."""
    raw = str(value).strip()
    canonical = {f.lower(): f for f in FREQ_ORDER}
    if raw.lower() in canonical:
        return canonical[raw.lower()], ""
    return "Context only", raw


def _flag(options: list[str], token: str) -> int:
    return int(any(token.lower() in o.lower() for o in options))


_DISCOVERY_MAP = {
    "recommendations": "Recommendations",
    "playlists": "Playlists",
    "radio": "Radio",
    "social media": "Social media",
    "friends": "Friends",
    "search": "Search",
    "others": "Others",
}

_DISCOVERY_FLAGS = {
    "Recommendations": "recommendations",
    "Playlists": "playlists",
    "Radio": "radio",
    "Social media": "social_media",
    "Friends": "friends",
    "Search": "search",
    "Others": "others",
}


def _canon_discovery(value: str) -> str:
    key = str(value).strip().lower()
    if key in ("", "nan", "none"):
        return "Unknown"
    return _DISCOVERY_MAP.get(key, "Others")



def clean_users(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)

    out["age_group"] = df["Age"].astype(str).str.strip()
    out["age_index"] = out["age_group"].map({a: i for i, a in enumerate(AGE_ORDER)})
    out["age_mid"] = out["age_group"].map(AGE_MID)

    out["gender"] = df["Gender"].astype(str).str.strip()

    out["usage_period"] = df["spotify_usage_period"].astype(str).str.strip()
    out["usage_index"] = out["usage_period"].map({u: i for i, u in enumerate(USAGE_ORDER)})

    out["plan"] = df["spotify_subscription_plan"].map(_clean_plan)
    out["premium_willing"] = (
        df["premium_sub_willingness"].astype(str).str.strip().str.title()
    )
    out["premium_plan"] = df["preffered_premium_plan"].fillna("Not specified")

    out["content_pref"] = df["preferred_listening_content"].astype(str).str.strip()

    genre_pairs = df["fav_music_genre"].map(normalise_genre)
    out["genre_primary"] = [p for p, _ in genre_pairs]
    out["genre_list"] = ["|".join(g) for _, g in genre_pairs]
    out["genre_n"] = [len(g) for _, g in genre_pairs]
    out["genre_multi"] = (out["genre_n"] > 1).astype(int)

    out["time_slot"] = df["music_time_slot"].astype(str).str.strip()

    mood_lists = (
        df["music_Influencial_mood"]
        .astype(str)
        .str.split(",")
        .map(lambda xs: [x.strip() for x in xs if x.strip()])
    )
    out["mood_primary"] = mood_lists.map(lambda xs: xs[0] if xs else "Unknown")
    out["mood_list"] = mood_lists.map("|".join)
    out["mood_n"] = mood_lists.map(len)
    for mood in [
        "Relaxation and stress relief",
        "Sadness or melancholy",
        "Social gatherings or parties",
        "Uplifting and motivational",
    ]:
        key = "mood_" + re.sub(r"[^a-z]+", "_", mood.lower()).strip("_")
        out[key] = mood_lists.map(lambda xs, m=mood: int(m in xs))

    freq_pairs = df["music_lis_frequency"].map(_clean_frequency)
    out["listening_freq"] = [f for f, _ in freq_pairs]
    out["listening_context"] = [c for _, c in freq_pairs]

    disc_lists = (
        df["music_expl_method"]
        .astype(str)
        .str.split(",")
        .map(lambda xs: [_canon_discovery(x) for x in xs if x.strip()])
    )
    out["discovery_list"] = disc_lists.map("|".join)
    out["discovery_primary"] = disc_lists.map(lambda xs: xs[0] if xs else "Unknown")
    out["discovery_n"] = disc_lists.map(len)
    for canon, name in _DISCOVERY_FLAGS.items():
        out[f"disc_{name}"] = disc_lists.map(lambda xs, c=canon: int(c in xs))
    # `discovery_method` stays the main channel for models/back-compat
    out["discovery_method"] = out["discovery_primary"]
    out["rec_rating"] = pd.to_numeric(df["music_recc_rating"], errors="coerce")
    out["rec_rating"] = out["rec_rating"].fillna(out["rec_rating"].median()).astype(int)

    device_lists = (
        df["spotify_listening_device"]
        .astype(str)
        .str.split(",")
        .map(lambda xs: [x.strip() for x in xs if x.strip()])
    )
    out["device_primary"] = device_lists.map(lambda xs: xs[0] if xs else "Unknown")
    out["device_list"] = device_lists.map("|".join)
    out["device_n"] = device_lists.map(len)
    for token, name in [
        ("Smartphone", "smartphone"),
        ("Computer", "computer"),
        ("Smart speakers", "smart_speaker"),
        ("Tablet", "tablet"),
        ("Wearable", "wearable"),
    ]:
        out[f"uses_{name}"] = device_lists.map(lambda xs, t=token: _flag(xs, t))

    out["podcast_freq"] = df["pod_lis_frequency"].astype(str).str.strip()
    out["podcast_genre"] = df["fav_pod_genre"].fillna("Not specified")
    out["podcast_format"] = df["preffered_pod_format"].fillna("Not specified")
    out["podcast_host_pref"] = df["pod_host_preference"].fillna("Not specified")
    out["podcast_duration"] = df["preffered_pod_duration"].fillna("Not specified")
    out["podcast_satisfaction"] = df["pod_variety_satisfaction"].astype(str).str.strip()

    # Bookkeeping
    out["age_group"] = pd.Categorical(out["age_group"], categories=AGE_ORDER, ordered=True)
    return out.reset_index(drop=True)


# --------------------------------------------------------------------------
# Tracks
# --------------------------------------------------------------------------
def clean_tracks(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out = out.dropna(subset=["track_name", "track_artist"])
    out = out.drop_duplicates(subset="track_id", keep="first")

    out["release_date"] = pd.to_datetime(
        out["track_album_release_date"], errors="coerce", format="mixed"
    )
    out["release_year"] = out["release_date"].dt.year
    year_median = out.loc[out["release_year"].between(1950, 2021), "release_year"].median()
    out["release_year"] = out["release_year"].where(
        out["release_year"].between(1950, 2021), year_median
    )
    out["release_year"] = out["release_year"].astype(int)
    out["decade"] = (out["release_year"] // 10 * 10).astype(int)

    out["duration_min"] = out["duration_ms"] / 60000.0
    out["duration_min"] = out["duration_min"].clip(0.3, 15)

    out["playlist_genre"] = out["playlist_genre"].str.lower().str.strip()
    out["playlist_subgenre"] = out["playlist_subgenre"].str.strip()

    out["mode_label"] = out["mode"].map({1: "Major", 0: "Minor"})

    keep = [
        "track_id", "track_name", "track_artist", "track_album_name",
        "playlist_genre", "playlist_subgenre", "track_popularity",
        "release_year", "decade", "duration_ms", "duration_min",
        "danceability", "energy", "key", "loudness", "mode", "mode_label",
        "speechiness", "acousticness", "instrumentalness", "liveness",
        "valence", "tempo",
    ]
    return out[keep].reset_index(drop=True)


# --------------------------------------------------------------------------
def main() -> None:
    ensure_dirs()

    users_raw = pd.read_excel(RAW_USERS)
    users = clean_users(users_raw)
    users.to_csv(CLEAN_USERS, index=False, encoding="utf-8")

    tracks_raw = pd.read_csv(RAW_TRACKS)
    tracks = clean_tracks(tracks_raw)
    tracks.to_csv(CLEAN_TRACKS, index=False, encoding="utf-8")

    print("=" * 64)
    print("USERS  raw:", users_raw.shape, "-> clean:", users.shape)
    print(users["gender"].value_counts().to_string())
    print("\nTop genres:")
    print(users["genre_primary"].value_counts().to_string())
    print("\nAge groups:")
    print(users["age_group"].value_counts().reindex(AGE_ORDER).to_string())
    print("\nListening frequency:")
    print(users["listening_freq"].value_counts().reindex(
        FREQ_ORDER + ["Context only"]).to_string())
    print("\nPlans:")
    print(users["plan"].value_counts().reindex(PLAN_ORDER).to_string())

    print("=" * 64)
    print("TRACKS raw:", tracks_raw.shape, "-> clean:", tracks.shape)
    print("Unique artists:", tracks["track_artist"].nunique())
    print("Genre share:")
    print((tracks["playlist_genre"].value_counts(normalize=True) * 100).round(1).to_string())
    print("Release years:", tracks["release_year"].min(), "-", tracks["release_year"].max())
    print("=" * 64)


if __name__ == "__main__":
    main()
