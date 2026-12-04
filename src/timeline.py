"""Time analysis of the track catalogue (release year 1957–2020).

Everything is computed from the cleaned tracks frame, so the dashboard can
recalculate any year window on the fly without extra artifacts.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import AUDIO_FEATURES, REPORTS, TRACK_GENRES

MIN_TRACKS_PER_YEAR = 20

FOCUS_FEATURES = ["danceability", "energy", "valence", "acousticness",
                  "instrumentalness", "tempo", "duration_min"]


def yearly_stats(tracks: pd.DataFrame) -> pd.DataFrame:
    """One row per release year with volume, popularity and mean audio features."""
    g = tracks.groupby("release_year")
    out = g.agg(
        tracks=("track_id", "count"),
        popularity=("track_popularity", "mean"),
        **{f: (f, "mean") for f in FOCUS_FEATURES},
    ).reset_index()
    out = out[out["tracks"] >= MIN_TRACKS_PER_YEAR].copy()
    for col in ["popularity"] + FOCUS_FEATURES:
        out[col] = out[col].round(3)
    return out.sort_values("release_year").reset_index(drop=True)


def genre_year_share(tracks: pd.DataFrame,
                     min_tracks: int = MIN_TRACKS_PER_YEAR) -> pd.DataFrame:
    """Share of each playlist genre inside every release year (%)."""
    ct = pd.crosstab(tracks["release_year"], tracks["playlist_genre"])
    ct = ct.reindex(columns=TRACK_GENRES).fillna(0)
    total = ct.sum(axis=1)
    keep = total >= min_tracks
    share = ct.loc[keep].div(total[keep], axis=0) * 100
    return share.round(2)


def year_slice(tracks: pd.DataFrame, y0: int, y1: int, n_artists: int = 10) -> dict:
    """Full description of the catalogue inside a year window."""
    seg = tracks[(tracks["release_year"] >= y0) & (tracks["release_year"] <= y1)]
    if seg.empty:
        return {"y0": y0, "y1": y1, "tracks": 0}

    profile = seg[AUDIO_FEATURES].mean().round(3).to_dict()
    genre_mix = (seg["playlist_genre"].value_counts(normalize=True) * 100).round(1).to_dict()

    artists = seg["track_artist"].value_counts().head(n_artists)
    tracks_top = (
        seg.sort_values("track_popularity", ascending=False)
        .head(n_artists)[["track_name", "track_artist", "playlist_genre", "track_popularity"]]
    )

    return {
        "y0": int(y0),
        "y1": int(y1),
        "tracks": int(len(seg)),
        "artists": int(seg["track_artist"].nunique()),
        "popularity": round(float(seg["track_popularity"].mean()), 2),
        "genre_mix": {str(k): float(v) for k, v in genre_mix.items()},
        "profile": {k: float(v) for k, v in profile.items()},
        "top_artists": [{"artist": str(k), "tracks": int(v)} for k, v in artists.items()],
        "top_tracks": tracks_top.to_dict(orient="records"),
    }


def what_changed(tracks: pd.DataFrame, y0: int, y1: int) -> list[str]:
    """Compare two halves of the window: what got louder/faster/happier."""
    mid = (y0 + y1) // 2
    early = tracks[(tracks["release_year"] >= y0) & (tracks["release_year"] <= mid)]
    late = tracks[(tracks["release_year"] > mid) & (tracks["release_year"] <= y1)]
    if len(early) < 50 or len(late) < 50:
        return []

    rows = []
    for feat in ["energy", "danceability", "valence", "acousticness", "tempo"]:
        a, b = early[feat].mean(), late[feat].mean()
        delta = b - a
        if abs(delta) < 0.01 and feat != "tempo":
            continue
        direction = "выросла" if delta > 0 else "упала"
        unit = " BPM" if feat == "tempo" else ""
        rows.append(
            f"**{feat}** {direction} с {a:.2f} до {b:.2f}{unit} "
            f"({'+' if delta > 0 else ''}{delta:.2f})."
        )
    return rows


def decade_table(tracks: pd.DataFrame) -> pd.DataFrame:
    out = tracks.groupby("decade").agg(
        tracks=("track_id", "count"),
        artists=("track_artist", "nunique"),
        popularity=("track_popularity", "mean"),
        danceability=("danceability", "mean"),
        energy=("energy", "mean"),
        valence=("valence", "mean"),
        acousticness=("acousticness", "mean"),
        tempo=("tempo", "mean"),
    ).round(2)
    return out


def build(tracks: pd.DataFrame) -> dict:
    yearly = yearly_stats(tracks)
    payload = {
        "years": {"min": int(tracks["release_year"].min()),
                  "max": int(tracks["release_year"].max())},
        "yearly": yearly.to_dict(orient="records"),
        "decades": decade_table(tracks).reset_index().to_dict(orient="records"),
    }
    (REPORTS / "timeline.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    return payload


def load(tracks: pd.DataFrame) -> dict:
    path = REPORTS / "timeline.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return build(tracks)


def top_artists_range(tracks: pd.DataFrame, y0: int, y1: int, n: int = 10) -> pd.DataFrame:
    seg = tracks[(tracks["release_year"] >= y0) & (tracks["release_year"] <= y1)]
    agg = seg.groupby("track_artist").agg(
        tracks=("track_id", "count"),
        popularity=("track_popularity", "mean"),
    ).sort_values(["tracks", "popularity"], ascending=False).head(n).round(2)
    return agg


def popularity_by_genre_year(tracks: pd.DataFrame, y0: int, y1: int) -> pd.DataFrame:
    seg = tracks[(tracks["release_year"] >= y0) & (tracks["release_year"] <= y1)]
    out = seg.groupby(["release_year", "playlist_genre"])["track_popularity"].mean()
    return out.unstack().reindex(columns=TRACK_GENRES).round(2)


def normalize_profile(profile: dict) -> dict:
    """0–1 scale for radar-like display of a single year window."""
    ranges = {
        "danceability": (0, 1), "energy": (0, 1), "valence": (0, 1),
        "acousticness": (0, 1), "instrumentalness": (0, 1),
        "tempo": (60, 180), "duration_min": (1.5, 7),
    }
    out = {}
    for k, (lo, hi) in ranges.items():
        v = float(profile.get(k, 0))
        out[k] = round(float(np.clip((v - lo) / (hi - lo), 0, 1)), 3)
    return out
