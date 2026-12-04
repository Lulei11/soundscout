"""Content-based recommender built on audio-feature similarity.

Used by the dashboard: "find tracks that sound like this one" and
"find tracks that match a mood/genre profile".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import AUDIO_FEATURES


class ContentRecommender:
    def __init__(self, tracks: pd.DataFrame, features: list[str] | None = None):
        self.features = features or AUDIO_FEATURES
        self.tracks = tracks.reset_index(drop=True)
        X = self.tracks[self.features].to_numpy(dtype=float)
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        self.Z = Z / np.where(norms == 0, 1, norms)

    # ------------------------------------------------------------------
    def _top(self, scores: np.ndarray, k: int, mask: np.ndarray | None = None,
             exclude: int | None = None) -> pd.DataFrame:
        idx = np.arange(len(scores))
        if mask is not None:
            idx = idx[mask[idx]]
        if exclude is not None:
            idx = idx[idx != exclude]
        if len(idx) == 0:
            return pd.DataFrame()
        order = idx[np.argsort(-scores[idx])][:k]
        out = self.tracks.iloc[order][
            ["track_name", "track_artist", "playlist_genre", "track_popularity",
             "energy", "valence", "danceability", "tempo"]
        ].copy()
        out["similarity"] = np.round(scores[order], 3)
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------
    def similar_to_index(self, i: int, k: int = 10) -> pd.DataFrame:
        scores = self.Z @ self.Z[int(i)]
        return self._top(scores, k, exclude=int(i))

    def similar_to_track(self, track_name: str, k: int = 10) -> pd.DataFrame:
        matches = self.tracks.index[
            self.tracks["track_name"].str.contains(track_name, case=False, na=False,
                                                   regex=False)
        ]
        if len(matches) == 0:
            return pd.DataFrame()
        i = int(matches[0])
        scores = self.Z @ self.Z[i]
        return self._top(scores, k, exclude=i)

    def similar_to_profile(self, target: dict, genre: str | None = None,
                           k: int = 10) -> pd.DataFrame:
        row = np.array([[target.get(f, self.tracks[f].median()) for f in self.features]],
                       dtype=float)
        z = self.scaler.transform(row)[0]
        norm = np.linalg.norm(z)
        if norm:
            z = z / norm
        scores = self.Z @ z
        mask = None
        if genre:
            mask = (self.tracks["playlist_genre"] == genre).to_numpy()
        return self._top(scores, k, mask=mask)


def profile_from_energy_valence(energy: float, valence: float, danceability: float,
                                tempo: float, acousticness: float) -> dict:
    """Build a full audio-feature profile from a handful of user-facing sliders."""
    return {
        "danceability": danceability,
        "energy": energy,
        "loudness": -18 + 12 * energy,
        "speechiness": 0.05 + 0.15 * energy,
        "acousticness": acousticness,
        "instrumentalness": 0.05 + 0.35 * (1 - energy),
        "liveness": 0.18,
        "valence": valence,
        "tempo": tempo,
        "duration_min": 3.6,
    }
