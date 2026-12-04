"""A&R scoring: explain whether a track can become a hit and what to change.

Combines three trained models with percentile diagnostics inside a genre,
so the output is actionable and honest ("звучит как pop, но энергия выше,
чем у 80% хитов — попробуйте снизить").

Formula of the A&R score (documented on purpose):
    ar_score = 100 * (0.55 * hit_probability + 0.45 * hit_profile_fit)
where hit_profile_fit is 1 - mean(|z|) between the track and the average
profile of the genre's top-10% most popular tracks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import AUDIO_FEATURES, TRACK_GENRES
from src.features import AUDIO_ONLY, TRACK_CATEGORICAL, TRACK_NUMERIC, audio_feature_frame

# feature -> (weight in fit, min meaningful delta)
ADVICE_FEATURES = {
    "danceability": 0.09,
    "energy": 0.09,
    "valence": 0.09,
    "acousticness": 0.07,
    "instrumentalness": 0.07,
    "speechiness": 0.05,
    "liveness": 0.05,
    "tempo": 9.0,          # BPM
    "duration_min": 0.6,   # minutes
}

FEATURE_RU = {
    "danceability": "танцевальность",
    "energy": "энергия",
    "valence": "настроение (valence)",
    "acousticness": "акустичность",
    "instrumentalness": "инструментальность",
    "speechiness": "речитативность",
    "liveness": "живое звучание",
    "tempo": "темп",
    "duration_min": "длительность",
}


class ARScorer:
    def __init__(self, tracks: pd.DataFrame, pop_bundle: dict,
                 hit_bundle: dict, genre_bundle: dict):
        self.tracks = tracks.reset_index(drop=True)
        self.pop = pop_bundle
        self.hit = hit_bundle
        self.genre_model = genre_bundle

        self.scaler = StandardScaler().fit(self.tracks[AUDIO_FEATURES].to_numpy(float))
        Z = self.scaler.transform(self.tracks[AUDIO_FEATURES].to_numpy(float))

        # per-genre index cache
        self._genre_idx = {g: np.where(self.tracks["playlist_genre"] == g)[0]
                           for g in TRACK_GENRES}
        self._targets: dict[str, dict] = {}
        self._hit_idx: dict[str, np.ndarray] = {}
        for g, idx in self._genre_idx.items():
            if len(idx) < 30:
                continue
            pop = self.tracks.loc[idx, "track_popularity"]
            cut = pop.quantile(0.9)
            hits = idx[pop >= cut]
            self._hit_idx[g] = hits
            self._targets[g] = self.tracks.loc[hits, AUDIO_FEATURES].mean().to_dict()
        self._Z = Z

    # ------------------------------------------------------------------
    def _percentile(self, genre: str, feature: str, value: float) -> float:
        idx = self._genre_idx.get(genre)
        if idx is None or len(idx) == 0:
            return 50.0
        col = self.tracks.loc[idx, feature].to_numpy(float)
        return round(float((col < value).mean() * 100), 1)

    def _fit(self, genre: str, feats: dict) -> float:
        target = self._targets.get(genre)
        if not target:
            return 0.5
        diffs = []
        weights = []
        for f, tol in ADVICE_FEATURES.items():
            tv = float(target.get(f, feats.get(f, 0)))
            v = float(feats.get(f, tv))
            diffs.append(min(abs(v - tv) / (tol * 4), 1.0))
            weights.append(1.0)
        return float(1 - np.average(diffs, weights=weights))

    def _similar_hits(self, genre: str, feats: dict, k: int = 5) -> list[dict]:
        hits = self._hit_idx.get(genre)
        if hits is None or len(hits) == 0:
            return []
        z = self.scaler.transform(np.array([[feats[f] for f in AUDIO_FEATURES]], float))[0]
        n = np.linalg.norm(z)
        if n == 0:
            return []
        z = z / n
        hz = self._Z[hits]
        norms = np.linalg.norm(hz, axis=1, keepdims=True)
        norms[norms == 0] = 1
        sims = (hz / norms) @ z
        order = np.argsort(-sims)[:k]
        rows = self.tracks.loc[hits[order],
                               ["track_name", "track_artist", "track_popularity"]]
        out = rows.to_dict(orient="records")
        for row, s in zip(out, sims[order]):
            row["similarity"] = round(float(s), 3)
        return out

    # ------------------------------------------------------------------
    def score(self, features: dict, genre: str | None = None) -> dict:
        row = {f: float(features.get(f, 0.0)) for f in AUDIO_FEATURES}
        row.update({
            "key": int(features.get("key", 5)),
            "mode": int(features.get("mode", 1)),
            "release_year": int(features.get("release_year", 2019)),
            "playlist_genre": genre or TRACK_GENRES[0],
        })
        frame = pd.DataFrame([row])[TRACK_NUMERIC + TRACK_CATEGORICAL]

        popularity = float(self.pop["pipeline"].predict(frame)[0])
        hit_prob = float(self.hit["pipeline"].predict_proba(frame)[0, 1])

        genre_proba = self.genre_model["model"].predict_proba(
            frame[AUDIO_ONLY])[0]
        classes = list(self.genre_model["classes"])
        predicted_genre = classes[int(np.argmax(genre_proba))]

        target = self._targets.get(row["playlist_genre"], {})
        fit = self._fit(row["playlist_genre"], row)
        ar_score = 100 * (0.55 * hit_prob + 0.45 * fit)

        percentiles = []
        for f in ADVICE_FEATURES:
            percentiles.append({
                "feature": f,
                "label": FEATURE_RU[f],
                "value": round(float(row[f]), 3),
                "percentile": self._percentile(row["playlist_genre"], f, row[f]),
                "target": round(float(target.get(f, row[f])), 3),
                "target_percentile": self._percentile(
                    row["playlist_genre"], f, float(target.get(f, row[f]))),
            })
        percentiles.sort(key=lambda p: p["percentile"])

        advice = []
        for f, tol in ADVICE_FEATURES.items():
            if not target:
                break
            v, tv = float(row[f]), float(target[f])
            delta = tv - v
            if abs(delta) < tol:
                continue
            direction = "увеличить" if delta > 0 else "снизить"
            unit = " BPM" if f == "tempo" else (" мин" if f == "duration_min" else "")
            advice.append(
                f"{direction.capitalize()} **{FEATURE_RU[f]}**: у вас {v:.2f}{unit}, "
                f"у среднего хита в {row['playlist_genre']} — {tv:.2f}{unit}."
            )
        if not advice:
            advice.append("Профиль уже близок к среднему хиту жанра — "
                          "сильных правок по звучанию не нужно.")

        if ar_score >= 70:
            verdict = "Сильный кандидат: звучание близко к хитам жанра."
        elif ar_score >= 55:
            verdict = "Средний потенциал: есть точки роста, см. рекомендации."
        else:
            verdict = "Слабый потенциал: профиль заметно отличается от хитов жанра."

        return {
            "genre": row["playlist_genre"],
            "popularity": round(popularity, 1),
            "hit_probability": round(hit_prob, 4),
            "predicted_genre": predicted_genre,
            "genre_match": {c: round(float(p), 4) for c, p in zip(classes, genre_proba)},
            "ar_score": round(ar_score, 1),
            "hit_profile_fit": round(fit * 100, 1),
            "percentiles": percentiles,
            "advice": advice,
            "similar_hits": self._similar_hits(row["playlist_genre"], row),
            "verdict": verdict,
        }
