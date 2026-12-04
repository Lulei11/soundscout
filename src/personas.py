"""Audience personas: discover listener segments with KMeans and describe them.

Output:
  reports/personas.json           - machine-readable persona profiles
  reports/tables/50_personas.csv  - flat table
  reports/figures/50_personas.png - comparison chart

Run:  python -m src.personas
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    AGE_LABELS_RU,
    CLEAN_USERS,
    FIGURES,
    ML_GENRES,
    RANDOM_STATE,
    REPORTS,
    TABLES,
    ensure_dirs,
)

GREEN = "#1DB954"
DARK = "#191414"
GREY = "#9E9E9E"

K = 5

# Clustering runs on *behaviour* only: demographics are descriptors, not drivers.
# (Survey taste is almost independent of age/gender, so clustering on them
#  just reproduces age buckets — useless for a product.)
CLUSTER_FEATURES = [
    "plan", "content_pref", "mood_primary", "listening_freq",
    "discovery_method", "device_primary", "time_slot", "podcast_freq",
]
NUM_FEATURES = ["rec_rating"]

GENRE_PERSONA = {
    "Melody": "Романтики",
    "Classical": "Классики",
    "Rap": "Хип-хоп драйв",
    "Pop": "Поп-аудитория",
    "Rock": "Рок-комьюнити",
    "Jazz": "Джаз-клуб",
    "Electronic/Dance": "Танцпол",
    "K-Pop": "K-Pop фанбаза",
    "Old Songs": "Ностальгия",
}

TRAIT_LABELS: dict[str, dict[str, str]] = {
    "plan": {
        "Free": "Free-тариф", "Student": "студенты", "Individual": "индивидуальный",
        "Family": "семейный", "Premium": "Premium",
    },
    "gender": {"Female": "женщины", "Male": "мужчины", "Others": "другое"},
    "age_group": {k: v for k, v in AGE_LABELS_RU.items()},
    "mood_primary": {
        "Relaxation and stress relief": "для релакса",
        "Sadness or melancholy": "меланхолики",
        "Social gatherings or parties": "вечеринки",
        "Uplifting and motivational": "мотивация",
    },
    "device_primary": {
        "Smartphone": "смартфон", "Computer": "ПК", "Smart Speaker": "колонка",
        "Tablet": "планшет", "Wearable": "часы",
    },
    "time_slot": {
        "Morning": "утро", "Afternoon": "день", "Evening": "вечер", "Night": "ночь",
    },
    "discovery_method": {
        "Recommendations": "рекомендации", "Playlists": "плейлисты",
        "Radio": "радио", "Social media": "соцсети", "Friends": "друзья",
        "Search": "поиск", "Others": "другое",
    },
    "listening_freq": {
        "Daily": "каждый день", "Several times a week": "несколько раз в неделю",
        "Once a week": "раз в неделю", "Rarely": "редко", "Never": "никогда",
        "Context only": "по ситуации",
    },
    "content_pref": {"Music": "музыка", "Podcast": "подкасты"},
}

TRAIT_COLS = list(TRAIT_LABELS)


def _onehot(users: pd.DataFrame):
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    Xc = enc.fit_transform(users[CLUSTER_FEATURES].astype(str))
    Xn = StandardScaler().fit_transform(users[NUM_FEATURES].fillna(0))
    return np.hstack([Xc, Xn])


def _top(series: pd.Series, n: int = 3) -> list[tuple[str, float]]:
    vc = series.value_counts(normalize=True).head(n)
    return [(str(k), round(float(v) * 100, 1)) for k, v in vc.items()]


def _distinctive(seg: pd.DataFrame, users: pd.DataFrame) -> dict:
    """Attribute where the segment over-indexes the most (lift vs whole sample)."""
    best = {"lift": 1.0, "column": "", "value": "", "share_pct": 0.0}
    for col in TRAIT_COLS:
        base = users[col].value_counts(normalize=True)
        vc = seg[col].value_counts(normalize=True)
        for val, share in vc.items():
            if col == "content_pref" and val == "Music":
                continue  # Music is the default, uninformative
            if share < 0.25 or val not in base.index:
                continue
            lift = float(share / base[val]) if base[val] else 0.0
            if lift > best["lift"]:
                best = {"lift": round(lift, 2), "column": col, "value": str(val),
                        "share_pct": round(float(share) * 100, 1)}
    return best


def _label(column: str, value: str) -> str:
    return TRAIT_LABELS.get(column, {}).get(value, value)


def _rating_label(avg: float) -> str | None:
    if avg <= 2.2:
        return "скептики"
    if avg >= 4.2:
        return "фанаты рекомендаций"
    return None


def _unique_name(base: str, used: set[str]) -> str:
    if base not in used:
        used.add(base)
        return base
    roman = ["II", "III", "IV", "V", "VI"]
    for suffix in roman:
        name = f"{base} {suffix}"
        if name not in used:
            used.add(name)
            return name
    return base


def build() -> dict:
    users = pd.read_csv(CLEAN_USERS, low_memory=False)
    real = users[users["genre_primary"].isin(ML_GENRES)]

    X = _onehot(users)
    km = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE).fit(X)
    users["persona_id"] = km.labels_

    rng = np.random.default_rng(RANDOM_STATE)
    sample = rng.choice(len(X), size=min(5000, len(X)), replace=False)
    sil = float(silhouette_score(X[sample], users["persona_id"].to_numpy()[sample]))

    base_genre = real["genre_primary"].value_counts(normalize=True)
    personas = []
    used: set[str] = set()

    for pid in range(K):
        seg = users[users["persona_id"] == pid]
        seg_real = seg[seg["genre_primary"].isin(ML_GENRES)]
        genre_mix = _top(seg["genre_primary"], 3) if len(seg_real) else []
        top_genre = genre_mix[0][0] if genre_mix else "Unknown"
        trait = _distinctive(seg, users)
        avg_rating = round(float(seg["rec_rating"].mean()), 2)
        rating_label = _rating_label(avg_rating)
        trait_label = _label(trait["column"], trait["value"]) if trait["column"] else ""
        base_name = GENRE_PERSONA.get(top_genre, "Слушатели")
        if rating_label:
            base_name = f"{base_name} · {rating_label}"
            subtitle = trait_label
        else:
            if trait_label:
                base_name = f"{base_name} · {trait_label}"
            subtitle = rating_label or ""

        profile = {
            "id": f"P{pid + 1}",
            "cluster": pid,
            "name": _unique_name(base_name, used),
            "subtitle": subtitle,
            "rating_label": rating_label,
            "size": int(len(seg)),
            "share_pct": round(len(seg) / len(users) * 100, 1),
            "top_genre": top_genre,
            "trait": trait,
            "genres": [{"genre": g, "share_pct": s} for g, s in genre_mix],
            "gender_mix": _top(seg["gender"], 3),
            "age_mix": _top(seg["age_group"], 5),
            "plan_mix": _top(seg["plan"], 5),
            "mood": _top(seg["mood_primary"], 2),
            "device": _top(seg["device_primary"], 2),
            "time_slot": _top(seg["time_slot"], 2),
            "discovery": _top(seg["discovery_method"], 2),
            "listening_freq": _top(seg["listening_freq"], 3),
            "avg_rating": avg_rating,
            "free_share_pct": round(float((seg["plan"] == "Free").mean() * 100), 1),
            "podcast_share_pct": round(float((seg["content_pref"] == "Podcast").mean() * 100), 1),
            "premium_willing_pct": round(float((seg["premium_willing"] == "Yes").mean() * 100), 1),
        }

        if top_genre in base_genre.index:
            p = (seg_real["genre_primary"] == top_genre).mean()
            profile["genre_lift"] = round(float(p / base_genre[top_genre]), 2)
        else:
            profile["genre_lift"] = None

        profile["genres"] = [
            {**g, "lift": round(float(
                (seg_real["genre_primary"] == g["genre"]).mean()
                / base_genre.get(g["genre"], 1)), 2)}
            for g in profile["genres"]
        ]
        personas.append(profile)

    personas.sort(key=lambda p: p["size"], reverse=True)
    for i, p in enumerate(personas, start=1):
        p["rank"] = i

    # ---- chart -----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2),
                             gridspec_kw={"width_ratios": [1.2, 1]})
    names = [p["name"] for p in personas][::-1]
    sizes = [p["size"] for p in personas][::-1]
    shares = [p["share_pct"] for p in personas][::-1]
    bars = axes[0].barh(names, sizes, color=GREEN, height=0.62)
    for b, n, s in zip(bars, sizes, shares):
        axes[0].text(b.get_width() + 100, b.get_y() + b.get_height() / 2,
                     f"{n:,} ({s}%)".replace(",", " "), va="center", fontsize=9.5,
                     fontweight="bold")
    axes[0].set_xlim(0, max(sizes) * 1.28)
    axes[0].set_title("Размер персоны")
    axes[0].set_xlabel("Респондентов")
    axes[0].spines[["top", "right"]].set_visible(False)

    ratings = [p["avg_rating"] for p in personas][::-1]
    colors = [DARK if r < 3.2 else GREEN for r in ratings]
    axes[1].barh(names, ratings, color=colors, height=0.62)
    axes[1].axvline(users["rec_rating"].mean(), color=DARK, ls="--", lw=1.2,
                    label=f"среднее {users['rec_rating'].mean():.2f}")
    axes[1].set_xlim(0, 5)
    axes[1].set_title("Оценка рекомендаций Spotify (1–5)")
    axes[1].set_xlabel("Средняя оценка")
    axes[1].legend(loc="lower right", frameon=False)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.suptitle("Персоны аудитории: сегменты, найденные KMeans (k=5)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "50_personas.png")
    plt.close(fig)

    table = pd.DataFrame([{
        "persona": p["name"],
        "id": p["id"],
        "size": p["size"],
        "share_pct": p["share_pct"],
        "top_genre": p["top_genre"],
        "trait": f"{p['trait']['column']}={p['trait']['value']} (x{p['trait']['lift']})",
        "genre_lift": p["genre_lift"],
        "avg_rating": p["avg_rating"],
        "free_share_pct": p["free_share_pct"],
        "top_device": p["device"][0][0] if p["device"] else "",
        "top_mood": p["mood"][0][0] if p["mood"] else "",
    } for p in personas])
    table.to_csv(TABLES / "50_personas.csv", index=False, encoding="utf-8")

    payload = {
        "method": f"KMeans по поведению и привычкам (k={K}), демография — описание",
        "silhouette": round(sil, 4),
        "n_users": int(len(users)),
        "k": K,
        "personas": personas,
    }
    (REPORTS / "personas.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"  personas -> {REPORTS / 'personas.json'}  silhouette={sil:.3f}")
    for p in personas:
        print(f"   {p['rank']}. {p['name']:<34} {p['size']:>6,} "
              f"({p['share_pct']:>4.1f}%)  top={p['top_genre']:<16} "
              f"lift={p['genre_lift']}".replace(",", " "))
    return payload


def load() -> dict:
    path = REPORTS / "personas.json"
    if not path.exists():
        return build()
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    ensure_dirs()
    build()
