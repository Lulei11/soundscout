"""Audience intelligence: free vs paid listeners, ad inventory and campaign planning.

All functions take the cleaned survey frame and return plain Python objects,
so they can be reused by the dashboard, the API and the reports.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import AGE_LABELS_RU, AGE_ORDER, GENDER_ORDER, ML_GENRES

PAID_PLANS = ["Student", "Individual", "Family", "Premium"]

CHANNELS = {
    "Recommendations": "Рекомендации Spotify",
    "Playlists": "Плейлисты",
    "Radio": "Радио",
    "Social media": "Соцсети",
    "Friends": "Друзья",
    "Search": "Поиск",
    "Others": "Другое",
}

CHANNEL_FLAGS = {
    "Recommendations": "disc_recommendations",
    "Playlists": "disc_playlists",
    "Radio": "disc_radio",
    "Social media": "disc_social_media",
    "Friends": "disc_friends",
    "Search": "disc_search",
    "Others": "disc_others",
}

MOOD_RU = {
    "Relaxation and stress relief": "расслабление",
    "Sadness or melancholy": "грусть",
    "Social gatherings or parties": "вечеринки",
    "Uplifting and motivational": "мотивация",
}

PLAN_RU = {
    "Free": "Free",
    "Student": "Student",
    "Individual": "Individual",
    "Family": "Family",
    "Premium": "Premium",
}


# --------------------------------------------------------------------------
def plan_group(users: pd.DataFrame) -> pd.Series:
    return pd.Series(
        np.where(users["plan"] == "Free", "Free", "Paid"),
        index=users.index, name="plan_group",
    )


def _share(series: pd.Series) -> dict[str, float]:
    vc = series.value_counts(normalize=True)
    return {str(k): round(float(v) * 100, 1) for k, v in vc.items()}


def _top(series: pd.Series, n: int = 4) -> list[tuple[str, float]]:
    vc = series.value_counts(normalize=True).head(n)
    return [(str(k), round(float(v) * 100, 1)) for k, v in vc.items()]


def _real(users: pd.DataFrame) -> pd.DataFrame:
    return users[users["genre_primary"].isin(ML_GENRES)]


# --------------------------------------------------------------------------
# free vs paid
# --------------------------------------------------------------------------
def plan_genre_share(users: pd.DataFrame) -> pd.DataFrame:
    """Share of each genre inside Free and inside Paid groups (%)."""
    u = users.assign(group=plan_group(users))
    real = u[u["genre_primary"].isin(ML_GENRES)]
    ct = pd.crosstab(real["genre_primary"], real["group"])
    ct = ct.reindex(index=ML_GENRES, columns=["Free", "Paid"]).fillna(0)
    return (ct.div(ct.sum(axis=0), axis=1) * 100).round(2)


def plan_lift(users: pd.DataFrame) -> pd.DataFrame:
    """How much each genre over-indexes in Free vs Paid (1.0 = no difference)."""
    share = plan_genre_share(users)
    overall = _real(users)["genre_primary"].value_counts(normalize=True)
    out = pd.DataFrame(index=share.index)
    for col in ("Free", "Paid"):
        out[f"{col} lift"] = [
            round(float(share.loc[g, col] / 100 / overall.get(g, np.nan)), 2)
            for g in share.index
        ]
    return out


def plan_profile(users: pd.DataFrame) -> pd.DataFrame:
    u = users.assign(group=plan_group(users))
    rows = []
    for group, seg in u.groupby("group"):
        real = seg[seg["genre_primary"].isin(ML_GENRES)]
        freq = seg[seg["listening_freq"] != "Context only"]
        rows.append({
            "group": group,
            "users": int(len(seg)),
            "share_pct": round(len(seg) / len(u) * 100, 1),
            "top_genre": real["genre_primary"].value_counts().idxmax() if len(real) else "—",
            "daily_pct": round(float((freq["listening_freq"] == "Daily").mean() * 100), 1)
            if len(freq) else 0.0,
            "avg_rating": round(float(seg["rec_rating"].mean()), 2),
            "premium_willing_pct": round(float((seg["premium_willing"] == "Yes").mean() * 100), 1),
            "podcast_pct": round(float((seg["content_pref"] == "Podcast").mean() * 100), 1),
            "mobile_pct": round(float((seg["device_primary"] != "Computer or laptop").mean() * 100), 1),
            "avg_years": round(float(seg["usage_index"].mean()), 2),
        })
    return pd.DataFrame(rows).set_index("group")


def plan_behavior(users: pd.DataFrame) -> dict:
    """Mood, device, time slot and channel mix for Free vs Paid."""
    u = users.assign(group=plan_group(users))
    out: dict = {}
    for group, seg in u.groupby("group"):
        out[group] = {
            "mood": _share(seg["mood_primary"]),
            "device": _share(seg["device_primary"]),
            "time_slot": _share(seg["time_slot"]),
            "channels": {CHANNELS[c]: round(float(seg[flag].mean() * 100), 1)
                         for c, flag in CHANNEL_FLAGS.items() if flag in seg},
            "genres": _share(seg[seg["genre_primary"].isin(ML_GENRES)]["genre_primary"]),
            "plans": _share(seg["plan"]),
        }
    return out


# --------------------------------------------------------------------------
# advertising
# --------------------------------------------------------------------------
def ad_summary(users: pd.DataFrame) -> dict:
    """Profile of the ad-supported tier + channel reach + conversion potential.

    The survey has no ad impressions/clicks, so every metric is an explicit
    proxy: the Free (ad-supported) tier is the ad inventory, discovery
    channels show where ads can be placed, premium_willing estimates churn.
    """
    free = users[users["plan"] == "Free"]
    paid = users[users["plan"] != "Free"]
    real_free = free[free["genre_primary"].isin(ML_GENRES)]
    freq_free = free[free["listening_freq"] != "Context only"]

    device_time = (
        free.groupby(["device_primary", "time_slot"]).size()
        .sort_values(ascending=False)
    )
    top_slots = [
        {"device": d, "time_slot": t,
         "share_pct": round(n / len(free) * 100, 1)}
        for (d, t), n in device_time.head(5).items()
    ]

    return {
        "n_users": int(len(users)),
        "n_free": int(len(free)),
        "free_share_pct": round(len(free) / len(users) * 100, 1),
        "free_daily_pct": round(float((freq_free["listening_freq"] == "Daily").mean() * 100), 1),
        "free_rating": round(float(free["rec_rating"].mean()), 2),
        "paid_rating": round(float(paid["rec_rating"].mean()), 2),
        "willing_to_pay_pct": round(float((free["premium_willing"] == "Yes").mean() * 100), 1),
        "willing_users": int((free["premium_willing"] == "Yes").sum()),
        "preferred_plans": _share(free[free["premium_willing"] == "Yes"]["premium_plan"]),
        "genres": [{"genre": g, "share_pct": s}
                   for g, s in _top(real_free["genre_primary"], 6)],
        "gender": _share(free["gender"]),
        "age": _share(free["age_group"]),
        "device": _share(free["device_primary"]),
        "time_slot": _share(free["time_slot"]),
        "channels": {CHANNELS[c]: round(float(free[flag].mean() * 100), 1)
                     for c, flag in CHANNEL_FLAGS.items() if flag in free},
        "top_placements": top_slots,
        "mood": _share(free["mood_primary"]),
    }


def ad_recommendations(summary: dict) -> list[str]:
    """Turn the numbers into concrete media-planning advice."""
    top_genre = summary["genres"][0]["genre"] if summary["genres"] else "—"
    top_placement = summary["top_placements"][0] if summary["top_placements"] else None
    best_channel = max(summary["channels"].items(), key=lambda kv: kv[1]) \
        if summary["channels"] else ("—", 0)
    top_mood = max(summary["mood"].items(), key=lambda kv: kv[1]) if summary["mood"] else ("—", 0)

    out = [
        f"**Аудитория рекламы — {summary['n_free']:,} человек ({summary['free_share_pct']}% всех "
        f"респондентов).** Это и есть рекламный инвентарь Spotify.".replace(",", " "),
        f"**Главный жанр для креатива — {top_genre}**: "
        f"{summary['genres'][0]['share_pct'] if summary['genres'] else 0}% бесплатных слушателей.",
        f"**Лучший канал** — {best_channel[0]} ({best_channel[1]}% аудитории). "
        f"Органику (плейлисты, рекомендации) стоит дополнять соцсетями и радио.",
        f"**Плейсмент** — "
    ]
    if top_placement:
        out[-1] += (f"{top_placement['device']} в {top_placement['time_slot']} "
                    f"({top_placement['share_pct']}% бесплатных пользователей).")
    out.append(
        f"**Конверсия в Premium**: {summary['willing_to_pay_pct']}% бесплатных готовы платить "
        f"({summary['willing_users']:,} человек) — реклама должна не раздражать, "
        f"иначе эта аудитория уйдёт в подписку (и из инвентаря).".replace(",", " ")
    )
    out.append(
        f"**Тон креатива** — {top_mood[0]} ({top_mood[1]}%): музыка как эмоция, "
        f"а не как фон."
    )
    return out


# --------------------------------------------------------------------------
# campaign planner
# --------------------------------------------------------------------------
def campaign_snapshot(users: pd.DataFrame, ages: list[str] | None = None,
                      genders: list[str] | None = None,
                      genre: str | None = None) -> dict:
    """Describe a target audience and produce a media plan."""
    seg = users.copy()
    if ages:
        seg = seg[seg["age_group"].isin(ages)]
    if genders:
        seg = seg[seg["gender"].isin(genders)]

    base_real = _real(users)
    base_genre = base_real["genre_primary"].value_counts(normalize=True)
    seg_real = seg[seg["genre_primary"].isin(ML_GENRES)]

    genre_mix = []
    for g, share in seg_real["genre_primary"].value_counts(normalize=True).head(5).items():
        genre_mix.append({
            "genre": str(g),
            "share_pct": round(float(share) * 100, 1),
            "lift": round(float(share / base_genre[g]), 2) if base_genre.get(g) else None,
        })

    target = seg_real if genre is None else seg_real[seg_real["genre_primary"] == genre]
    freq = seg[seg["listening_freq"] != "Context only"]

    def mode(series: pd.Series) -> tuple[str, float]:
        vc = series.value_counts(normalize=True)
        if not len(vc):
            return "—", 0.0
        return str(vc.index[0]), round(float(vc.iloc[0]) * 100, 1)

    device, device_pct = mode(seg["device_primary"])
    slot, slot_pct = mode(seg["time_slot"])
    mood, mood_pct = mode(seg["mood_primary"])
    channel_name, channel_pct = max(
        ((CHANNELS[c], round(float(seg[flag].mean() * 100), 1))
         for c, flag in CHANNEL_FLAGS.items() if flag in seg),
        key=lambda kv: kv[1], default=("—", 0.0),
    )

    return {
        "n_users": int(len(seg)),
        "share_pct": round(len(seg) / len(users) * 100, 1),
        "n_target": int(len(target)),
        "avg_rating": round(float(seg["rec_rating"].mean()), 2),
        "free_share_pct": round(float((seg["plan"] == "Free").mean() * 100), 1),
        "premium_willing_pct": round(float((seg["premium_willing"] == "Yes").mean() * 100), 1),
        "daily_pct": round(float((freq["listening_freq"] == "Daily").mean() * 100), 1)
        if len(freq) else 0.0,
        "podcast_pct": round(float((seg["content_pref"] == "Podcast").mean() * 100), 1),
        "genres": genre_mix,
        "gender": _share(seg["gender"]),
        "age": _share(seg["age_group"]),
        "device": {"value": device, "share_pct": device_pct},
        "time_slot": {"value": slot, "share_pct": slot_pct},
        "mood": {"value": mood, "share_pct": mood_pct},
        "channel": {"value": channel_name, "share_pct": channel_pct},
        "plan": _share(seg["plan"]),
    }


def campaign_advice(snap: dict, genre: str | None = None) -> list[str]:
    age_top = max(snap["age"].items(), key=lambda kv: kv[1]) if snap["age"] else ("—", 0)
    advice = [
        f"**Охват:** {snap['n_users']:,} респондентов ({snap['share_pct']}% выборки), "
        f"из них {snap['n_target']:,} слушают целевой жанр.".replace(",", " "),
        f"**Ядро:** {AGE_LABELS_RU.get(age_top[0], age_top[0])} лет ({age_top[1]}%).",
        f"**Устройство:** {snap['device']['value']} "
        f"({snap['device']['share_pct']}% сегмента) — туда идёт основной креатив.",
        f"**Время показа:** {snap['time_slot']['value']} "
        f"({snap['time_slot']['share_pct']}%).",
        f"**Канал:** {snap['channel']['value']} ({snap['channel']['share_pct']}%).",
        f"**Триггер:** {MOOD_RU.get(snap['mood']['value'], snap['mood']['value'])} "
        f"({snap['mood']['share_pct']}%).",
    ]
    if genre:
        lift_row = next((g for g in snap["genres"] if g["genre"] == genre), None)
        if lift_row:
            advice.append(
                f"**{genre} over-index:** x{lift_row['lift']} к среднему — "
                f"{lift_row['share_pct']}% сегмента слушают его."
            )
    advice.append(
        f"**Монетизация:** {snap['free_share_pct']}% сегмента на Free, "
        f"{snap['premium_willing_pct']}% готовы перейти на Premium."
    )
    return advice


def free_vs_paid_insights(users: pd.DataFrame) -> list[str]:
    prof = plan_profile(users)
    share = plan_genre_share(users)
    lift = plan_lift(users)

    free = prof.loc["Free"]
    paid = prof.loc["Paid"]
    top_free = share["Free"].idxmax()
    top_paid = share["Paid"].idxmax()
    biggest_gap = (share["Paid"] - share["Free"]).abs().idxmax()
    gap_dir = "платных" if share.loc[biggest_gap, "Paid"] > share.loc[biggest_gap, "Free"] else "бесплатных"

    return [
        f"**Free — {free['users']:,} человек ({free['share_pct']:.1f}%), Paid — "
        f"{paid['users']:,} ({paid['share_pct']:.1f}%).**".replace(",", " "),
        f"Топ-жанр у Free — **{top_free}** ({share.loc[top_free, 'Free']:.1f}%), "
        f"у Paid — **{top_paid}** ({share.loc[top_paid, 'Paid']:.1f}%).",
        f"Максимальный разрыв — **{biggest_gap}**: у {gap_dir} "
        f"{max(share.loc[biggest_gap, 'Free'], share.loc[biggest_gap, 'Paid']):.1f}% против "
        f"{min(share.loc[biggest_gap, 'Free'], share.loc[biggest_gap, 'Paid']):.1f}%.",
        f"Оценка рекомендаций: Free — **{free['avg_rating']}**, Paid — **{paid['avg_rating']}**.",
        f"Слушают ежедневно: Free — {free['daily_pct']}%, Paid — {paid['daily_pct']}%.",
        f"Готовы платить среди Free — {free['premium_willing_pct']}%. "
        f"Это верхняя граница конверсии в подписку.",
    ]
