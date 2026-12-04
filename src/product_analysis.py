"""Product analytics layer: free vs paid, advertising, timeline, personas.

Produces the figures and the product report used by the dashboard and landing:
  reports/figures/44_free_vs_paid.png
  reports/figures/45_years.png
  reports/figures/46_ads.png
  reports/product_insights.md
  reports/product_summary.json

Run:  python -m src.product_analysis
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from src import personas as personas_mod
from src import timeline
from src.config import (
    AGE_LABELS_RU,
    AGE_ORDER,
    CLEAN_TRACKS,
    CLEAN_USERS,
    FIGURES,
    GENDER_ORDER,
    PLAN_ORDER,
    REPORTS,
    TABLES,
    ensure_dirs,
)
from src.segment_intel import (
    CHANNELS,
    MOOD_RU,
    ad_recommendations,
    ad_summary,
    free_vs_paid_insights,
    plan_behavior,
    plan_genre_share,
    plan_lift,
    plan_profile,
)

GREEN = "#1DB954"
DARK = "#191414"
GREY = "#9E9E9E"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans", "axes.titleweight": "bold",
    "axes.titlesize": 12.5,
})


def _save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print(f"  figure -> {name}.png")


# --------------------------------------------------------------------------
def free_vs_paid(users: pd.DataFrame) -> dict:
    share = plan_genre_share(users)
    lift = plan_lift(users)
    prof = plan_profile(users)
    behavior = plan_behavior(users)

    share.to_csv(TABLES / "44_free_vs_paid_genres.csv", encoding="utf-8")
    prof.to_csv(TABLES / "44_free_vs_paid_profile.csv", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2),
                             gridspec_kw={"width_ratios": [1.55, 1]})
    x = np.arange(len(share))
    w = 0.38
    axes[0].bar(x - w / 2, share["Free"], w, label="Free (с рекламой)", color=GREY)
    axes[0].bar(x + w / 2, share["Paid"], w, label="Платные", color=GREEN)
    axes[0].set_xticks(x, share.index, rotation=20, ha="right")
    axes[0].yaxis.set_major_formatter(PercentFormatter(decimals=0, xmax=100))
    axes[0].set_ylabel("Доля внутри группы, %")
    axes[0].set_title("Что слушают Free и платные")
    axes[0].legend(frameon=False)
    axes[0].spines[["top", "right"]].set_visible(False)

    metrics = pd.DataFrame({
        "тариф": PLAN_ORDER,
        "доля, %": [round(float((users["plan"] == p).mean() * 100), 1)
                    for p in PLAN_ORDER],
    }).set_index("тариф")
    colors = [GREY] + ["#95D5B2", "#74C69D", "#40916C", GREEN]
    bars = axes[1].bar(metrics.index, metrics["доля, %"], color=colors, width=0.62)
    for b, v in zip(bars, metrics["доля, %"]):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%",
                     ha="center", fontsize=9, fontweight="bold")
    axes[1].set_ylim(0, max(metrics["доля, %"]) * 1.2)
    axes[1].set_title("Тарифы: сколько людей на каждом")
    axes[1].set_ylabel("% респондентов")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    _save(fig, "44_free_vs_paid")

    return {
        "share": share.round(2).to_dict(),
        "lift": lift.to_dict(),
        "profile": prof.reset_index().to_dict(orient="records"),
        "behavior": behavior,
        "insights": free_vs_paid_insights(users),
    }


# --------------------------------------------------------------------------
def years(tracks: pd.DataFrame) -> dict:
    yearly = timeline.yearly_stats(tracks)
    gshare = timeline.genre_year_share(tracks)
    decades = timeline.decade_table(tracks)

    yearly.to_csv(TABLES / "45_yearly_stats.csv", index=False, encoding="utf-8")
    decades.to_csv(TABLES / "45_decades.csv", encoding="utf-8")

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 10.5), sharex=True)
    axes[0].bar(yearly["release_year"], yearly["tracks"], color="#B7E4C7", width=0.9)
    axes[0].set_title("Сколько треков выходило каждый год (в каталоге)")
    axes[0].set_ylabel("Треков")

    axes[1].plot(yearly["release_year"], yearly["popularity"], color=GREEN, lw=2.4)
    axes[1].fill_between(yearly["release_year"], yearly["popularity"],
                         color=GREEN, alpha=0.15)
    axes[1].set_title("Средняя популярность треков по году релиза")
    axes[1].set_ylabel("Popularity (0–100)")

    for feat, color in [("energy", DARK), ("danceability", GREEN),
                        ("valence", "#7BD88F"), ("acousticness", GREY)]:
        axes[2].plot(yearly["release_year"], yearly[feat], lw=1.8, color=color,
                     label=feat)
    axes[2].set_title("Как менялось звучание: аудио-признаки по годам")
    axes[2].set_ylabel("Значение (0–1)")
    axes[2].set_xlabel("Год релиза")
    axes[2].legend(ncol=4, frameon=False, fontsize=9)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    _save(fig, "45_years")

    peak = yearly.loc[yearly["popularity"].idxmax()]
    loudest = yearly.loc[yearly["energy"].idxmax()]
    return {
        "min_year": int(yearly["release_year"].min()),
        "max_year": int(yearly["release_year"].max()),
        "best_year": {"year": int(peak["release_year"]),
                      "popularity": float(peak["popularity"])},
        "most_energetic_year": {"year": int(loudest["release_year"]),
                                "energy": float(loudest["energy"])},
        "decades": decades.reset_index().to_dict(orient="records"),
        "genre_share_latest": gshare.tail(5).round(1).to_dict(orient="index"),
    }


# --------------------------------------------------------------------------
def ads(users: pd.DataFrame) -> dict:
    summary = ad_summary(users)
    advice = ad_recommendations(summary)
    summary["advice"] = advice

    pd.DataFrame([
        {"channel": k, "reach_pct": v} for k, v in summary["channels"].items()
    ]).to_csv(TABLES / "46_ad_channels.csv", index=False, encoding="utf-8")

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

    # 1. genre mix of the ad tier
    genres = pd.DataFrame(summary["genres"]).sort_values("share_pct")
    axes[0, 0].barh(genres["genre"], genres["share_pct"], color=GREEN, height=0.62)
    for i, (g, v) in enumerate(zip(genres["genre"], genres["share_pct"])):
        axes[0, 0].text(v + 0.2, i, f"{v:.1f}%", va="center", fontsize=9)
    axes[0, 0].set_xlim(0, max(genres["share_pct"]) * 1.25)
    axes[0, 0].set_title("Кого достигает реклама: жанры Free-аудитории")
    axes[0, 0].set_xlabel("% бесплатных слушателей")

    # 2. channel reach
    ch = pd.Series(summary["channels"]).sort_values()
    axes[0, 1].barh([CHANNELS.get(c, c) for c in ch.index], ch.values,
                    color=[GREEN if c in ("Recommendations", "Playlists") else GREY
                           for c in ch.index], height=0.62)
    for i, v in enumerate(ch.values):
        axes[0, 1].text(v + 0.4, i, f"{v:.1f}%", va="center", fontsize=9)
    axes[0, 1].set_title("Как бесплатные находят музыку (охват канала)")
    axes[0, 1].set_xlabel("% Free-аудитории")

    # 3. device x time heatmap
    free = users[users["plan"] == "Free"]
    mat = pd.crosstab(free["device_primary"], free["time_slot"])
    mat = mat.reindex(index=[d for d in free["device_primary"].unique()],
                      columns=["Morning", "Afternoon", "Evening", "Night"]).fillna(0)
    mat = mat.div(mat.sum(axis=1), axis=0) * 100
    mat.index = [d.replace(" or laptop", "").replace("s or voice assistants", "")
                 .replace(" devices", "") for d in mat.index]
    im = axes[1, 0].imshow(mat.values, cmap="Greens", aspect="auto",
                           vmin=0, vmax=max(60, float(mat.values.max())))
    axes[1, 0].set_xticks(range(mat.shape[1]), mat.columns)
    axes[1, 0].set_yticks(range(mat.shape[0]), mat.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            axes[1, 0].text(j, i, f"{mat.values[i, j]:.0f}", ha="center", va="center",
                            fontsize=9, color=DARK if mat.values[i, j] > 32 else "white")
    axes[1, 0].set_title("Где и когда показывать: устройство × время, %")
    fig.colorbar(im, ax=axes[1, 0], shrink=0.8, label="% строки")

    # 4. funnel
    stages = [
        ("Все респонденты", len(users)),
        ("Free = реклама", summary["n_free"]),
        ("Готовы платить", summary["willing_users"]),
    ]
    vals = [s[1] for s in stages]
    bars = axes[1, 1].bar([s[0] for s in stages], vals, color=[DARK, GREY, GREEN],
                          width=0.6)
    for b, v, (_, total) in zip(bars, vals, stages):
        axes[1, 1].text(b.get_x() + b.get_width() / 2, v + 300,
                        f"{v:,}\n({v / len(users) * 100:.1f}%)".replace(",", " "),
                        ha="center", fontsize=9.5, fontweight="bold")
    axes[1, 1].set_ylim(0, max(vals) * 1.22)
    axes[1, 1].set_title("Воронка: инвентарь → конверсия")
    axes[1, 1].set_ylabel("Человек")
    axes[1, 1].tick_params(axis="x", labelsize=9)

    for ax in [axes[0, 0], axes[0, 1], axes[1, 1]]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x" if ax is axes[1, 1] else "y", alpha=0.2)

    fig.suptitle("Реклама в Spotify: инвентарь, каналы и плейсменты",
                 fontsize=15, fontweight="bold")
    fig.tight_layout()
    _save(fig, "46_ads")
    return summary


# --------------------------------------------------------------------------
def build_report(free_paid: dict, years_stats: dict, ad_stats: dict,
                 persona_payload: dict) -> None:
    L: list[str] = []
    add = L.append

    add("# Spotify: продуктовые инсайты\n")
    add("_Сгенерировано автоматически из очищенных данных._\n")

    add("## 1. Free vs Premium: кто что слушает\n")
    for line in free_paid["insights"]:
        add(f"- {line}")
    add("")
    add("| Жанр | Free, % | Paid, % | Lift Free | Lift Paid |")
    add("|---|---|---|---|---|")
    for g in free_paid["share"]["Free"]:
        add(f"| {g} | {free_paid['share']['Free'][g]:.1f} | "
            f"{free_paid['share']['Paid'][g]:.1f} | "
            f"{free_paid['lift']['Free lift'][g]:.2f} | "
            f"{free_paid['lift']['Paid lift'][g]:.2f} |")
    add("")

    add("## 2. Реклама: кому, где и когда показывать\n")
    add(f"- Рекламный инвентарь — **{ad_stats['n_free']:,}** человек "
        f"(**{ad_stats['free_share_pct']}%** выборки).".replace(",", " "))
    add(f"- Готовы перейти на Premium — **{ad_stats['willing_to_pay_pct']}%** "
        f"бесплатных ({ad_stats['willing_users']:,}).".replace(",", " "))
    add(f"- Оценка рекомендаций: Free — {ad_stats['free_rating']}, "
        f"Paid — {ad_stats['paid_rating']}.")
    add("- Охват каналов (доля Free-аудитории): " + ", ".join(
        f"{k} — {v}%" for k, v in ad_stats["channels"].items()) + ".")
    add("- Лучшие плейсменты: " + ", ".join(
        f"{p['device']} / {p['time_slot']} — {p['share_pct']}%"
        for p in ad_stats["top_placements"]) + ".")
    add("")
    for line in ad_stats["advice"]:
        add(f"- {line}")
    add("")
    add("> ⚠️ В опросе нет показов/кликов по рекламе. Все метрики — честные "
        "прокси: Free-тариф = рекламный инвентарь, каналы обнаружения = "
        "возможные плейсменты, `premium_willing` = риск ухода из инвентаря.\n")

    add("## 3. Годы: как менялась музыка\n")
    add(f"- Каталог покрывает **{years_stats['min_year']}–{years_stats['max_year']}** "
        "(годы, где в каталоге ≥ 20 треков).")
    add(f"- Самый популярный год — **{years_stats['best_year']['year']}** "
        f"(средняя популярность {years_stats['best_year']['popularity']:.1f}).")
    add(f"- Самый энергичный — **{years_stats['most_energetic_year']['year']}** "
        f"(energy {years_stats['most_energetic_year']['energy']:.2f}).")
    add("")
    add("| Десятилетие | Треков | Артистов | Popularity | Energy | Danceability |")
    add("|---|---|---|---|---|---|")
    for row in years_stats["decades"]:
        add(f"| {row['decade']} | {row['tracks']} | {row['artists']} | "
            f"{row['popularity']:.1f} | {row['energy']:.2f} | {row['danceability']:.2f} |")
    add("")

    add("## 4. Персоны аудитории\n")
    add(f"Метод: {persona_payload['method']}, silhouette = "
        f"{persona_payload['silhouette']}. Сегменты поведенческие: вкус внутри "
        "групп почти одинаковый, поэтому персоны различаются привычками, "
        "а не жанром.\n")
    add("| # | Персона | Размер | Доля | Топ-жанр | Триггер | Оценка |")
    add("|---|---|---|---|---|---|---|")
    for p in persona_payload["personas"]:
        mood = MOOD_RU.get(p["mood"][0][0], p["mood"][0][0]) if p["mood"] else "—"
        add(f"| {p['rank']} | {p['name']} | {p['size']:,} | {p['share_pct']}% | "
            f"{p['top_genre']} | {mood} | {p['avg_rating']} |".replace(",", " "))
    add("")

    add("## 5. Что это даёт продукту\n")
    add("1. **Таргетинг рекламы**: жанр × устройство × время суток — готовый "
        "медиаплан для Free-аудитории.")
    add("2. **Конверсия в подписку**: сегмент «готовы платить» и его жанры — "
        "база для кампаний апселла.")
    add("3. **A&R**: скоринг трека по звучанию и конкретные правки до профиля хитов.")
    add("4. **Контент**: динамика жанров по годам подсказывает, какие эпохи "
        "переупаковывать в плейлисты.")
    add("")

    (REPORTS / "product_insights.md").write_text("\n".join(L), encoding="utf-8")
    print(f"  report -> {REPORTS / 'product_insights.md'}")


def main() -> None:
    ensure_dirs()
    users = pd.read_csv(CLEAN_USERS, low_memory=False)
    tracks = pd.read_csv(CLEAN_TRACKS, low_memory=False)

    print("[product] free vs paid")
    free_paid = free_vs_paid(users)
    print("[product] years")
    years_stats = years(tracks)
    print("[product] ads")
    ad_stats = ads(users)
    print("[product] personas")
    persona_payload = personas_mod.build()

    timeline.build(tracks)
    build_report(free_paid, years_stats, ad_stats, persona_payload)

    summary = {
        "free_vs_paid": free_paid,
        "years": years_stats,
        "ads": ad_stats,
        "personas": persona_payload,
    }
    (REPORTS / "product_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main()
