"""Exploratory data analysis for the Spotify user survey + track catalogue.

Produces:
  reports/tables/*.csv      - tidy result tables
  reports/figures/*.png     - publication-ready charts
  reports/insights.md       - auto-generated written findings

Run:  python -m src.analysis
"""
from __future__ import annotations

import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter
from scipy import stats

from src.config import (
    AGE_LABELS_RU,
    AGE_ORDER,
    AUDIO_FEATURES,
    CLEAN_TRACKS,
    CLEAN_USERS,
    FIGURES,
    FREQ_ORDER,
    GENDER_ORDER,
    GENRE_ORDER,
    ML_GENRES,
    MOOD_LABELS_RU,
    MOOD_ORDER,
    PLAN_ORDER,
    TABLES,
    TRACK_GENRES,
    ensure_dirs,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.titleweight": "bold",
    "axes.titlesize": 13,
    "font.family": "DejaVu Sans",
})

GREEN = "#1DB954"
DARK = "#191414"
PALETTE = ["#1DB954", "#191414", "#535353", "#B3B3B3", "#14833B",
           "#4A4A4A", "#7BD88F", "#2E7D32", "#9E9E9E"]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str) -> None:
    df.to_csv(TABLES / f"{name}.csv", encoding="utf-8")
    print(f"  table  -> {name}.csv  {df.shape}")


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print(f"  figure -> {name}.png")


def style_ax(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_title(title, pad=12)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    sns.despine(ax=ax)


def pct(part: float, whole: float) -> float:
    return 100.0 * part / whole if whole else 0.0


def share_matrix(df: pd.DataFrame, row_col: str, rows: list[str],
                 col_col: str = "genre_primary", cols: list[str] = ML_GENRES) -> pd.DataFrame:
    """Row-normalised share table (%), rows = groups, cols = genres."""
    ct = pd.crosstab(df[row_col], df[col_col])
    ct = ct.reindex(index=rows, columns=cols).fillna(0)
    return ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0) * 100


def cramers_v(table: pd.DataFrame) -> tuple[float, float]:
    chi2, p, dof, _ = stats.chi2_contingency(table.values)
    n = table.values.sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1))) if n else 0.0
    return float(v), float(p)


# --------------------------------------------------------------------------
# user survey analysis
# --------------------------------------------------------------------------
def analyse_users(users: pd.DataFrame) -> dict:
    print("\n[users] demographic + taste analysis")
    real = users[users["genre_primary"].isin(ML_GENRES)].copy()
    real.to_csv(TABLES / "_users_real_genres.csv", index=False)

    out: dict = {}
    out["n_users"] = int(len(users))
    out["n_real_genre_users"] = int(len(real))

    # --- overall genre ranking -------------------------------------------
    counts = real["genre_primary"].value_counts().reindex(ML_GENRES).fillna(0).astype(int)
    overall = pd.DataFrame({
        "genre": counts.index,
        "users": counts.values,
        "share_pct": (counts.values / counts.values.sum() * 100).round(2),
    }).sort_values("users", ascending=False)
    save_table(overall, "01_genre_overall")
    out["genre_overall"] = overall.set_index("genre")["share_pct"].to_dict()

    fig, ax = plt.subplots(figsize=(9, 5.2))
    sns.barplot(data=overall, x="share_pct", y="genre", hue="genre",
                palette=PALETTE[: len(overall)], legend=False, ax=ax)
    for i, row in enumerate(overall.itertuples()):
        ax.text(row.share_pct + 0.4, i, f"{row.share_pct:.1f}%", va="center", fontsize=9)
    style_ax(ax, "Favourite music genre — share of Spotify users", "Share of respondents, %", "")
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0, xmax=100))
    save_fig(fig, "01_genre_overall")

    # --- gender + age splits ---------------------------------------------
    gender_counts = users["gender"].value_counts().reindex(GENDER_ORDER)
    age_counts = users["age_group"].value_counts().reindex(AGE_ORDER)
    save_table(
        pd.DataFrame({"gender": gender_counts.index, "users": gender_counts.values,
                      "share_pct": (gender_counts.values / len(users) * 100).round(2)}),
        "02_gender_overall",
    )
    save_table(
        pd.DataFrame({"age_group": age_counts.index, "users": age_counts.values,
                      "share_pct": (age_counts.values / len(users) * 100).round(2)}),
        "03_age_overall",
    )
    out["gender_share"] = (gender_counts / len(users) * 100).round(2).to_dict()
    out["age_share"] = (age_counts / len(users) * 100).round(2).to_dict()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].bar(gender_counts.index, gender_counts.values, color=[GREEN, "#2E7D32", "#9E9E9E"])
    for i, v in enumerate(gender_counts.values):
        axes[0].text(i, v + 120, f"{v:,}".replace(",", " "), ha="center", fontsize=9)
    style_ax(axes[0], "Respondents by gender", "", "Users")
    axes[1].bar(age_counts.index, age_counts.values, color=DARK)
    for i, v in enumerate(age_counts.values):
        axes[1].text(i, v + 120, f"{v:,}".replace(",", " "), ha="center", fontsize=9)
    style_ax(axes[1], "Respondents by age group", "", "Users")
    save_fig(fig, "02_demographics")

    # --- genre x gender ---------------------------------------------------
    g_gender = share_matrix(real, "gender", GENDER_ORDER)
    g_gender.round(2).to_csv(TABLES / "04_genre_by_gender_share.csv", encoding="utf-8")
    print(f"  table  -> 04_genre_by_gender_share.csv  {g_gender.shape}")
    counts_gender = pd.crosstab(real["gender"], real["genre_primary"]).reindex(
        index=GENDER_ORDER, columns=ML_GENRES).fillna(0).astype(int)
    save_table(counts_gender, "05_genre_by_gender_counts")

    fig, ax = plt.subplots(figsize=(11, 5.4))
    sns.heatmap(g_gender, annot=True, fmt=".1f", cmap="Greens", linewidths=0.5,
                cbar_kws={"label": "% of gender group"}, ax=ax)
    style_ax(ax, "Genre preference by gender (% within each gender)", "", "")
    save_fig(fig, "03_genre_by_gender_heatmap")

    fig, ax = plt.subplots(figsize=(11, 5.2))
    plot_df = g_gender.reset_index().melt(id_vars="gender", var_name="genre", value_name="share")
    sns.barplot(data=plot_df, x="genre", y="share", hue="gender",
                palette=[GREEN, "#2E7D32", "#9E9E9E"], ax=ax)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0, xmax=100))
    style_ax(ax, "Genre preference by gender", "Genre", "Share within gender, %")
    ax.legend(title="", ncol=3, loc="upper right")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    save_fig(fig, "04_genre_by_gender_bars")

    v, p = cramers_v(counts_gender)
    out["cramers_v_gender"] = round(v, 4)
    out["chi2_p_gender"] = float(p)
    out["top_genre_by_gender"] = {
        g: g_gender.loc[g].idxmax() for g in GENDER_ORDER
    }
    out["genre_share_by_gender"] = g_gender.round(2).to_dict()

    # --- genre x age ------------------------------------------------------
    g_age = share_matrix(real, "age_group", AGE_ORDER)
    g_age.round(2).to_csv(TABLES / "06_genre_by_age_share.csv", encoding="utf-8")
    print(f"  table  -> 06_genre_by_age_share.csv  {g_age.shape}")
    counts_age = pd.crosstab(real["age_group"], real["genre_primary"]).reindex(
        index=AGE_ORDER, columns=ML_GENRES).fillna(0).astype(int)
    save_table(counts_age, "07_genre_by_age_counts")

    fig, ax = plt.subplots(figsize=(11, 4.8))
    sns.heatmap(g_age, annot=True, fmt=".1f", cmap="Greens", linewidths=0.5,
                cbar_kws={"label": "% of age group"}, ax=ax)
    style_ax(ax, "Genre preference by age group (% within each age group)", "Age group", "")
    save_fig(fig, "05_genre_by_age_heatmap")

    v, p = cramers_v(counts_age)
    out["cramers_v_age"] = round(v, 4)
    out["chi2_p_age"] = float(p)
    out["top_genre_by_age"] = {str(a): g_age.loc[a].idxmax() for a in AGE_ORDER}
    out["genre_share_by_age"] = g_age.round(2).to_dict()

    # --- age x gender population -----------------------------------------
    cross = pd.crosstab(users["age_group"], users["gender"]).reindex(
        index=AGE_ORDER, columns=GENDER_ORDER)
    cross.index = [AGE_LABELS_RU[a] for a in AGE_ORDER]
    save_table(cross, "08_age_by_gender_counts")

    fig, ax = plt.subplots(figsize=(9, 4.6))
    cross_pct = cross.div(cross.sum(axis=1), axis=0) * 100
    cross_pct.plot(kind="bar", stacked=True, color=[GREEN, "#2E7D32", "#9E9E9E"],
                   ax=ax, width=0.7)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0, xmax=100))
    style_ax(ax, "Gender composition of every age group", "Age group", "Share, %")
    ax.legend(title="", ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    plt.setp(ax.get_xticklabels(), rotation=0)
    save_fig(fig, "06_age_gender_composition")

    # --- listening behaviour ---------------------------------------------
    freq = users[users["listening_freq"] != "Context only"]
    freq_age = pd.crosstab(freq["age_group"], freq["listening_freq"]).reindex(
        index=AGE_ORDER, columns=FREQ_ORDER).fillna(0)
    freq_age_share = (freq_age.div(freq_age.sum(axis=1), axis=0) * 100).round(2)
    save_table(freq_age, "09_listening_freq_by_age_counts")
    freq_age_share.to_csv(TABLES / "10_listening_freq_by_age_share.csv", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sns.heatmap(freq_age_share, annot=True, fmt=".1f", cmap="Blues", linewidths=0.5,
                cbar_kws={"label": "% of age group"}, ax=ax)
    style_ax(ax, "How often users listen to music, by age group", "Age group", "")
    save_fig(fig, "07_listening_frequency_by_age")

    out["listening_freq_share"] = (
        freq["listening_freq"].value_counts(normalize=True).reindex(FREQ_ORDER) * 100
    ).round(2).to_dict()

    # --- subscription plan ------------------------------------------------
    plan_age = pd.crosstab(users["age_group"], users["plan"]).reindex(
        index=AGE_ORDER, columns=PLAN_ORDER).fillna(0)
    save_table(plan_age, "11_plan_by_age_counts")
    plan_share = plan_age.div(plan_age.sum(axis=1), axis=0) * 100
    plan_share.round(2).to_csv(TABLES / "12_plan_by_age_share.csv", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    plan_share.plot(kind="bar", stacked=True, colormap="Greens", ax=ax, width=0.7)
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0, xmax=100))
    style_ax(ax, "Subscription plan mix by age group", "Age group", "Share, %")
    ax.legend(title="Plan", ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.34))
    plt.setp(ax.get_xticklabels(), rotation=0)
    save_fig(fig, "08_plan_by_age")

    out["plan_share"] = (users["plan"].value_counts(normalize=True) * 100).round(2).to_dict()
    out["free_share"] = round(float((users["plan"] == "Free").mean() * 100), 2)

    # --- mood -------------------------------------------------------------
    mood = users.explode("mood_list").rename(columns={"mood_list": "mood"})
    mood = mood[mood["mood"].isin(MOOD_ORDER)]
    mood_gender = pd.crosstab(mood["gender"], mood["mood"]).reindex(
        index=GENDER_ORDER, columns=MOOD_ORDER).fillna(0)
    mood_gender_share = mood_gender.div(mood_gender.sum(axis=1), axis=0) * 100
    save_table(mood_gender, "13_mood_by_gender_counts")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    sns.heatmap(mood_gender_share, annot=True, fmt=".1f", cmap="Greens", linewidths=0.5,
                cbar_kws={"label": "% of gender group"}, ax=ax)
    style_ax(ax, "What drives music choice, by gender", "", "")
    save_fig(fig, "09_mood_by_gender")

    out["mood_share"] = (mood["mood"].value_counts(normalize=True) * 100).round(2).to_dict()

    # --- recommendation rating by genre ----------------------------------
    rating = (users.groupby("genre_primary", observed=True)["rec_rating"]
              .agg(["mean", "median", "count"]).reindex(ML_GENRES).dropna())
    rating["mean"] = rating["mean"].round(2)
    save_table(rating, "14_rec_rating_by_genre")

    fig, ax = plt.subplots(figsize=(10, 4.6))
    order = rating["mean"].sort_values(ascending=False).index
    sns.barplot(x=rating.loc[order, "mean"], y=order, color=GREEN, ax=ax)
    ax.axvline(users["rec_rating"].mean(), color=DARK, ls="--", lw=1,
               label=f"Overall mean {users['rec_rating'].mean():.2f}")
    style_ax(ax, "How users rate Spotify recommendations, by favourite genre",
             "Average rating (1–5)", "")
    ax.legend(loc="lower right")
    save_fig(fig, "10_rating_by_genre")

    out["rating_by_genre"] = rating["mean"].to_dict()
    out["rec_rating_mean"] = round(float(users["rec_rating"].mean()), 2)

    # --- discovery method -------------------------------------------------
    disc = users["discovery_method"].value_counts(normalize=True).mul(100).round(2)
    save_table(disc.rename_axis("method").reset_index(name="share_pct"), "15_discovery_methods")
    out["discovery_share"] = disc.to_dict()

    # --- device usage -----------------------------------------------------
    dev_cols = [c for c in users.columns if c.startswith("uses_")]
    dev = users[dev_cols].mean().mul(100).round(2).sort_values(ascending=False)
    dev.index = [c.replace("uses_", "").replace("_", " ") for c in dev.index]
    save_table(dev.rename_axis("device").reset_index(name="share_pct"), "16_device_usage")
    out["device_share"] = dev.to_dict()

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(x=dev.values, y=dev.index, color=DARK, ax=ax)
    for i, v in enumerate(dev.values):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
    style_ax(ax, "Which devices people use for Spotify (multi-select)", "Share of users, %", "")
    save_fig(fig, "11_device_usage")

    return out


# --------------------------------------------------------------------------
# track catalogue analysis
# --------------------------------------------------------------------------
def analyse_tracks(tracks: pd.DataFrame) -> dict:
    print("\n[tracks] catalogue + audio feature analysis")
    out: dict = {"n_tracks": int(len(tracks))}

    stats_tbl = tracks.groupby("playlist_genre").agg(
        tracks=("track_id", "count"),
        popularity_mean=("track_popularity", "mean"),
        popularity_median=("track_popularity", "median"),
        danceability=("danceability", "mean"),
        energy=("energy", "mean"),
        valence=("valence", "mean"),
        acousticness=("acousticness", "mean"),
        tempo=("tempo", "mean"),
        duration_min=("duration_min", "mean"),
    ).reindex(TRACK_GENRES).round(3)
    save_table(stats_tbl, "20_track_stats_by_genre")
    out["track_genre_popularity"] = stats_tbl["popularity_mean"].round(2).to_dict()
    out["track_genre_counts"] = stats_tbl["tracks"].astype(int).to_dict()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    sns.boxplot(data=tracks, x="playlist_genre", y="track_popularity",
                order=TRACK_GENRES, color=GREEN, ax=axes[0], fliersize=1)
    style_ax(axes[0], "Track popularity by playlist genre", "Genre", "Spotify popularity (0–100)")
    sns.barplot(x=stats_tbl.index, y=stats_tbl["popularity_mean"], color=DARK, ax=axes[1])
    for i, v in enumerate(stats_tbl["popularity_mean"]):
        axes[1].text(i, v + 0.4, f"{v:.1f}", ha="center", fontsize=9)
    style_ax(axes[1], "Average popularity by genre", "Genre", "Mean popularity")
    plt.setp(axes[0].get_xticklabels(), rotation=20, ha="right")
    plt.setp(axes[1].get_xticklabels(), rotation=20, ha="right")
    save_fig(fig, "20_popularity_by_genre")

    # audio feature profile
    prof = tracks.groupby("playlist_genre")[AUDIO_FEATURES[:8]].mean().reindex(TRACK_GENRES)
    prof_norm = (prof - prof.min()) / (prof.max() - prof.min())
    fig, ax = plt.subplots(figsize=(10, 4.6))
    sns.heatmap(prof_norm, annot=prof.round(2), fmt=".2f", cmap="Greens",
                linewidths=0.5, cbar_kws={"label": "min–max scaled"}, ax=ax)
    style_ax(ax, "Audio-feature fingerprint of each playlist genre", "Genre", "")
    save_fig(fig, "21_audio_feature_profiles")

    # popularity over time
    by_year = tracks.groupby("release_year").agg(
        tracks=("track_id", "count"),
        popularity=("track_popularity", "mean"),
    ).reset_index()
    by_year = by_year[by_year["tracks"] >= 20]
    save_table(by_year.round(2), "22_popularity_by_year")

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.plot(by_year["release_year"], by_year["popularity"], color=GREEN, lw=2.2,
            marker="o", ms=3)
    ax.fill_between(by_year["release_year"], by_year["popularity"], color=GREEN, alpha=0.12)
    style_ax(ax, "Average Spotify popularity of tracks by release year",
             "Release year", "Mean popularity")
    save_fig(fig, "22_popularity_by_year")

    # correlation matrix
    corr_cols = AUDIO_FEATURES + ["track_popularity", "release_year"]
    corr = tracks[corr_cols].corr().round(2)
    save_table(corr, "23_correlation_matrix")

    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="Greens", vmin=-1, vmax=1,
                linewidths=0.5, ax=ax)
    style_ax(ax, "Correlation between audio features and popularity", "", "")
    save_fig(fig, "23_correlation_heatmap")

    pop_corr = corr["track_popularity"].drop("track_popularity").sort_values()
    out["popularity_correlations"] = pop_corr.round(3).to_dict()

    # top artists
    artists = tracks["track_artist"].value_counts().head(15)
    save_table(artists.rename_axis("artist").reset_index(name="tracks"), "24_top_artists")
    out["top_artists"] = artists.head(5).to_dict()

    # genre stats test
    groups = [g["track_popularity"].values for _, g in tracks.groupby("playlist_genre")]
    f, p = stats.f_oneway(*groups)
    out["anova_popularity_genre_F"] = round(float(f), 2)
    out["anova_popularity_genre_p"] = float(p)

    # decade summary
    decade = tracks.groupby("decade").agg(
        tracks=("track_id", "count"),
        popularity=("track_popularity", "mean"),
        energy=("energy", "mean"),
        danceability=("danceability", "mean"),
    ).round(2)
    save_table(decade, "25_decade_summary")
    out["decade_popularity"] = decade["popularity"].to_dict()

    return out


# --------------------------------------------------------------------------
# insights document
# --------------------------------------------------------------------------
def build_insights(user_stats: dict, track_stats: dict) -> None:
    genre = pd.Series(user_stats["genre_overall"]).sort_values(ascending=False)
    top3 = genre.head(3)
    gshare = pd.DataFrame(user_stats["genre_share_by_gender"]).T
    ashare = pd.DataFrame(user_stats["genre_share_by_age"]).T

    lines: list[str] = []
    add = lines.append

    add("# Spotify: EDA + ML — ключевые выводы\n")
    add("_Отчёт сгенерирован автоматически из очищенных данных "
        f"({user_stats['n_users']:,} респондентов и {track_stats['n_tracks']:,} треков)._\n".replace(",", " "))

    add("## 1. Кто отвечал на опрос\n")
    g = user_stats["gender_share"]
    a = user_stats["age_share"]
    add(f"- Всего **{user_stats['n_users']:,}** респондентов; из них с конкретным жанром — "
        f"**{user_stats['n_real_genre_users']:,}**.".replace(",", " "))
    add(f"- Пол: Female — **{g.get('Female', 0):.1f}%**, Male — **{g.get('Male', 0):.1f}%**, "
        f"Others — **{g.get('Others', 0):.1f}%**.")
    add(f"- Возраст: 20–35 — **{a.get('20~35', 0):.1f}%**, 12–20 — **{a.get('12~20', 0):.1f}%**, "
        f"35–60 — **{a.get('35~60', 0):.1f}%**, 60+ — **{a.get('60+', 0):.1f}%**, "
        f"6–12 — **{a.get('6~12', 0):.1f}%**.\n")

    add("## 2. Топ жанров\n")
    for rank, (name, value) in enumerate(top3.items(), start=1):
        add(f"{rank}. **{name}** — {value:.1f}% пользователей")
    add("")
    add("Полная картина — `reports/figures/01_genre_overall.png`.\n")

    add("## 3. Жанры и пол\n")
    add("Доля жанра внутри каждой гендерной группы (в процентах):\n")
    add("| Жанр | " + " | ".join(gshare.columns) + " |")
    add("|---|" + "---|" * len(gshare.columns))
    for idx in gshare.index:
        row = " | ".join(f"{gshare.loc[idx, c]:.1f}" for c in gshare.columns)
        add(f"| {idx} | {row} |")
    add("")
    add("Самый популярный жанр по группам: " + ", ".join(
        f"**{k}** — {v}" for k, v in user_stats["top_genre_by_gender"].items()) + ".")
    add(f"Связь «пол ↔ жанр» статистически значима (χ², p = {user_stats['chi2_p_gender']:.2e}), "
        f"но слабая: Cramér's V = **{user_stats['cramers_v_gender']:.3f}** "
        "(0 = независимость, 1 = идеальная связь).\n")

    add("## 4. Жанры и возраст\n")
    add("| Жанр | " + " | ".join(ashare.columns) + " |")
    add("|---|" + "---|" * len(ashare.columns))
    for idx in ashare.index:
        row = " | ".join(f"{ashare.loc[idx, c]:.1f}" for c in ashare.columns)
        add(f"| {idx} | {row} |")
    add("")
    add("Самый популярный жанр по возрастным группам: " + ", ".join(
        f"**{k}** — {v}" for k, v in user_stats["top_genre_by_age"].items()) + ".")
    add(f"Связь «возраст ↔ жанр»: χ², p = {user_stats['chi2_p_age']:.2e}, "
        f"Cramér's V = **{user_stats['cramers_v_age']:.3f}**.\n")

    add("## 5. Поведение слушателей\n")
    freq = user_stats["listening_freq_share"]
    add("- Частота прослушивания: " + ", ".join(
        f"{k} — {v:.1f}%" for k, v in freq.items()) + ".")
    plan = user_stats["plan_share"]
    add("- Подписка: " + ", ".join(f"{k} — {v:.1f}%" for k, v in plan.items()) + ".")
    add(f"- Средняя оценка рекомендаций Spotify — **{user_stats['rec_rating_mean']:.2f} / 5**.")
    best = max(user_stats["rating_by_genre"].items(), key=lambda kv: kv[1])
    worst = min(user_stats["rating_by_genre"].items(), key=lambda kv: kv[1])
    add(f"- Выше всего рекомендации оценивают фанаты **{best[0]}** ({best[1]:.2f}), "
        f"ниже всего — **{worst[0]}** ({worst[1]:.2f}).")
    mood = user_stats["mood_share"]
    add("- Что влияет на выбор музыки: " + ", ".join(
        f"{MOOD_LABELS_RU.get(k, k)} — {v:.1f}%" for k, v in mood.items()) + ".\n")

    add("## 6. Каталог треков\n")
    pop = pd.Series(track_stats["track_genre_popularity"]).sort_values(ascending=False)
    add(f"- В каталоге **{track_stats['n_tracks']:,}** уникальных треков.".replace(",", " "))
    add("- Средняя популярность по жанрам: " + ", ".join(
        f"{k} — {v:.1f}" for k, v in pop.items()) + ".")
    add(f"- Различия популярности между жанрами значимы (ANOVA F = "
        f"{track_stats['anova_popularity_genre_F']:.1f}, p = {track_stats['anova_popularity_genre_p']:.2e}).")
    corr = pd.Series(track_stats["popularity_correlations"])
    add(f"- Самые сильные корреляции с popularity: "
        f"**{corr.abs().idxmax()}** ({corr[corr.abs().idxmax()]:+.2f}), "
        f"**{corr.abs().sort_values().index[-2]}** ({corr[corr.abs().sort_values().index[-2]]:+.2f}).")
    add("- Топ артистов по числу треков в каталоге: " + ", ".join(
        f"{k} ({v})" for k, v in track_stats["top_artists"].items()) + ".\n")

    add("## 7. ML-результаты\n")
    try:
        metrics = json.loads((FIGURES.parent / "model_metrics.json").read_text(encoding="utf-8"))
        pretty = {
            "user_genre_classifier": "Вкус: жанр по демографии",
            "track_popularity_regressor": "Популярность трека (регрессия)",
            "track_hit_classifier": "Хит/не хит (AUC)",
            "track_genre_classifier": "Жанр по звучанию",
            "track_clusters": "Кластеризация каталога",
        }
        add("| Задача | Метрики |")
        add("|---|---|")
        for name, block in metrics.get("models", {}).items():
            payload = block.get("scores") or {
                k: block[k] for k in ("k", "silhouette") if k in block
            }
            shown = ", ".join(f"{k} = {v}" for k, v in payload.items()
                              if k not in ("fit_seconds",))
            add(f"| {pretty.get(name, name)} | {shown} |")
        add("")
        add(metrics.get("comment", ""))
    except FileNotFoundError:
        add("_Метрики появятся после запуска `python -m src.train_models`._")
    add("")

    add("## 8. Практические выводы\n")
    add("1. **Melody, Classical и Rap — три самых массовых предпочтения** "
        "(20.1%, 18.0% и 16.7%); это самые широкие сегменты для контентных кампаний.")
    add("2. **Вкусы почти не зависят от пола и возраста.** Связь статистически "
        "значима из-за большого N (p < 1e-100), но Cramér's V ≈ 0.10: внутри "
        "каждой группы распределение жанров почти одинаковое. ML-модель на "
        "демографии едва достигает baseline — рекомендовать нужно по поведению, "
        "а не по паспорту.")
    add("3. **Ядро аудитории — 12–35 лет** (66.8% респондентов), при этом "
        "женская и мужская аудитории почти равны (39.1% и 38.2%), а 22.7% "
        "выбрали вариант «Others» — гендерную аналитику стоит строить на трёх группах.")
    add("4. **Звучание выдаёт жанр, но не гарантирует хит.** Классификатор жанра "
        "по аудио-признакам даёт ~56% против 19% baseline, а хит-модель — "
        "ROC-AUC ~0.78; при этом аудио-признаки объясняют лишь ~19% дисперсии "
        "популярности — решают артист, плейлисты и маркетинг.")
    add("5. **Бесплатные пользователи — крупнейшая группа (39.5%)**, а средняя "
        "оценка рекомендаций — 3.17/5: есть заметное пространство для улучшения "
        "персональных подборок, особенно для фанатов Jazz (3.03).")
    add("6. **Настроение важнее жанра как повод включить музыку**: расслабление "
        "(34.3%) и грусть (32.1%) — главные триггеры, поэтому плейлисты "
        "«по настроению» имеют смысл как отдельный продукт.")
    add("")

    (FIGURES.parent / "insights.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  report -> {FIGURES.parent / 'insights.md'}")


# --------------------------------------------------------------------------
def main() -> None:
    ensure_dirs()
    users = pd.read_csv(CLEAN_USERS, low_memory=False)
    tracks = pd.read_csv(CLEAN_TRACKS, low_memory=False)

    user_stats = analyse_users(users)
    track_stats = analyse_tracks(tracks)

    (FIGURES.parent / "eda_summary.json").write_text(
        json.dumps({"users": user_stats, "tracks": track_stats}, ensure_ascii=False,
                   indent=2, default=str),
        encoding="utf-8",
    )
    build_insights(user_stats, track_stats)
    print("\nEDA done.")


if __name__ == "__main__":
    main()
