"""Spotify EDA + ML — интерактивный дашборд (Streamlit).

Запуск:  streamlit run app.py
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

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
    METRICS_FILE,
    ML_GENRES,
    MOOD_LABELS_RU,
    MOOD_ORDER,
    MODELS,
    PLAN_ORDER,
    REPORTS,
    TRACK_GENRES,
)
from src.features import (
    AUDIO_ONLY,
    TRACK_CATEGORICAL,
    TRACK_NUMERIC,
    USER_CATEGORICAL,
    USER_NUMERIC,
    user_feature_frame,
)
from src.recommend import ContentRecommender, profile_from_energy_valence
from src.ui_sections import (
    render_ads,
    render_ar,
    render_free_paid,
    render_hypotheses,
    render_personas,
    render_years,
)
from src.ar_score import ARScorer

st.set_page_config(page_title="SoundScout — Spotify intelligence",
                   page_icon="🎧", layout="wide")

GREEN = "#1DB954"
DARK = "#191414"
GREY = "#9E9E9E"
GENDER_COLORS = {"Female": GREEN, "Male": DARK, "Others": GREY}
PLOT_LAYOUT = dict(template="plotly_white", margin=dict(l=10, r=10, t=50, b=10))

st.markdown(
    """
    <style>
      :root {
        --green:#1DB954; --green-dark:#0d7a3a;
        --ink:#1d1d1f; --muted:#6e6e73;
        --line:rgba(0,0,0,.09); --surface:#f5f5f7; --radius:18px;
        --ease:cubic-bezier(.22,.61,.36,1);
      }
      html, body, [class*="css"] {
        font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display",
          "SF Pro Text","Helvetica Neue","Segoe UI",Arial,sans-serif;
        -webkit-font-smoothing:antialiased;
      }
      .stApp { background:#fff; }
      .block-container {
        max-width:1240px; padding-top:2.2rem; padding-bottom:4rem;
      }
      h1 {
        font-weight:700 !important; letter-spacing:-.035em !important;
        font-size:clamp(30px,3.4vw,44px) !important; line-height:1.05;
      }
      h2 { font-weight:700 !important; letter-spacing:-.03em !important; }
      h3 { font-weight:650 !important; letter-spacing:-.02em !important; }
      a { color:var(--green-dark); }

      /* metric cards */
      div[data-testid="stMetric"] {
        background:#fff; border:1px solid var(--line);
        border-radius:var(--radius); padding:16px 18px;
        box-shadow:0 1px 2px rgba(0,0,0,.04);
        transition:transform .25s var(--ease), box-shadow .25s var(--ease);
      }
      div[data-testid="stMetric"]:hover {
        transform:translateY(-2px); box-shadow:0 12px 30px rgba(0,0,0,.07);
      }
      div[data-testid="stMetricLabel"] p {
        color:var(--muted); font-size:13px;
      }
      div[data-testid="stMetricValue"] { letter-spacing:-.03em; }

      /* tabs as a segmented control */
      div[data-baseweb="tab-list"] {
        gap:4px; border-bottom:1px solid var(--line); background:transparent;
      }
      button[data-baseweb="tab"] {
        border-radius:12px 12px 0 0; padding:9px 13px;
        font-weight:600; font-size:13.5px; transition:color .2s var(--ease);
      }
      button[data-baseweb="tab"]:hover { color:var(--green-dark); }
      button[data-baseweb="tab"][aria-selected="true"] { color:var(--green-dark); }
      div[data-baseweb="tab-highlight"] {
        background:var(--green) !important; height:2px;
      }

      /* buttons */
      .stButton > button, .stDownloadButton > button {
        border-radius:999px; font-weight:650; border:1px solid var(--line);
        padding:.5rem 1.1rem; transition:all .2s var(--ease);
      }
      .stButton > button:hover, .stDownloadButton > button:hover {
        border-color:var(--green); color:var(--green-dark);
        box-shadow:0 8px 22px rgba(29,185,84,.16);
      }

      /* sidebar */
      section[data-testid="stSidebar"] {
        background:var(--surface); border-right:1px solid var(--line);
      }

      /* surfaces */
      div[data-testid="stDataFrame"] {
        border:1px solid var(--line); border-radius:14px; overflow:hidden;
      }
      div[data-testid="stExpander"] {
        border:1px solid var(--line); border-radius:14px;
      }
      div[data-testid="stImage"] img { border-radius:14px; }
      div[data-testid="stAlert"] { border-radius:14px; }
      hr { border-color:var(--line); }
      footer { visibility:hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# data / models
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    users = pd.read_csv(CLEAN_USERS, low_memory=False)
    tracks = pd.read_csv(CLEAN_TRACKS, low_memory=False)
    return users, tracks


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return json.loads(METRICS_FILE.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Загружаю модели…")
def load_models() -> dict:
    return {
        "user_genre": joblib.load(MODELS / "user_genre_model.joblib"),
        "popularity": joblib.load(MODELS / "track_popularity_model.joblib"),
        "hit": joblib.load(MODELS / "track_hit_model.joblib"),
        "genre": joblib.load(MODELS / "track_genre_model.joblib"),
        "clusters": joblib.load(MODELS / "track_clusters.joblib"),
    }


@st.cache_resource(show_spinner=False)
def get_recommender(tracks: pd.DataFrame) -> ContentRecommender:
    return ContentRecommender(tracks)


users, tracks = load_data()
metrics = load_metrics()
models = load_models()
recommender = get_recommender(tracks)


@st.cache_resource(show_spinner="Собираю A&R-скоринг…")
def get_ar_scorer() -> ARScorer:
    return ARScorer(tracks, models["popularity"], models["hit"], models["genre"])


ar_scorer = get_ar_scorer()

REAL = users[users["genre_primary"].isin(ML_GENRES)].copy()

# --------------------------------------------------------------------------
# sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎛 Фильтры аудитории")
    genders = st.multiselect("Пол", GENDER_ORDER, default=GENDER_ORDER,
                             format_func=lambda g: {"Female": "Female",
                                                    "Male": "Male",
                                                    "Others": "Others"}[g])
    ages = st.multiselect("Возрастная группа", AGE_ORDER, default=AGE_ORDER,
                          format_func=lambda a: AGE_LABELS_RU[a])

    st.divider()
    st.markdown("### О данных")
    st.markdown(
        f"""
        - **{len(users):,}** респондентов Spotify-опроса
        - **{len(tracks):,}** уникальных треков
        - 9 музыкальных жанров в опросе
        - 6 плейлист-жанров в каталоге

        Источники:
        - Kaggle · *Spotify User Behavior Survey*
        - TidyTuesday · *Spotify Songs* (CC0)
        """.replace(",", " ")
    )
    st.caption(
        "Опрос — добровольная выборка (цены в рупиях → рынок Индии). "
        "Выводы описывают респондентов, а не всех пользователей Spotify."
    )

    with st.expander("Методика"):
        st.markdown(
            """
            1. Очистка: нормализация жанров, разбор multi-select
               (жанры, настроения, устройства), частот прослушивания.
            2. EDA: доли внутри групп, χ² + Cramér's V, ANOVA.
            3. ML: Random Forest / Gradient Boosting, hold-out 20%,
               сравнение с baseline.
            4. Проверка: `pytest` (тесты пайплайна и моделей).
            """
        )

if not genders or not ages:
    st.warning("Выберите хотя бы одну гендерную и одну возрастную группу в сайдбаре.")
    st.stop()

uf = REAL[REAL["gender"].isin(genders) & REAL["age_group"].isin(ages)].copy()
if len(uf) < 50:
    st.warning("Слишком мало респондентов в выбранном срезе — расширьте фильтры.")
    st.stop()

# --------------------------------------------------------------------------
# header + KPI
# --------------------------------------------------------------------------
st.title("🎧 SoundScout: кто слушает и кому продавать")
st.markdown(
    "Аудиторная аналитика на данных Spotify-типа: топ-жанры и демография, "
    "Free vs Premium, реклама, персоны, динамика по годам и A&R-скоринг. "
    "Каждый экран заканчивается решением, а не просто графиком."
)

top_genre = (
    uf["genre_primary"].value_counts(normalize=True).mul(100).round(1)
)
best_g = top_genre.index[0]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Респондентов в срезе", f"{len(uf):,}".replace(",", " "))
k2.metric("Треков в каталоге", f"{len(tracks):,}".replace(",", " "))
k3.metric("Топ-жанр", best_g, f"{top_genre.iloc[0]:.1f}% среза")
k4.metric("Средняя оценка рекомендаций",
          f"{uf['rec_rating'].mean():.2f} / 5")
k5.metric("Бесплатный тариф", f"{(uf['plan'] == 'Free').mean() * 100:.1f}%")

tabs = st.tabs([
    "📊 Обзор", "🧪 Гипотезы · 14", "👥 Жанры и демография", "🎧 Поведение",
    "🎵 Каталог треков", "🤖 ML", "🎯 Рекомендации",
    "🗓 Годы", "💳 Free vs Premium", "📣 Реклама", "🧑‍🤝‍🧑 Персоны",
    "🎚 A&R", "💡 Выводы",
])

# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def share_table(df: pd.DataFrame, group_col: str, groups: list[str],
                genres: list[str] = ML_GENRES) -> pd.DataFrame:
    ct = pd.crosstab(df[group_col], df["genre_primary"])
    ct = ct.reindex(index=groups, columns=genres).fillna(0)
    return (ct.div(ct.sum(axis=1).replace(0, np.nan), axis=0) * 100).round(2)


def heatmap(mat: pd.DataFrame, title: str, cbar: str = "%") -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=mat.values,
        x=list(mat.columns),
        y=list(mat.index),
        colorscale="Greens",
        text=np.round(mat.values, 1),
        texttemplate="%{text}",
        hovertemplate="%{y} · %{x}: %{z:.1f}" + cbar + "<extra></extra>",
        colorbar=dict(title=cbar),
    ))
    fig.update_layout(title=title, height=90 + 62 * len(mat.index), **PLOT_LAYOUT)
    fig.update_xaxes(tickangle=-25)
    return fig


def show_fig(path: str, caption: str | None = None) -> None:
    st.image(str(FIGURES / path), caption=caption, width="stretch")


# --------------------------------------------------------------------------
# TAB 1 — overview
# --------------------------------------------------------------------------
with tabs[0]:
    left, right = st.columns([1.35, 1])

    with left:
        overall = (
            uf["genre_primary"].value_counts().reindex(ML_GENRES).dropna()
            .sort_values(ascending=True)
        )
        share = (overall / overall.sum() * 100).round(2)
        fig = go.Figure(go.Bar(
            x=share.values, y=share.index, orientation="h",
            marker_color=GREEN,
            text=[f"{v:.1f}%" for v in share.values], textposition="outside",
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        ))
        fig.update_layout(title="Любимый жанр (доля респондентов)",
                          xaxis_title="%", height=430, **PLOT_LAYOUT)
        fig.update_xaxes(range=[0, share.max() * 1.18])
        st.plotly_chart(fig, width="stretch")

    with right:
        gcount = uf["gender"].value_counts().reindex(genders)
        fig = go.Figure(go.Pie(
            labels=gcount.index, values=gcount.values, hole=0.55,
            marker_colors=[GENDER_COLORS[g] for g in gcount.index],
            textinfo="label+percent",
        ))
        fig.update_layout(title="Пол респондентов", height=210, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")

        acount = uf["age_group"].value_counts().reindex(ages)
        fig = px.bar(
            x=[AGE_LABELS_RU[a] for a in acount.index], y=acount.values,
            labels={"x": "Возраст", "y": "Респондентов"},
            color_discrete_sequence=[DARK],
        )
        fig.update_layout(title="Возрастные группы", height=210, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")

    st.markdown("### Что важно знать сразу")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info(
            f"**Топ-3 жанра** дают "
            f"{top_genre.head(3).sum():.0f}% всех ответов: "
            + ", ".join(f"{g} ({v:.0f}%)" for g, v in top_genre.head(3).items())
        )
    with c2:
        st.info(
            f"**Ядро аудитории** — 12–35 лет: "
            f"{uf['age_group'].isin(['12~20', '20~35']).mean() * 100:.0f}% "
            "выбранного среза."
        )
    with c3:
        st.info(
            f"**{uf['plan'].eq('Free').mean() * 100:.0f}%** сидят на бесплатном "
            f"тарифе, средняя оценка рекомендаций — {uf['rec_rating'].mean():.2f}/5."
        )

    st.caption(
        "Полные таблицы и графики: `reports/insights.md`, `reports/tables/`, "
        "`reports/figures/`."
    )

# --------------------------------------------------------------------------
# TAB 2 - hypotheses
# --------------------------------------------------------------------------
with tabs[1]:
    render_hypotheses()

# --------------------------------------------------------------------------
# TAB 3 - genre x demographics
# --------------------------------------------------------------------------
with tabs[2]:
    dim = st.radio("Разрез", ["Пол", "Возраст"], horizontal=True)
    if dim == "Пол":
        groups, col, labels = genders, "gender", {g: g for g in genders}
    else:
        groups, col, labels = ages, "age_group", AGE_LABELS_RU

    mat = share_table(uf, col, groups)
    mat.index = [labels[g] for g in groups]

    st.plotly_chart(
        heatmap(mat, f"Доля жанра внутри каждой группы ({dim.lower()}), %"),
        width="stretch",
    )

    st.markdown("#### Сравнение долей")
    long = mat.reset_index().melt(id_vars=mat.index.name or "index",
                                  var_name="Жанр", value_name="Доля")
    long.columns = ["Группа", "Жанр", "Доля"]
    fig = px.bar(
        long, x="Жанр", y="Доля", color="Группа", barmode="group",
        color_discrete_sequence=[GREEN, DARK, GREY, "#7BD88F"],
        labels={"Доля": "% внутри группы"},
    )
    fig.update_layout(height=440, **PLOT_LAYOUT)
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Топ-3 жанра в каждой группе")
    rows = []
    for g in groups:
        s = mat.loc[labels[g]].sort_values(ascending=False).head(3)
        rows.append({
            "Группа": labels[g],
            "1-е место": f"{s.index[0]} ({s.iloc[0]:.1f}%)",
            "2-е место": f"{s.index[1]} ({s.iloc[1]:.1f}%)",
            "3-е место": f"{s.index[2]} ({s.iloc[2]:.1f}%)",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.warning(
        "Связь «демография ↔ жанр» статистически значима только из-за размера "
        "выборки: Cramér's V ≈ 0.10, то есть распределения внутри групп почти "
        "одинаковые. Не переоценивайте различия."
    )

    with st.expander("Показать контрольные графики из отчёта"):
        a, b = st.columns(2)
        with a:
            show_fig("03_genre_by_gender_heatmap.png")
        with b:
            show_fig("05_genre_by_age_heatmap.png")

# --------------------------------------------------------------------------
# TAB 4 - behaviour
# --------------------------------------------------------------------------
with tabs[3]:
    st.markdown("### Как слушают музыку")
    freq_df = uf[uf["listening_freq"].isin(FREQ_ORDER)]
    if len(freq_df):
        fa = pd.crosstab(freq_df["age_group"], freq_df["listening_freq"]).reindex(
            index=ages, columns=FREQ_ORDER).fillna(0)
        fa = (fa.div(fa.sum(axis=1).replace(0, np.nan), axis=0) * 100).round(1)
        fa.index = [AGE_LABELS_RU[a] for a in ages]
        st.plotly_chart(
            heatmap(fa, "Частота прослушивания внутри возрастной группы, %"),
            width="stretch",
        )
        st.caption(
            "«Context only» — ответы вида «в дороге», «на тренировке»; "
            "они не относятся к частоте и исключены из этого графика."
        )

    c1, c2 = st.columns(2)
    with c1:
        plan = pd.crosstab(uf["age_group"], uf["plan"]).reindex(
            index=ages, columns=PLAN_ORDER).fillna(0)
        plan_pct = plan.div(plan.sum(axis=1).replace(0, np.nan), axis=0) * 100
        plan_pct.index = [AGE_LABELS_RU[a] for a in ages]
        fig = go.Figure()
        greens = ["#B7E4C7", "#95D5B2", "#74C69D", "#40916C", DARK]
        for i, p in enumerate(PLAN_ORDER):
            if p not in plan_pct:
                continue
            fig.add_bar(name=p, x=plan_pct.index, y=plan_pct[p],
                        marker_color=greens[i % len(greens)])
        fig.update_layout(barmode="stack", title="Тарифный план по возрасту, %",
                          yaxis_title="%", height=380, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")

    with c2:
        rating = (uf.groupby("genre_primary")["rec_rating"].mean()
                  .reindex(ML_GENRES).dropna().sort_values())
        fig = px.bar(
            x=rating.values, y=rating.index, orientation="h",
            color=rating.values, color_continuous_scale="Greens",
            labels={"x": "Средняя оценка", "y": ""},
        )
        fig.update_layout(title="Оценка рекомендаций Spotify по жанрам (1–5)",
                          height=380, coloraxis_showscale=False, **PLOT_LAYOUT)
        fig.update_xaxes(range=[1, 5])
        st.plotly_chart(fig, width="stretch")

    mood = uf.explode("mood_list").rename(columns={"mood_list": "mood"})
    mood = mood[mood["mood"].isin(MOOD_ORDER)]
    if len(mood):
        mg = pd.crosstab(mood["gender"], mood["mood"]).reindex(
            index=genders, columns=MOOD_ORDER).fillna(0)
        mg = (mg.div(mg.sum(axis=1).replace(0, np.nan), axis=0) * 100).round(1)
        mg.columns = [MOOD_LABELS_RU[m] for m in mg.columns]
        st.plotly_chart(
            heatmap(mg, "Что влияет на выбор музыки, % внутри гендера"),
            width="stretch",
        )

    c3, c4 = st.columns([1, 1])
    with c3:
        disc = uf["discovery_method"].value_counts().head(8).sort_values()
        fig = px.bar(x=disc.values, y=disc.index, orientation="h",
                     color_discrete_sequence=[DARK],
                     labels={"x": "Респондентов", "y": ""})
        fig.update_layout(title="Как находят новую музыку", height=340, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")
    with c4:
        dev_cols = [c for c in uf.columns if c.startswith("uses_")]
        dev = uf[dev_cols].mean().mul(100).sort_values()
        dev.index = [c.replace("uses_", "").replace("_", " ") for c in dev.index]
        fig = px.bar(x=dev.values, y=dev.index, orientation="h",
                     color_discrete_sequence=[GREEN],
                     labels={"x": "% пользователей", "y": ""})
        fig.update_layout(title="Устройства для Spotify (multi-select)",
                          height=340, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
# TAB 5 - track catalogue
# --------------------------------------------------------------------------
with tabs[4]:
    st.markdown("### Каталог треков: жанры и звучание")
    c1, c2 = st.columns([1.25, 1])
    with c1:
        fig = px.box(
            tracks, x="playlist_genre", y="track_popularity",
            color="playlist_genre", category_orders={"playlist_genre": TRACK_GENRES},
            color_discrete_sequence=["#1DB954", "#191414", "#40916C",
                                     "#95D5B2", "#535353", "#B7E4C7"],
            labels={"playlist_genre": "Жанр", "track_popularity": "Popularity (0–100)"},
        )
        fig.update_layout(title="Популярность треков по плейлист-жанрам",
                          height=420, showlegend=False, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")
    with c2:
        stats = tracks.groupby("playlist_genre").agg(
            popularity=("track_popularity", "mean"),
            danceability=("danceability", "mean"),
            energy=("energy", "mean"),
            valence=("valence", "mean"),
        ).reindex(TRACK_GENRES).round(2)
        fig = go.Figure()
        for col, color in [("popularity", GREEN), ("danceability", "#40916C"),
                           ("energy", DARK), ("valence", "#95D5B2")]:
            fig.add_bar(name=col, x=stats.index, y=stats[col], marker_color=color)
        fig.update_layout(barmode="group", title="Средние показатели по жанрам",
                          height=420, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")

    c3, c4 = st.columns(2)
    with c3:
        prof = tracks.groupby("playlist_genre")[AUDIO_FEATURES[:8]].mean().reindex(
            TRACK_GENRES)
        norm = (prof - prof.min()) / (prof.max() - prof.min())
        st.plotly_chart(
            heatmap(norm.round(2), "Аудио-профиль жанра (min–max)", ""),
            width="stretch",
        )
    with c4:
        corr = tracks[AUDIO_FEATURES + ["track_popularity", "release_year"]].corr()
        fig = px.imshow(
            corr.round(2), text_auto=True, color_continuous_scale="Greens",
            zmin=-1, zmax=1, aspect="auto",
        )
        fig.update_layout(title="Корреляции признаков", height=520, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")

    by_year = tracks.groupby("release_year").agg(
        tracks=("track_id", "count"), popularity=("track_popularity", "mean")
    ).reset_index()
    by_year = by_year[by_year["tracks"] >= 20]
    fig = px.line(by_year, x="release_year", y="popularity",
                  labels={"release_year": "Год релиза",
                          "popularity": "Средняя популярность"})
    fig.update_traces(line_color=GREEN, line_width=3)
    fig.update_layout(title="Популярность по годам релиза", height=380, **PLOT_LAYOUT)
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### Топ артистов по числу треков в каталоге")
    artists = tracks["track_artist"].value_counts().head(12).sort_values()
    fig = px.bar(x=artists.values, y=artists.index, orientation="h",
                 color_discrete_sequence=[DARK],
                 labels={"x": "Треков", "y": ""})
    fig.update_layout(height=380, **PLOT_LAYOUT)
    st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------
# TAB 6 - ML
# --------------------------------------------------------------------------
with tabs[5]:
    st.markdown("### Модели и их качество")
    m = metrics["models"]

    def card(col, title: str, block: dict, lines: list[tuple[str, str]]) -> None:
        with col:
            st.markdown(f"**{title}**")
            for label, value in lines:
                st.metric(label, value)
            st.caption(block["task"])

    c1, c2, c3 = st.columns(3)
    g = m["track_genre_classifier"]["scores"]
    card(c1, "Жанр по звучанию", m["track_genre_classifier"], [
        ("Accuracy", f"{g['accuracy']:.1%}"),
        ("Baseline", f"{g['baseline_accuracy']:.1%}"),
        ("Macro F1", f"{g['macro_f1']:.3f}"),
    ])
    p = m["track_popularity_regressor"]["scores"]
    card(c2, "Популярность трека", m["track_popularity_regressor"], [
        ("R²", f"{p['r2']:.3f}"),
        ("MAE", f"{p['mae']:.1f}"),
        ("Baseline MAE", f"{p['baseline_mae']:.1f}"),
    ])
    h = m["track_hit_classifier"]["scores"]
    card(c3, "Хит / не хит", m["track_hit_classifier"], [
        ("ROC-AUC", f"{h['roc_auc']:.3f}"),
        ("PR-AUC", f"{h['average_precision']:.3f}"),
        ("Доля хитов", f"{h['hit_rate_test']:.1%}"),
    ])

    st.divider()

    st.markdown("#### 🎧 Аудио-лаборатория")
    st.caption(
        "Покрутите признаки трека — модели предскажут жанр, популярность "
        "и вероятность стать хитом (popularity ≥ 70)."
    )
    with st.container():
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            dance = st.slider("Danceability", 0.0, 1.0, 0.65, 0.01)
            energy = st.slider("Energy", 0.0, 1.0, 0.70, 0.01)
            valence = st.slider("Valence (настроение)", 0.0, 1.0, 0.50, 0.01)
        with a2:
            acoustic = st.slider("Acousticness", 0.0, 1.0, 0.15, 0.01)
            instr = st.slider("Instrumentalness", 0.0, 1.0, 0.02, 0.01)
            speech = st.slider("Speechiness", 0.0, 1.0, 0.07, 0.01)
        with a3:
            live = st.slider("Liveness", 0.0, 1.0, 0.18, 0.01)
            tempo = st.slider("Tempo, BPM", 60.0, 200.0, 120.0, 1.0)
            loud = st.slider("Loudness, dB", -30.0, 0.0, -6.0, 0.5)
        with a4:
            dur = st.slider("Длительность, мин", 0.5, 10.0, 3.6, 0.1)
            genre = st.selectbox("Плейлист-жанр", TRACK_GENRES, index=0)
            year = st.slider("Год релиза", 1960, 2020, 2019)
            key = st.slider("Key", 0, 11, 5)

    row = {
        "danceability": dance, "energy": energy, "loudness": loud,
        "speechiness": speech, "acousticness": acoustic,
        "instrumentalness": instr, "liveness": live, "valence": valence,
        "tempo": tempo, "duration_min": dur, "release_year": year,
        "key": key, "mode": 1, "playlist_genre": genre,
    }
    input_df = pd.DataFrame([row])[TRACK_NUMERIC + TRACK_CATEGORICAL]

    pop_pred = float(models["popularity"]["pipeline"].predict(input_df)[0])
    hit_prob = float(models["hit"]["pipeline"].predict_proba(input_df)[0, 1])
    genre_proba = models["genre"]["model"].predict_proba(
        input_df[AUDIO_ONLY]
    )[0]
    genre_classes = models["genre"]["classes"]
    top_i = int(np.argmax(genre_proba))

    r1, r2, r3 = st.columns(3)
    r1.metric("Ожидаемая популярность", f"{pop_pred:.0f} / 100")
    r2.metric("Вероятность хита", f"{hit_prob:.0%}")
    r3.metric("Похоже на жанр", genre_classes[top_i].upper())

    proba_df = pd.DataFrame({
        "Жанр": genre_classes, "Вероятность": genre_proba,
    }).sort_values("Вероятность", ascending=True)
    fig = px.bar(proba_df, x="Вероятность", y="Жанр", orientation="h",
                 color="Вероятность", color_continuous_scale="Greens",
                 text_auto=".0%")
    fig.update_layout(height=300, coloraxis_showscale=False,
                      title="Какому жанру соответствует звучание", **PLOT_LAYOUT)
    st.plotly_chart(fig, width="stretch")

    st.divider()
    st.markdown("#### 🧪 Эксперимент: можно ли угадать любимый жанр по анкете?")
    with st.expander("Открыть интерактивный предсказатель", expanded=False):
        st.caption(
            "Модель обучена на 22 000 анкет. Проверьте сами: меняйте параметры "
            "и смотрите, насколько «уверенно» она отвечает. Правильный вывод — "
            "почти никак: жанр слабо связан с демографией."
        )
        e1, e2, e3 = st.columns(3)
        with e1:
            u_age = st.selectbox("Возраст", AGE_ORDER, index=2,
                                 format_func=lambda a: AGE_LABELS_RU[a])
            u_gender = st.selectbox("Пол", GENDER_ORDER)
            u_plan = st.selectbox("Тариф", PLAN_ORDER)
        with e2:
            u_mood = st.selectbox("Настроение", list(MOOD_LABELS_RU),
                                  format_func=lambda m: MOOD_LABELS_RU[m])
            u_freq = st.selectbox("Частота", FREQ_ORDER + ["Context only"], index=4)
            u_time = st.selectbox("Время суток", sorted(uf["time_slot"].unique()))
        with e3:
            u_rating = st.slider("Оценка рекомендаций", 1, 5, 3)
            u_content = st.selectbox("Контент", ["Music", "Podcast"])
            u_device = st.selectbox("Устройство", sorted(uf["device_primary"].unique()))

        urow = {
            "age_group": u_age,
            "gender": u_gender,
            "plan": u_plan,
            "usage_period": "1 year to 2 years",
            "content_pref": u_content,
            "mood_primary": u_mood,
            "listening_freq": u_freq,
            "discovery_method": "Recommendations",
            "podcast_freq": "Rarely",
            "device_primary": u_device,
            "time_slot": u_time,
            "age_index": AGE_ORDER.index(u_age),
            "rec_rating": u_rating,
        }
        uX = user_feature_frame(pd.DataFrame([urow]))
        proba = models["user_genre"]["pipeline"].predict_proba(uX)[0]
        classes = models["user_genre"]["classes"]
        udf = pd.DataFrame({"Жанр": classes, "Вероятность": proba}).sort_values(
            "Вероятность", ascending=True)
        fig = px.bar(udf, x="Вероятность", y="Жанр", orientation="h",
                     color="Вероятность", color_continuous_scale="Greens",
                     text_auto=".0%")
        fig.update_layout(height=340, coloraxis_showscale=False, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")
        st.info(
            f"Максимальная вероятность — {udf['Вероятность'].max():.0%}. "
            "Accuracy модели ≈ baseline (20%), то есть по анкете жанр "
            "предсказать нельзя. Это отрицательный, но полезный результат."
        )

    st.divider()
    st.markdown("#### Диагностика моделей")
    d1, d2 = st.columns(2)
    with d1:
        show_fig("33_genre_confusion.png", "Жанр по аудио-признакам")
        show_fig("32b_hit_model.png", "Хит-модель: ROC и важность признаков")
    with d2:
        show_fig("30_user_genre_confusion.png", "Вкус по анкете (слабая модель)")
        show_fig("31_user_genre_importance.png", "Что влияет на предсказание вкуса")
        show_fig("34_clusters_pca.png", "Сегменты каталога (KMeans + PCA)")

    with st.expander("Про кластеризацию"):
        prof = models["clusters"]["profile"]
        st.dataframe(
            prof.reset_index()[
                ["cluster", "label", "tracks", "popularity", "energy",
                 "valence", "acousticness", "tempo"]
            ].rename(columns={
                "cluster": "Кластер", "label": "Профиль", "tracks": "Треков",
                "popularity": "Popularity", "energy": "Energy",
                "valence": "Valence", "acousticness": "Acousticness",
                "tempo": "Tempo",
            }),
            hide_index=True, width="stretch",
        )
        st.caption(
            f"Silhouette = {m['track_clusters']['silhouette']:.3f}: сегменты "
            "мягкие, границы между жанрами размыты — это ожидаемо для музыки."
        )

# --------------------------------------------------------------------------
# TAB 7 - recommendations
# --------------------------------------------------------------------------
with tabs[6]:
    st.markdown("### Content-based рекомендации")
    st.caption(
        "Рекомендации строятся по косинусной близости аудио-признаков. "
        "Это не продакшн-алгоритм Spotify, а демонстрация подхода."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Похожие треки")
        popular_pool = tracks.sort_values("track_popularity", ascending=False).head(400)
        choice = st.selectbox(
            "Выберите трек",
            options=popular_pool.index.tolist(),
            format_func=lambda i: f"{tracks.at[i, 'track_name']} — "
                                  f"{tracks.at[i, 'track_artist']}",
        )
        k = st.slider("Сколько рекомендаций", 5, 20, 10)
        recs = recommender.similar_to_index(choice, k)
        st.dataframe(
            recs[["track_name", "track_artist", "playlist_genre",
                  "track_popularity", "similarity"]].rename(columns={
                "track_name": "Трек", "track_artist": "Артист",
                "playlist_genre": "Жанр", "track_popularity": "Popularity",
                "similarity": "Сходство",
            }),
            hide_index=True, width="stretch",
        )

    with c2:
        st.markdown("#### Подборка под профиль")
        p_genre = st.selectbox("Жанр", ["любой"] + TRACK_GENRES)
        p_energy = st.slider("Энергия", 0.0, 1.0, 0.7, 0.05)
        p_valence = st.slider("Настроение (valence)", 0.0, 1.0, 0.5, 0.05)
        p_dance = st.slider("Танцевальность", 0.0, 1.0, 0.65, 0.05)
        p_tempo = st.slider("Темп", 60.0, 190.0, 120.0, 1.0)
        profile = profile_from_energy_valence(
            p_energy, p_valence, p_dance, p_tempo, acousticness=0.15
        )
        recs2 = recommender.similar_to_profile(
            profile, None if p_genre == "любой" else p_genre, k=10
        )
        st.dataframe(
            recs2[["track_name", "track_artist", "playlist_genre",
                   "track_popularity", "similarity"]].rename(columns={
                "track_name": "Трек", "track_artist": "Артист",
                "playlist_genre": "Жанр", "track_popularity": "Popularity",
                "similarity": "Сходство",
            }),
            hide_index=True, width="stretch",
        )

# --------------------------------------------------------------------------
# TAB 7–11 — product sections
# --------------------------------------------------------------------------
with tabs[7]:
    render_years(tracks)

with tabs[8]:
    render_free_paid(users)

with tabs[9]:
    render_ads(users)

with tabs[10]:
    render_personas(users)

with tabs[11]:
    render_ar(ar_scorer)

# --------------------------------------------------------------------------
# TAB 13 — conclusions
# --------------------------------------------------------------------------
with tabs[12]:
    st.markdown("### 💡 Ключевые выводы")
    insights_path = REPORTS / "insights.md"
    if insights_path.exists():
        st.markdown(insights_path.read_text(encoding="utf-8"))
        st.download_button(
            "Скачать отчёт (Markdown)",
            data=insights_path.read_text(encoding="utf-8").encode("utf-8"),
            file_name="spotify_insights.md",
            mime="text/markdown",
        )
    else:
        st.warning("Запустите `python -m src.analysis`, чтобы создать отчёт.")
