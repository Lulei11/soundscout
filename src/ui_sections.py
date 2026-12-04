"""Streamlit sections for the product tabs.

Keeping them in a separate module keeps `app.py` readable: every function
renders one tab and can be tested / reused independently.

Tabs:
  render_years        — interactive year window (catalogue)
  render_free_paid    — Free vs Premium audience comparison
  render_ads          — ad inventory, channels, placements
  render_personas     — segments + campaign planner
  render_ar           — A&R track scoring (X-ray)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import timeline
from src.ar_score import ARScorer
from src.config import (
    AGE_LABELS_RU,
    AGE_ORDER,
    FIGURES,
    GENDER_ORDER,
    ML_GENRES,
    REPORTS,
    TRACK_GENRES,
)
from src.segment_intel import (
    CHANNELS,
    MOOD_RU,
    ad_recommendations,
    ad_summary,
    campaign_advice,
    campaign_snapshot,
    free_vs_paid_insights,
    plan_behavior,
    plan_genre_share,
    plan_lift,
    plan_profile,
)

GREEN = "#1DB954"
DARK = "#191414"
GREY = "#9E9E9E"
PLOT_LAYOUT = dict(template="plotly_white", margin=dict(l=10, r=10, t=50, b=10))

GENRE_RU = {
    "Melody": "Мелодии",
    "Rap": "Рэп",
    "Pop": "Поп",
    "Classical": "Классика",
    "Rock": "Рок",
    "Jazz": "Джаз",
    "K-Pop": "K-Pop",
    "Electronic/Dance": "Электроника",
    "Old Songs": "Старые песни",
}

DEVICE_RU = {
    "Smartphone": "Смартфон",
    "Computer or laptop": "ПК / ноутбук",
    "Smart speakers or voice assistants": "Умная колонка",
    "Tablet": "Планшет",
    "Wearable devices": "Носимые устройства",
}

TIME_RU = {"Morning": "Утро", "Afternoon": "День", "Evening": "Вечер", "Night": "Ночь"}


def _heatmap(mat: pd.DataFrame, title: str, cbar: str = "%") -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=mat.values, x=list(mat.columns), y=list(mat.index),
        colorscale="Greens", text=np.round(mat.values, 1),
        texttemplate="%{text}", hovertemplate="%{y} · %{x}: %{z:.1f}" + cbar,
        colorbar=dict(title=cbar),
    ))
    fig.update_layout(title=title, height=90 + 55 * len(mat.index), **PLOT_LAYOUT)
    fig.update_xaxes(tickangle=-20)
    return fig


def _bullets(lines: list[str]) -> None:
    for line in lines:
        st.markdown(f"- {line}")


# --------------------------------------------------------------------------
# years
# --------------------------------------------------------------------------
def render_years(tracks: pd.DataFrame) -> None:
    st.markdown("### 🗓 Интерактив по годам")
    st.caption(
        "Каталог треков покрывает 1957–2020. Двигайте окно — всё пересчитывается: "
        "жанры, звучание, артисты и треки. Это не опрос: здесь только каталог."
    )

    y_min, y_max = int(tracks["release_year"].min()), int(tracks["release_year"].max())
    y0, y1 = st.slider("Окно годов", y_min, y_max, (1990, 2020), step=1)

    snap = timeline.year_slice(tracks, y0, y1)
    if not snap.get("tracks"):
        st.warning("В этом окне нет треков.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Треков в окне", f"{snap['tracks']:,}".replace(",", " "))
    c2.metric("Артистов", f"{snap['artists']:,}".replace(",", " "))
    c3.metric("Средняя популярность", f"{snap['popularity']:.1f} / 100")
    top_g = max(snap["genre_mix"].items(), key=lambda kv: kv[1])
    c4.metric("Главный жанр", top_g[0], f"{top_g[1]:.1f}% окна")

    left, right = st.columns(2)
    with left:
        mix = pd.Series(snap["genre_mix"]).sort_values()
        fig = px.bar(x=mix.values, y=mix.index, orientation="h",
                     color=mix.values, color_continuous_scale="Greens",
                     labels={"x": "% окна", "y": ""})
        fig.update_layout(title="Жанры внутри окна", height=360,
                          coloraxis_showscale=False, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")
    with right:
        artists = pd.DataFrame(snap["top_artists"]).sort_values("tracks")
        fig = px.bar(artists, x="tracks", y="artist", orientation="h",
                     color_discrete_sequence=[DARK],
                     labels={"tracks": "Треков", "artist": ""})
        fig.update_layout(title="Топ-артисты окна", height=360, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")

    c5, c6 = st.columns([1, 1.35])
    with c5:
        prof = timeline.normalize_profile(snap["profile"])
        labels = {
            "danceability": "Танцевальность", "energy": "Энергия",
            "valence": "Настроение", "acousticness": "Акустичность",
            "instrumentalness": "Инструментальность", "tempo": "Темп",
            "duration_min": "Длительность",
        }
        keys = list(prof)
        fig = go.Figure(go.Scatterpolar(
            r=[prof[k] for k in keys] + [prof[keys[0]]],
            theta=[labels[k] for k in keys] + [labels[keys[0]]],
            fill="toself", line_color=GREEN, fillcolor="rgba(29,185,84,0.18)",
        ))
        fig.update_layout(title="Аудио-профиль окна (0–1)",
                          polar=dict(radialaxis=dict(range=[0, 1], showticklabels=False)),
                          height=380, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")
    with c6:
        pop = timeline.popularity_by_genre_year(tracks, y0, y1)
        if len(pop):
            fig = go.Figure()
            for i, g in enumerate(pop.columns):
                fig.add_scatter(x=pop.index, y=pop[g], name=g, mode="lines+markers",
                                line=dict(width=2))
            fig.update_layout(title="Популярность жанров по годам",
                              xaxis_title="Год", yaxis_title="Popularity",
                              height=380, **PLOT_LAYOUT,
                              legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, width="stretch")

    changed = timeline.what_changed(tracks, y0, y1)
    if changed:
        st.markdown("#### Что изменилось внутри окна")
        _bullets(changed)

    st.markdown("#### Топ-треки окна")
    top = pd.DataFrame(snap["top_tracks"]).rename(columns={
        "track_name": "Трек", "track_artist": "Артист",
        "playlist_genre": "Жанр", "track_popularity": "Popularity",
    })
    st.dataframe(top, hide_index=True, width="stretch")


# --------------------------------------------------------------------------
# free vs paid
# --------------------------------------------------------------------------
def render_free_paid(users: pd.DataFrame) -> None:
    st.markdown("### 💳 Free vs Premium: кто что слушает")
    st.caption(
        "Тариф — единственное поле, которое прямо делит аудиторию на "
        "рекламную и платную. Смотрим жанры, привычки и качество рекомендаций."
    )

    share = plan_genre_share(users)
    lift = plan_lift(users)
    prof = plan_profile(users)
    behavior = plan_behavior(users)

    fig = go.Figure()
    fig.add_bar(name="Free (с рекламой)", x=share.index, y=share["Free"],
                marker_color=GREY)
    fig.add_bar(name="Платные", x=share.index, y=share["Paid"], marker_color=GREEN)
    fig.update_layout(barmode="group", title="Доля жанра внутри группы, %",
                      yaxis_title="%", height=420, **PLOT_LAYOUT)
    st.plotly_chart(fig, width="stretch")

    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown("#### Профиль групп")
        show = prof[["users", "share_pct", "top_genre", "avg_rating",
                     "daily_pct", "premium_willing_pct"]].rename(columns={
            "users": "Человек", "share_pct": "Доля, %", "top_genre": "Топ-жанр",
            "avg_rating": "Оценка", "daily_pct": "Ежедневно, %",
            "premium_willing_pct": "Готовы платить, %",
        })
        st.dataframe(show, width="stretch")
    with c2:
        st.markdown("#### Инсайты")
        _bullets(free_vs_paid_insights(users))

    st.markdown("#### Lift: что over-index в каждой группе")
    lift_show = lift.copy()
    lift_show.columns = ["Free, x к среднему", "Paid, x к среднему"]
    st.dataframe(lift_show.style.background_gradient(cmap="Greens", axis=None),
                 width="stretch")
    st.caption(
        "Lift = доля жанра внутри группы / доля жанра во всей выборке. "
        "1.0 — как у всех, > 1 — жанр любит именно эта группа."
    )

    c3, c4 = st.columns(2)
    with c3:
        mood_rows = []
        for group, payload in behavior.items():
            for mood, value in payload["mood"].items():
                mood_rows.append({"Группа": group, "Триггер": MOOD_RU.get(mood, mood),
                                  "Доля, %": value})
        fig = px.bar(pd.DataFrame(mood_rows), x="Триггер", y="Доля, %",
                     color="Группа", barmode="group",
                     color_discrete_sequence=[GREY, GREEN])
        fig.update_layout(title="Зачем включают музыку", height=360, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")
    with c4:
        dev_rows = []
        for group, payload in behavior.items():
            for dev, value in payload["device"].items():
                dev_rows.append({"Группа": group, "Устройство": DEVICE_RU.get(dev, dev),
                                 "Доля, %": value})
        fig = px.bar(pd.DataFrame(dev_rows), x="Устройство", y="Доля, %",
                     color="Группа", barmode="group",
                     color_discrete_sequence=[GREY, GREEN])
        fig.update_layout(title="Устройства", height=360, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")


# --------------------------------------------------------------------------
# advertising
# --------------------------------------------------------------------------
def render_ads(users: pd.DataFrame) -> None:
    st.markdown("### 📣 Реклама: инвентарь, каналы, плейсменты")
    st.warning(
        "В опросе нет показов, кликов и CTR. Всё ниже — честные прокси: "
        "Free-тариф = рекламный инвентарь, каналы обнаружения = возможные "
        "плейсменты, готовность платить = риск ухода из инвентаря."
    )

    summary = ad_summary(users)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Рекламный инвентарь", f"{summary['n_free']:,}".replace(",", " "),
              f"{summary['free_share_pct']}% выборки")
    c2.metric("Готовы платить", f"{summary['willing_to_pay_pct']}%",
              f"{summary['willing_users']:,} человек".replace(",", " "))
    c3.metric("Оценка рекомендаций", f"{summary['free_rating']}",
              f"Paid: {summary['paid_rating']}")
    c4.metric("Ежедневно слушают", f"{summary['free_daily_pct']}%", "среди Free")

    left, right = st.columns(2)
    with left:
        genre = pd.DataFrame(summary["genres"]).sort_values("share_pct")
        fig = px.bar(genre, x="share_pct", y="genre", orientation="h",
                     color="share_pct", color_continuous_scale="Greens",
                     labels={"share_pct": "% Free-аудитории", "genre": ""})
        fig.update_layout(title="Кого достигает реклама: жанры",
                          height=360, coloraxis_showscale=False, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")
    with right:
        ch = pd.Series(summary["channels"]).sort_values()
        colors = [GREEN if c in ("Recommendations", "Playlists") else GREY
                  for c in ch.index]
        fig = go.Figure(go.Bar(x=ch.values, y=[CHANNELS.get(c, c) for c in ch.index],
                               orientation="h", marker_color=colors,
                               text=[f"{v:.1f}%" for v in ch.values],
                               textposition="outside"))
        fig.update_layout(title="Как Free-аудитория находит музыку",
                          xaxis_title="% Free-аудитории",
                          height=360, **PLOT_LAYOUT)
        fig.update_xaxes(range=[0, max(ch.values) * 1.25])
        st.plotly_chart(fig, width="stretch")

    free = users[users["plan"] == "Free"]
    mat = pd.crosstab(free["device_primary"], free["time_slot"])
    mat = mat.reindex(columns=["Morning", "Afternoon", "Evening", "Night"]).fillna(0)
    mat = (mat.div(mat.sum(axis=1), axis=0) * 100).round(1)
    mat.index = [DEVICE_RU.get(d, d) for d in mat.index]
    mat.columns = [TIME_RU[c] for c in mat.columns]
    st.plotly_chart(
        _heatmap(mat, "Устройство × время суток, % внутри устройства"),
        width="stretch",
    )

    st.markdown("#### Что делать медиаплану")
    _bullets(ad_recommendations(summary))

    with st.expander("Все плейсменты (устройство / время)"):
        st.dataframe(pd.DataFrame(summary["top_placements"]).rename(columns={
            "device": "Устройство", "time_slot": "Время",
            "share_pct": "Доля Free, %",
        }), hide_index=True, width="stretch")


# --------------------------------------------------------------------------
# personas + campaign planner
# --------------------------------------------------------------------------
def render_personas(users: pd.DataFrame) -> None:
    st.markdown("### 🧑‍🤝‍🧑 Персоны и конструктор кампаний")
    path = REPORTS / "personas.json"
    if not path.exists():
        st.warning("Запустите `python -m src.personas`, чтобы построить персоны.")
        return
    payload = json.loads(path.read_text(encoding="utf-8"))
    st.caption(f"Метод: {payload['method']}. Silhouette = {payload['silhouette']}. "
               "Сегменты поведенческие: жанр внутри групп почти одинаковый, "
               "поэтому персоны различаются привычками.")

    cols = st.columns(min(5, len(payload["personas"])))
    for col, p in zip(cols, payload["personas"]):
        with col:
            st.metric(p["name"], f"{p['size']:,}".replace(",", " "),
                      f"{p['share_pct']}% · {p['top_genre']}")
            st.caption(f"Оценка {p['avg_rating']} · "
                       f"Free {p['free_share_pct']}%")

    with st.expander("Детали персон"):
        rows = [{
            "Персона": p["name"], "Размер": p["size"], "Доля, %": p["share_pct"],
            "Топ-жанр": p["top_genre"], "Lift жанра": p["genre_lift"],
            "Оценка": p["avg_rating"], "Free, %": p["free_share_pct"],
            "Готовы платить, %": p["premium_willing_pct"],
            "Устройство": p["device"][0][0] if p["device"] else "",
            "Время": p["time_slot"][0][0] if p["time_slot"] else "",
        } for p in payload["personas"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.image(str(FIGURES / "50_personas.png"), width="stretch")

    st.divider()
    st.markdown("#### 🎯 Конструктор кампании")
    st.caption("Выберите аудиторию — получите медиаплан и жанровый lift.")
    c1, c2, c3 = st.columns(3)
    with c1:
        ages = st.multiselect("Возраст", AGE_ORDER, default=AGE_ORDER,
                              format_func=lambda a: AGE_LABELS_RU[a],
                              key="cmp_ages")
    with c2:
        genders = st.multiselect("Пол", GENDER_ORDER, default=GENDER_ORDER,
                                 key="cmp_genders")
    with c3:
        genre = st.selectbox("Целевой жанр", ["любой"] + ML_GENRES,
                             format_func=lambda g: GENRE_RU.get(g, g),
                             key="cmp_genre")

    if not ages or not genders:
        st.info("Выберите хотя бы одну возрастную и одну гендерную группу.")
        return

    skip = [None] if genre == "любой" else [genre]
    snap = campaign_snapshot(users, ages, genders, skip[0])
    if snap["n_users"] < 50:
        st.warning("Слишком маленький сегмент.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Охват", f"{snap['n_users']:,}".replace(",", " "),
              f"{snap['share_pct']}% выборки")
    c2.metric("В целевом жанре", f"{snap['n_target']:,}".replace(",", " "))
    c3.metric("Free", f"{snap['free_share_pct']}%",
              f"платить готовы {snap['premium_willing_pct']}%")
    c4.metric("Ежедневно", f"{snap['daily_pct']}%",
              f"подкасты {snap['podcast_pct']}%")

    left, right = st.columns([1.1, 1])
    with left:
        gdf = pd.DataFrame(snap["genres"]).sort_values("share_pct")
        fig = px.bar(gdf, x="share_pct", y="genre", orientation="h",
                     color="lift", color_continuous_scale="Greens",
                     labels={"share_pct": "% сегмента", "genre": "",
                             "lift": "Lift"})
        fig.update_layout(title="Жанры сегмента (цвет = lift)",
                          height=340, **PLOT_LAYOUT)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("#### Медиаплан")
        _bullets(campaign_advice(snap, skip[0]))


# --------------------------------------------------------------------------
# A&R
# --------------------------------------------------------------------------
_PRESETS = {
    "Поп-хит": dict(danceability=0.72, energy=0.78, valence=0.72,
                    acousticness=0.08, instrumentalness=0.0, speechiness=0.06,
                    liveness=0.12, tempo=118.0, loudness=-5.0, duration_min=3.3),
    "Рок": dict(danceability=0.48, energy=0.88, valence=0.45,
                acousticness=0.05, instrumentalness=0.02, speechiness=0.05,
                liveness=0.22, tempo=138.0, loudness=-4.0, duration_min=4.2),
    "Атмосфера": dict(danceability=0.55, energy=0.45, valence=0.30,
                      acousticness=0.55, instrumentalness=0.35, speechiness=0.04,
                      liveness=0.14, tempo=96.0, loudness=-10.0, duration_min=4.6),
    "Рэп": dict(danceability=0.68, energy=0.70, valence=0.55,
                acousticness=0.10, instrumentalness=0.0, speechiness=0.28,
                liveness=0.14, tempo=92.0, loudness=-6.0, duration_min=3.1),
}


def render_ar(scorer: ARScorer) -> None:
    st.markdown("### 🎚 A&R X-ray: сможет ли трек стать хитом")
    st.caption(
        "Три модели сразу: популярность, вероятность хита (popularity ≥ 70) и "
        "жанр по звучанию. Плюс перцентили относительно жанра и конкретные правки. "
        "AR-score = 0.55 × P(хит) + 0.45 × близость к среднему хиту жанра."
    )

    c0, c1 = st.columns([1, 3])
    with c0:
        preset = st.selectbox("Шаблон", list(_PRESETS), index=0, key="ar_preset")
        genre = st.selectbox("Плейлист-жанр", TRACK_GENRES, index=0, key="ar_genre")
    base = _PRESETS[preset]

    with c1:
        a, b, c = st.columns(3)
        with a:
            dance = st.slider("Danceability", 0.0, 1.0, base["danceability"], 0.01,
                              key=f"dance_{preset}")
            energy = st.slider("Energy", 0.0, 1.0, base["energy"], 0.01,
                               key=f"energy_{preset}")
            valence = st.slider("Valence", 0.0, 1.0, base["valence"], 0.01,
                                key=f"valence_{preset}")
        with b:
            acoustic = st.slider("Acousticness", 0.0, 1.0, base["acousticness"], 0.01,
                                 key=f"acoustic_{preset}")
            instr = st.slider("Instrumentalness", 0.0, 1.0, base["instrumentalness"],
                              0.01, key=f"instr_{preset}")
            speech = st.slider("Speechiness", 0.0, 1.0, base["speechiness"], 0.01,
                               key=f"speech_{preset}")
        with c:
            live = st.slider("Liveness", 0.0, 1.0, base["liveness"], 0.01,
                             key=f"live_{preset}")
            tempo = st.slider("Tempo, BPM", 60.0, 200.0, base["tempo"], 1.0,
                              key=f"tempo_{preset}")
            loud = st.slider("Loudness, dB", -30.0, 0.0, base["loudness"], 0.5,
                             key=f"loud_{preset}")

    d, e = st.columns(2)
    with d:
        dur = st.slider("Длительность, мин", 0.5, 10.0, base["duration_min"], 0.1,
                        key=f"dur_{preset}")
    with e:
        year = st.slider("Год релиза", 1960, 2020, 2019, key=f"year_{preset}")

    features = dict(
        danceability=dance, energy=energy, valence=valence,
        acousticness=acoustic, instrumentalness=instr, speechiness=speech,
        liveness=live, tempo=tempo, loudness=loud, duration_min=dur,
        key=5, mode=1, release_year=year,
    )
    result = scorer.score(features, genre)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AR-score", f"{result['ar_score']:.0f} / 100")
    m2.metric("Ожидаемая популярность", f"{result['popularity']:.0f} / 100")
    m3.metric("Вероятность хита", f"{result['hit_probability']:.0%}")
    m4.metric("Похоже на жанр", result["predicted_genre"].upper())

    st.info(result["verdict"])

    left, right = st.columns([1.15, 1])
    with left:
        pct = pd.DataFrame(result["percentiles"]).sort_values("percentile")
        fig = go.Figure(go.Bar(
            x=pct["percentile"], y=pct["label"], orientation="h",
            marker_color=[GREEN if 25 <= v <= 75 else DARK for v in pct["percentile"]],
            text=[f"{v:.0f}-й перцентиль" for v in pct["percentile"]],
            textposition="outside",
        ))
        fig.update_layout(title=f"Где трек внутри жанра {genre}",
                          xaxis_title="Перцентиль (0–100)", height=380,
                          **PLOT_LAYOUT)
        fig.update_xaxes(range=[0, 118])
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("#### Что поправить")
        _bullets(result["advice"])
        st.markdown("#### Похожие хиты жанра")
        hits = pd.DataFrame(result["similar_hits"]).rename(columns={
            "track_name": "Трек", "track_artist": "Артист",
            "track_popularity": "Popularity", "similarity": "Сходство",
        })
        st.dataframe(hits, hide_index=True, width="stretch")

    with st.expander("Перцентили и цель по жанру (полная таблица)"):
        show = pct[["label", "value", "percentile", "target", "target_percentile"]]
        show.columns = ["Признак", "Значение", "Перцентиль", "Средний хит",
                        "Перцентиль цели"]
        st.dataframe(show, hide_index=True, width="stretch")


# --------------------------------------------------------------------------
# hypotheses
# --------------------------------------------------------------------------
VERDICT_STYLE = {
    "Подтверждается": ("✅", "#1DB954"),
    "Частично подтверждается": ("🟡", "#B7791F"),
    "Опровергается": ("❌", "#D64545"),
    "Нет данных": ("⚪", "#6e6e73"),
}


def render_hypotheses() -> None:
    st.markdown("### 🧪 Категория «Гипотезы»: все 14 проверок")
    st.caption(
        "Отдельная категория дашборда. 14 проверок на опросе, каталоге и двух "
        "внешних наборах. Отрицательные результаты оставлены намеренно: они "
        "экономят бюджет на ложных гипотезах."
    )

    path = REPORTS / "hypotheses.json"
    if not path.exists():
        st.warning("Нет reports/hypotheses.json — запустите `python -m src.hypotheses`.")
        return

    payload = json.loads(path.read_text(encoding="utf-8"))
    hypotheses = payload.get("hypotheses", [])
    counts = payload.get("counts", {})

    cols = st.columns(4)
    order = ["Подтверждается", "Частично подтверждается", "Опровергается", "Нет данных"]
    for col, verdict in zip(cols, order):
        emoji, _ = VERDICT_STYLE.get(verdict, ("•", GREY))
        col.metric(f"{emoji} {verdict}", counts.get(verdict, 0))

    st.markdown("#### Сводка")
    options = [v for v in order if v in counts]
    selected = st.multiselect("Фильтр по вердикту", options, default=options)
    shown = [h for h in hypotheses if h["verdict"] in selected]
    table = pd.DataFrame([
        {
            "№": h["id"],
            "Гипотеза": h["title"],
            "Вердикт": f"{VERDICT_STYLE.get(h['verdict'], ('',))[0]} {h['verdict']}",
            "Ключевая метрика": h["metric"],
        }
        for h in shown
    ])
    st.dataframe(table, hide_index=True, width="stretch")

    st.markdown("#### Разбор по гипотезам")
    for h in shown:
        emoji, _ = VERDICT_STYLE.get(h["verdict"], ("•", GREY))
        with st.expander(f"{h['id']} · {h['title']} — {emoji} {h['verdict']}",
                         expanded=True):
            st.markdown(f"**Метрика:** {h['metric']}")
            st.markdown(f"**Доказательство:** {h['evidence']}")
            st.markdown(f"**Ограничение:** {h['caveat']}")
            st.markdown(f"**Решение:** {h['action']}")
            st.caption(f"Источник: {h['source']}")

    fig_path = FIGURES / "47_hypotheses.png"
    if fig_path.exists():
        st.markdown("#### Визуальная проверка")
        st.image(str(fig_path), width="stretch")

    sources = pd.DataFrame(payload.get("sources", [])).rename(columns={
        "name": "Источник", "n": "Записей", "note": "Характер данных",
    })
    if len(sources):
        st.markdown("#### Источники")
        st.dataframe(sources, hide_index=True, width="stretch")

    st.warning(
        "Внешние наборы (Music Streaming Habits 2026 и Global Music Streaming "
        "Trends) помечены авторами как синтетические. Они показывают только "
        "направление, а не рыночную статистику. Данные о времени до Premium "
        "и причинах перехода Apple Music → Spotify в доступных наборах "
        "отсутствуют — эти вопросы требуют event-level данных."
    )

