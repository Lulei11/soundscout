"""Build a one-page visual report (Russian) from the cleaned data.

Creates:
  reports/figures/40_top_genres.png
  reports/figures/41_top_genres_by_gender.png
  reports/figures/42_top_genres_by_age.png
  reports/figures/43_track_genres.png
  reports/report.html   (self-contained, images embedded)

Run:  python -m src.make_report
"""
from __future__ import annotations

import base64
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from src.config import (
    AGE_LABELS_RU,
    AGE_ORDER,
    CLEAN_TRACKS,
    CLEAN_USERS,
    FIGURES,
    GENDER_ORDER,
    ML_GENRES,
    REPORTS,
    TRACK_GENRES,
    ensure_dirs,
)

GREEN = "#1DB954"
DARK = "#191414"
GREY = "#9E9E9E"
GENDER_RU = {"Female": "Женщины", "Male": "Мужчины", "Others": "Другое"}
GENDER_COLORS = {"Female": GREEN, "Male": DARK, "Others": GREY}

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
    "axes.titleweight": "bold",
    "axes.titlesize": 14,
})


def _save(fig, name: str) -> str:
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _b64(path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


# --------------------------------------------------------------------------
def top_genres(users: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """9 real genres + one aggregated 'неопределённые ответы' bucket = top-10."""
    real = users[users["genre_primary"].isin(ML_GENRES)]
    counts = real["genre_primary"].value_counts().reindex(ML_GENRES).dropna()
    junk = users["genre_primary"].isin(["Trending (random)", "All"]).sum()
    counts.loc["Неопределённые ответы"] = junk

    df = pd.DataFrame({
        "Жанр": counts.index,
        "Респондентов": counts.values,
    })
    real_total = int(counts.drop("Неопределённые ответы").sum())
    df["Доля, %"] = [
        round(n / real_total * 100, 1) if g != "Неопределённые ответы" else np.nan
        for g, n in zip(df["Жанр"], df["Респондентов"])
    ]
    df = df.sort_values("Респондентов")

    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    colors = [GREY if g == "Неопределённые ответы" else GREEN for g in df["Жанр"]]
    bars = ax.barh(df["Жанр"], df["Респондентов"], color=colors, height=0.72)
    for bar, n, share in zip(bars, df["Респондентов"], df["Доля, %"]):
        label = f"{n:,}  ({share}%)".replace(",", " ") if pd.notna(share) \
            else f"{n:,}  (не жанр)".replace(",", " ")
        ax.text(bar.get_width() + 60, bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=10, fontweight="bold")
    ax.set_title("Топ-10 жанров: сколько респондентов выбрали каждый")
    ax.set_xlabel("Число респондентов")
    ax.set_xlim(0, df["Респондентов"].max() * 1.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    return df.sort_values("Респондентов", ascending=False), _save(fig, "40_top_genres")

def by_gender(users: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    real = users[users["genre_primary"].isin(ML_GENRES)]
    ct = pd.crosstab(real["genre_primary"], real["gender"]).reindex(
        index=ML_GENRES, columns=GENDER_ORDER).fillna(0)
    share = ct.div(ct.sum(axis=0), axis=1) * 100  # % within each gender
    share = share.loc[share.mean(axis=1).sort_values().index]

    x = np.arange(len(share))
    w = 0.26
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    for i, g in enumerate(GENDER_ORDER):
        ax.bar(x + (i - 1) * w, share[g], w, label=GENDER_RU[g],
               color=GENDER_COLORS[g])
    ax.set_xticks(x, share.index, rotation=20, ha="right")
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0, xmax=100))
    ax.set_ylabel("Доля внутри группы, %")
    ax.set_title("Жанры по полу: доля жанра внутри каждой гендерной группы")
    ax.legend(title="", ncol=3, loc="upper right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    return share.round(1), _save(fig, "41_top_genres_by_gender")


def by_age(users: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    real = users[users["genre_primary"].isin(ML_GENRES)]
    ct = pd.crosstab(real["age_group"], real["genre_primary"]).reindex(
        index=AGE_ORDER, columns=ML_GENRES).fillna(0)
    share = ct.div(ct.sum(axis=1), axis=0) * 100
    order = share.mean().sort_values(ascending=False).index
    share = share[order]
    share.index = [AGE_LABELS_RU[a] for a in AGE_ORDER]

    greens = ["#B7E4C7", "#95D5B2", "#74C69D", "#40916C", "#1DB954",
              "#14833B", "#191414", "#535353", "#9E9E9E"]
    fig, ax = plt.subplots(figsize=(12.5, 5.2))
    left = np.zeros(len(share))
    for i, g in enumerate(share.columns):
        ax.barh(share.index, share[g], left=left, label=g,
                color=greens[i % len(greens)], height=0.68)
        left += share[g].values
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0, xmax=100))
    ax.set_title("Жанры по возрасту: состав предпочтений внутри группы")
    ax.legend(title="", ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.3),
              frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    return share.round(1), _save(fig, "42_top_genres_by_age")


def track_genres(tracks: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    stats = tracks.groupby("playlist_genre").agg(
        Треков=("track_id", "count"),
        Популярность=("track_popularity", "mean"),
    ).reindex(TRACK_GENRES).round(1).sort_values("Популярность")
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    bars = ax.barh(stats.index, stats["Популярность"], color=GREEN, height=0.65)
    for bar, v, n in zip(bars, stats["Популярность"], stats["Треков"]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}   ({int(n):,} треков)".replace(",", " "),
                va="center", fontsize=10, fontweight="bold")
    ax.set_xlim(0, stats["Популярность"].max() * 1.4)
    ax.set_xlabel("Средняя популярность Spotify (0–100)")
    ax.set_title("Средняя популярность жанров в каталоге треков")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)
    return stats.sort_values("Популярность", ascending=False), _save(fig, "43_track_genres")


# --------------------------------------------------------------------------
def product_cards() -> str:
    """Additional cards built from reports/product_summary.json (if present)."""
    path = REPORTS / "product_summary.json"
    if not path.exists():
        return ""
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    fp = data["free_vs_paid"]
    yr = data["years"]
    ads = data["ads"]
    pers = data.get("personas") or json.loads(
        (REPORTS / "personas.json").read_text(encoding="utf-8"))

    def fig(name: str) -> str:
        p = FIGURES / f"{name}.png"
        return f'<img src="data:image/png;base64,{_b64(p)}">' if p.exists() else ""

    plan_rows = "".join(
        f"<tr><td>{g}</td><td>{fp['share']['Free'][g]:.1f}%</td>"
        f"<td>{fp['share']['Paid'][g]:.1f}%</td>"
        f"<td>{fp['lift']['Free lift'][g]:.2f}</td>"
        f"<td>{fp['lift']['Paid lift'][g]:.2f}</td></tr>"
        for g in fp["share"]["Free"]
    )
    fp_ins = "".join(f"<li>{x}</li>" for x in fp["insights"])
    ad_ins = "".join(f"<li>{x}</li>" for x in ads["advice"])
    pers_rows = "".join(
        f"<tr><td>{p['rank']}</td><td>{p['name']}</td>"
        f"<td>{p['size']:,}</td><td>{p['share_pct']}%</td>"
        f"<td>{p['top_genre']}</td><td>{p['avg_rating']}</td></tr>".replace(",", " ")
        for p in pers["personas"]
    )
    decade_rows = "".join(
        f"<tr><td>{r['decade']}</td><td>{r['tracks']}</td>"
        f"<td>{r['popularity']:.1f}</td><td>{r['energy']:.2f}</td>"
        f"<td>{r['danceability']:.2f}</td></tr>"
        for r in yr["decades"]
    )

    return f"""
  <div class="card">
    <h2>6. Free vs Premium: кто что слушает</h2>
    <p>Доля жанра внутри бесплатной и платной аудитории. Lift &gt; 1 — жанр
       встречается чаще среднего.</p>
    {fig("44_free_vs_paid")}
    <ul style="font-size:15px;line-height:1.7">{fp_ins}</ul>
    <table><tr><th>Жанр</th><th>Free</th><th>Paid</th><th>Lift Free</th>
      <th>Lift Paid</th></tr>{plan_rows}</table>
    <div class="note"><b>Вывод:</b> бесплатная аудитория — это Melody и мейнстрим
      (Pop, Rap), платная — заметно чаще Rock и Jazz. Апселл логично строить
      на джазе и роке: там уже платят.</div>
  </div>

  <div class="card">
    <h2>7. Годы: как менялась музыка</h2>
    <p>Каталог {yr['min_year']}–{yr['max_year']}. Самый популярный год —
       {yr['best_year']['year']} (popularity {yr['best_year']['popularity']:.1f}),
       самый энергичный — {yr['most_energetic_year']['year']}
       (energy {yr['most_energetic_year']['energy']:.2f}).</p>
    {fig("45_years")}
    <table><tr><th>Десятилетие</th><th>Треков</th><th>Popularity</th>
      <th>Energy</th><th>Danceability</th></tr>{decade_rows}</table>
    <div class="note"><b>Вывод:</b> динамика по годам — готовый инструмент для
      плейлистов «эпох» и для выбора года релиза при релизе трека.</div>
  </div>

  <div class="card">
    <h2>8. Реклама: кому, где и когда показывать</h2>
    <p>В опросе нет показов и кликов, поэтому метрики — честные прокси:
       Free-тариф = рекламный инвентарь, каналы обнаружения = плейсменты,
       готовность платить = риск ухода из инвентаря.</p>
    {fig("46_ads")}
    <ul style="font-size:15px;line-height:1.7">{ad_ins}</ul>
  </div>

  <div class="card">
    <h2>9. Персоны аудитории</h2>
    <p>{pers['method']}, silhouette = {pers['silhouette']}. Сегменты
       поведенческие: вкус внутри групп почти одинаковый, поэтому персоны
       различаются привычками, а не жанром.</p>
    <table><tr><th>#</th><th>Персона</th><th>Размер</th><th>Доля</th>
      <th>Топ-жанр</th><th>Оценка</th></tr>{pers_rows}</table>
  </div>
"""


def hypotheses_cards() -> str:
    """Card with the hypothesis lab results (if reports/hypotheses.json exists)."""
    path = REPORTS / "hypotheses.json"
    if not path.exists():
        return ""
    import json

    data = json.loads(path.read_text(encoding="utf-8"))
    rows = ""
    for h in data.get("hypotheses", []):
        rows += (
            f"<tr><td>{h['id']}</td><td>{h['title']}</td>"
            f"<td>{h['verdict']}</td><td>{h['metric']}</td></tr>"
        )
    counts = data.get("counts", {})
    pills = " · ".join(f"<b>{k}</b> — {v}" for k, v in counts.items())

    fig_path = FIGURES / "47_hypotheses.png"
    fig_html = (f'<img src="data:image/png;base64,{_b64(fig_path)}">'
                if fig_path.exists() else "")

    return f"""
  <div class="card">
    <h2>10. Гипотезы: что подтвердилось, а что нет</h2>
    <p>Проверки на опросе, каталоге и двух внешних наборах. Отрицательные
       результаты оставлены намеренно: они экономят бюджет на ложных гипотезах.
       {pills}.</p>
    {fig_html}
    <table><tr><th>№</th><th>Гипотеза</th><th>Вердикт</th>
      <th>Ключевая метрика</th></tr>{rows}</table>
    <div class="note"><b>Честная граница:</b> время до покупки Premium и причины
      перехода Apple Music → Spotify в доступных данных отсутствуют. Внешние
      наборы синтетические, поэтому кросс-платформенные выводы помечены как
      «нет данных», а не проданы как факт.</div>
  </div>
"""


def build_html(users, tracks, gdf, share_gender, share_age, tstats,
               p_top, p_gender, p_age, p_track, extra: str = "") -> None:
    def title_row(g):
        return g.iloc[0]["Жанр"]

    kpi = [
        (f"{len(users):,}".replace(",", " "), "респондентов"),
        (f"{len(tracks):,}".replace(",", " "), "треков в каталоге"),
        (f"{users['rec_rating'].mean():.2f}/5", "оценка рекомендаций"),
        (f"{(users['plan'] == 'Free').mean() * 100:.0f}%", "на бесплатном тарифе"),
    ]

    gender_rows = "".join(
        f"<tr><td>{g}</td>"
        + "".join(f"<td>{share_gender.loc[g, c]:.1f}%</td>" for c in share_gender.columns)
        + "</tr>"
        for g in share_gender.index[:5]
    )

    rows_gender = ""
    for g in GENDER_ORDER:
        top = share_gender[g].idxmax()
        rows_gender += (f"<tr><td>{GENDER_RU[g]}</td><td><b>{top}</b></td>"
                        f"<td>{share_gender.loc[top, g]:.1f}%</td></tr>")

    rows_age = ""
    for a in share_age.index:
        top = share_age.loc[a].idxmax()
        rows_age += (f"<tr><td>{a}</td><td><b>{top}</b></td>"
                     f"<td>{share_age.loc[a, top]:.1f}%</td></tr>")

    html = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>Spotify: топ жанров и демография</title>
<style>
  :root {{ --green:#1DB954; --dark:#1d1d1f; --grey:#6e6e73; --line:rgba(0,0,0,.09); }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; padding:48px 24px 96px;
         font-family:-apple-system,BlinkMacSystemFont,"SF Pro Display",
           "SF Pro Text","Helvetica Neue","Segoe UI",Arial,sans-serif;
         background:#fff; color:var(--dark); line-height:1.5;
         -webkit-font-smoothing:antialiased; }}
  .wrap {{ max-width:1180px; margin:0 auto; }}
  h1 {{ font-size:clamp(32px,4vw,52px); margin:0 0 10px; letter-spacing:-.04em;
        line-height:1.05; font-weight:700; }}
  .sub {{ color:var(--grey); font-size:17px; margin-bottom:36px; max-width:760px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px;
           margin:24px 0 44px; }}
  .kpi {{ background:#f5f5f7; border-radius:20px; padding:20px 22px;
          transition:transform .3s cubic-bezier(.22,.61,.36,1), box-shadow .3s; }}
  .kpi:hover {{ transform:translateY(-3px); box-shadow:0 18px 40px rgba(0,0,0,.07); }}
  .kpi b {{ display:block; font-size:30px; line-height:1.1; letter-spacing:-.03em; }}
  .kpi span {{ color:var(--grey); font-size:13px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:26px;
           padding:30px 32px 20px; margin-bottom:28px; }}
  .card h2 {{ font-size:clamp(22px,2.4vw,30px); letter-spacing:-.03em;
              margin:0 0 6px; font-weight:700; }}
  .card p {{ color:var(--grey); margin:0 0 18px; font-size:15px; max-width:820px; }}
  img {{ width:100%; height:auto; display:block; border-radius:14px; background:#f5f5f7; }}
  table {{ border-collapse:collapse; width:100%; margin-top:16px; font-size:14.5px;
           border-radius:14px; overflow:hidden; }}
  th, td {{ text-align:left; padding:10px 12px; border-bottom:1px solid #efefea; }}
  th {{ background:#f5f5f7; font-size:12px; text-transform:uppercase;
        letter-spacing:.05em; color:#555; font-weight:600; }}
  td:first-child {{ font-weight:600; }}
  .note {{ background:#e9f9ef; border-left:4px solid var(--green); padding:16px 20px;
           border-radius:14px; font-size:14.5px; margin:20px 0 4px; }}
  .grid2 {{ display:grid; grid-template-columns:1fr 1fr; gap:24px; }}
  @media (max-width:900px) {{ .kpis {{ grid-template-columns:repeat(2,1fr); }}
                              .grid2 {{ grid-template-columns:1fr; }} }}
</style></head>
<body><div class="wrap">
  <h1>SoundScout: кто что слушает</h1>
  <div class="sub">Опрос {len(users):,} слушателей + каталог {len(tracks):,} треков.
       Дата: {pd.Timestamp.today():%d.%m.%Y}</div>
  <div class="kpis">
    {''.join(f'<div class="kpi"><b>{v}</b><span>{l}</span></div>' for v, l in kpi)}
  </div>

  <div class="card">
    <h2>1. Топ-10 жанров</h2>
    <p>Сколько респондентов выбрали жанр любимым. Серым — ответы
       «Trending (random)» и «All», они не являются жанром (1 345 анкет).
       Проценты — от 27 598 ответов с конкретным жанром.</p>
    <img src="data:image/png;base64,{_b64(p_top)}">
  </div>

  <div class="card">
    <h2>2. Жанры по полу</h2>
    <p>Доля жанра внутри каждой гендерной группы. Если бы пол не влиял,
       три столбика у каждого жанра были бы одинаковой высоты.</p>
    <img src="data:image/png;base64,{_b64(p_gender)}">
    <div class="grid2">
      <table><tr><th>Пол</th><th>Топ-жанр</th><th>Доля</th></tr>{rows_gender}</table>
      <table><tr><th>Жанр</th>{''.join(f'<th>{GENDER_RU[g]}</th>' for g in share_gender.columns)}</tr>{gender_rows}</table>
    </div>
    <div class="note"><b>Вывод:</b> у женщин и мужчин лидирует <b>Melody</b>
      (21.9% и 20.2%), у группы «Другое» — <b>Rap</b> (17.4%). Различия есть,
      но они небольшие: Cramér's V = 0.107 (слабая связь).</div>
  </div>

  <div class="card">
    <h2>3. Жанры по возрасту</h2>
    <p>Состав предпочтений внутри каждой возрастной группы (100% = все ответы группы).</p>
    <img src="data:image/png;base64,{_b64(p_age)}">
    <table><tr><th>Возраст</th><th>Топ-жанр</th><th>Доля</th></tr>{rows_age}</table>
    <div class="note"><b>Вывод:</b> <b>Melody</b> — первый жанр во всех группах.
      Дети 6–12 чаще выбирают Classical (23.1%), а 35–60 — Jazz (14.7%).
      Связь слабая: Cramér's V = 0.100.</div>
  </div>

  <div class="card">
    <h2>4. Жанры в каталоге треков</h2>
    <p>Средняя популярность (0–100) по плейлист-жанрам — независимый датасет.</p>
    <img src="data:image/png;base64,{_b64(p_track)}">
    <div class="note"><b>Вывод:</b> pop популярнее всех (45.9), edm — самый низкий
      (30.7). Различия значимы (ANOVA p ≈ 1e-270).</div>
  </div>

  <div class="card">
    <h2>5. Что с этим делать</h2>
    <p>Три практических вывода из данных.</p>
    <ul style="font-size:15.5px; line-height:1.75">
      <li><b>Широкие сегменты</b> — Melody, Classical, Rap, Pop: 71% всех ответов.</li>
      <li><b>Демография плохо предсказывает вкус</b>: ML-модель по анкете даёт
          20.3% против baseline 20.1% — рекомендации строить по поведению.</li>
      <li><b>Звучание жанр выдаёт</b> (56% accuracy vs 19% baseline), но хит —
          нет: аудио-признаки объясняют лишь 19% популярности.</li>
    </ul>
  </div>

  {extra}

  <div class="sub">Полные данные: reports/insights.md · reports/tables/ ·
    reports/model_metrics.json · интерактивный дашборд: http://localhost:8501</div>
</div></body></html>"""

    (REPORTS / "report.html").write_text(html, encoding="utf-8")
    print(f"  report -> {REPORTS / 'report.html'}")


def main() -> None:
    ensure_dirs()
    users = pd.read_csv(CLEAN_USERS, low_memory=False)
    tracks = pd.read_csv(CLEAN_TRACKS, low_memory=False)

    gdf, p_top = top_genres(users)
    share_gender, p_gender = by_gender(users)
    share_age, p_age = by_age(users)
    tstats, p_track = track_genres(tracks)

    gdf.to_csv(REPORTS / "tables" / "40_top10_genres.csv", index=False, encoding="utf-8")
    share_gender.to_csv(REPORTS / "tables" / "41_genres_by_gender_share.csv",
                        encoding="utf-8")
    share_age.to_csv(REPORTS / "tables" / "42_genres_by_age_share.csv",
                     encoding="utf-8")
    tstats.to_csv(REPORTS / "tables" / "43_track_genres.csv", encoding="utf-8")

    build_html(users, tracks, gdf, share_gender, share_age, tstats,
               p_top, p_gender, p_age, p_track,
               product_cards() + hypotheses_cards())
    print("done")


if __name__ == "__main__":
    main()
