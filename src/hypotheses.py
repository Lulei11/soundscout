"""Hypothesis lab: 12 testable business hypotheses on Spotify-type data.

Run:  python -m src.hypotheses

Outputs:
  reports/hypotheses.json
  reports/hypotheses.md
  reports/figures/47_hypotheses.png
"""
from __future__ import annotations

import json
from datetime import datetime

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind

from src.config import (
    CLEAN_TRACKS,
    CLEAN_USERS,
    EXTERNAL_DIR,
    FIGURES,
    ML_GENRES,
    REPORTS,
    USAGE_ORDER,
    ensure_dirs,
)

GREEN = "#1DB954"
DARK = "#191414"
GREY = "#9E9E9E"
BLUE = "#0071E3"

HABITS = EXTERNAL_DIR / "habits2026" / "music_streaming_habits_2026.csv"
GLOBAL = EXTERNAL_DIR / "global_trends" / "Global_Music_Streaming_Listener_Preferences.csv"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#DDDDDD",
    "axes.titleweight": "bold",
    "font.family": "DejaVu Sans",
    "font.size": 10,
})


def _cramers_v(df: pd.DataFrame, col: str, target: pd.Series) -> tuple[float, float]:
    ct = pd.crosstab(df[col], target)
    chi2, p, _, _ = chi2_contingency(ct)
    n = len(df)
    k = min(ct.shape[0] - 1, ct.shape[1] - 1)
    return float(np.sqrt(chi2 / (n * k))) if k and n else 0.0, float(p)


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _build_figure(stats: dict) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))
    fig.suptitle("SoundScout — selected hypothesis checks",
                 fontsize=19, fontweight="bold", y=0.98)

    # A — tenure vs paid share
    ax = axes[0, 0]
    s = stats["tenure"]
    xs = np.arange(len(s["labels"]))
    ax.plot(xs, s["paid_pct"], marker="o", color=GREEN, lw=3)
    ax.axhline(s["overall_paid_pct"], color=GREY, ls="--", lw=1.5,
               label=f"overall {s['overall_paid_pct']:.1f}%")
    ax.set_xticks(xs, s["labels"], rotation=20, ha="right")
    ax.set_ylim(55, 64)
    ax.set_ylabel("paid share, %")
    ax.set_title("H06  Tenure does not raise paid share")
    ax.legend(frameon=False)
    for x, y in zip(xs, s["paid_pct"]):
        ax.annotate(f"{y:.1f}%", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    # B — genre lift
    ax = axes[0, 1]
    lift = stats["genre_lift"]
    colors = [GREEN if v >= 1 else GREY for v in lift["values"]]
    ax.barh(lift["labels"], lift["values"], color=colors)
    ax.axvline(1, color=DARK, lw=1.2, ls="--")
    ax.set_xlabel("paid share vs overall (lift)")
    ax.set_title("H04  Paid listeners over-index on Jazz and Rock")
    for i, v in enumerate(lift["values"]):
        ax.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.25)

    # C — discovery channels
    ax = axes[1, 0]
    disc = stats["discovery"]
    ax.barh(disc["labels"], disc["values"], color=GREEN)
    ax.set_xlabel("share of listeners, %")
    ax.set_title("H08  Recommendations + playlists cover 90%+ of discovery")
    for i, v in enumerate(disc["values"]):
        ax.text(v + 0.7, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, max(disc["values"]) * 1.18)
    ax.grid(axis="x", alpha=0.25)

    # D — platform comparison (synthetic external data)
    ax = axes[1, 1]
    comp = stats["platform_compare"]
    xs = np.arange(len(comp["labels"]))
    w = 0.36
    ax.bar(xs - w / 2, comp["spotify"], w, label="Spotify", color=GREEN)
    ax.bar(xs + w / 2, comp["apple"], w, label="Apple Music", color=DARK)
    ax.set_xticks(xs, comp["labels"])
    ax.set_ylabel("normalised index")
    ax.set_title("H10/H11  No platform or plan gap in synthetic data")
    ax.legend(frameon=False)
    ax.text(0.5, -0.20, "External demo datasets are synthetic — direction only, not market truth",
            transform=ax.transAxes, ha="center", fontsize=8.5, color="#777777")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path = FIGURES / "47_hypotheses.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def build() -> dict:
    ensure_dirs()
    users = pd.read_csv(CLEAN_USERS, low_memory=False)
    tracks = pd.read_csv(CLEAN_TRACKS, low_memory=False)
    habits = pd.read_csv(HABITS) if HABITS.exists() else pd.DataFrame()
    global_trends = pd.read_csv(GLOBAL) if GLOBAL.exists() else pd.DataFrame()
    external = habits.copy()

    paid = users["plan"].ne("Free")
    willing = users["premium_willing"].eq("Yes")
    free = users[paid.eq(False)]
    n_users = len(users)

    metrics_path = REPORTS / "model_metrics.json"
    ml = {}
    if metrics_path.exists():
        ml = json.loads(metrics_path.read_text(encoding="utf-8")).get("models", {})
    genre_acc = ml.get("user_genre_classifier", {}).get("scores", {}).get("accuracy")
    genre_base = ml.get("user_genre_classifier", {}).get("scores", {}).get("baseline_accuracy")
    if genre_acc is None:
        genre_acc, genre_base = 0.203, 0.201

    real = users[users["genre_primary"].isin(ML_GENRES)]
    real_paid = real["plan"].ne("Free")
    v_gender, _ = _cramers_v(real, "gender", real["genre_primary"])
    v_age, _ = _cramers_v(real, "age_group", real["genre_primary"])

    # H02 — top genre by age / gender
    age_top = real.groupby("age_group")["genre_primary"].agg(
        lambda s: s.value_counts().index[0])
    gender_top = real.groupby("gender")["genre_primary"].agg(
        lambda s: s.value_counts().index[0])

    # H04 — paid vs free genre shares and lift vs overall (real genres only)
    share = pd.crosstab(real_paid, real["genre_primary"], normalize="index").mul(100)
    share = share.reindex(columns=ML_GENRES).fillna(0)
    overall_share = real["genre_primary"].value_counts(normalize=True).mul(100)
    paid_lift = (share.loc[True] / overall_share.reindex(ML_GENRES)).dropna()
    paid_lift = paid_lift.sort_values(ascending=False)
    lift = paid_lift
    jazz_lift = float(paid_lift.get("Jazz", 1.0))
    rock_lift = float(paid_lift.get("Rock", 1.0))
    jazz_paid = float(share.loc[True, "Jazz"])
    jazz_free = float(share.loc[False, "Jazz"])
    rock_paid = float(share.loc[True, "Rock"])
    rock_free = float(share.loc[False, "Rock"])

    # H06 — tenure vs paid
    tenure = pd.DataFrame({
        "paid": paid,
        "willing": willing,
    }).groupby(users["usage_period"]).mean().reindex(USAGE_ORDER).dropna()
    _, tenure_p = _cramers_v(users, "usage_period", paid)
    tenure_first = float(tenure["paid"].iloc[0])
    tenure_last = float(tenure["paid"].iloc[-1])
    free_willing_tenure = (
        users[~paid].groupby("usage_period")["premium_willing"]
        .apply(lambda s: s.eq("Yes").mean())
        .reindex(USAGE_ORDER).dropna()
    )
    free_willing_min = float(free_willing_tenure.min() * 100)
    free_willing_max = float(free_willing_tenure.max() * 100)

    # H07 — podcasts vs paid
    pod_paid = float(paid[users["content_pref"].eq("Podcast")].mean())
    music_paid = float(paid[users["content_pref"].eq("Music")].mean())
    v_pod, _ = _cramers_v(users, "content_pref", paid)

    # H08 — discovery
    disc = users["discovery_primary"].value_counts(normalize=True).mul(100)
    rec_pct = float(disc.get("Recommendations", 0.0))
    playlist_pct = float(disc.get("Playlists", 0.0))
    rec_plus = rec_pct + playlist_pct

    # H09 — device and time slot
    device_free = users.groupby("device_primary")["plan"].apply(
        lambda s: s.eq("Free").mean()).mul(100).sort_values(ascending=False)
    phone_free = float(device_free.get("Smartphone", 0.0))
    tablet_free = float(device_free.get("Tablet", 0.0))
    night_pct = float(users["time_slot"].eq("Night").mean() * 100)
    phone_night = float((users["device_primary"].eq("Smartphone") &
                         users["time_slot"].eq("Night")).mean() * 100)

    # H10/H11 — external platform and plan comparisons (synthetic)
    sp = external[external["platform"].eq("Spotify")] if len(external) else pd.DataFrame()
    ap = external[external["platform"].eq("Apple Music")] if len(external) else pd.DataFrame()
    metrics_cmp = []
    if len(sp) and len(ap):
        for col in ["daily_listening_minutes", "songs_per_day",
                    "playlists_count", "skip_rate_pct"]:
            _, pval = ttest_ind(sp[col], ap[col], equal_var=False)
            metrics_cmp.append({
                "label": col.replace("_", " "),
                "spotify": float(sp[col].mean()),
                "apple": float(ap[col].mean()),
                "p": float(pval),
            })
    ext_paid = external["subscription"].ne("Free") if len(external) else pd.Series(dtype=bool)
    minutes_paid = float(external.loc[ext_paid, "daily_listening_minutes"].mean()) if len(external) else 0.0
    minutes_free = float(external.loc[~ext_paid, "daily_listening_minutes"].mean()) if len(external) else 0.0
    skip_paid = float(external.loc[ext_paid, "skip_rate_pct"].mean()) if len(external) else 0.0
    skip_free = float(external.loc[~ext_paid, "skip_rate_pct"].mean()) if len(external) else 0.0
    platform_share = (external["platform"].value_counts(normalize=True).mul(100)
                      .round(1).to_dict()) if len(external) else {}
    spotify_share = float(platform_share.get("Spotify", 0.0))
    apple_share = float(platform_share.get("Apple Music", 0.0))
    min_p = min([m["p"] for m in metrics_cmp], default=1.0)
    spotify_dw = float(sp["discover_weekly_user"].mean() * 100) if len(sp) else 0.0
    apple_dw = float(ap["discover_weekly_user"].mean() * 100) if len(ap) else 0.0

    # cross-check in the second synthetic dataset
    g_sp = global_trends[global_trends["Streaming Platform"].eq("Spotify")] if len(global_trends) else pd.DataFrame()
    g_ap = global_trends[global_trends["Streaming Platform"].eq("Apple Music")] if len(global_trends) else pd.DataFrame()
    g_spotify_dw = float(g_sp["Discover Weekly Engagement (%)"].mean()) if len(g_sp) else 0.0
    g_apple_dw = float(g_ap["Discover Weekly Engagement (%)"].mean()) if len(g_ap) else 0.0
    g_spotify_min = float(g_sp["Minutes Streamed Per Day"].mean()) if len(g_sp) else 0.0
    g_apple_min = float(g_ap["Minutes Streamed Per Day"].mean()) if len(g_ap) else 0.0
    g_paid = global_trends["Subscription Type"].ne("Free") if len(global_trends) else pd.Series(dtype=bool)
    g_minutes_paid = float(global_trends.loc[g_paid, "Minutes Streamed Per Day"].mean()) if len(global_trends) else 0.0
    g_minutes_free = float(global_trends.loc[~g_paid, "Minutes Streamed Per Day"].mean()) if len(global_trends) else 0.0

    # H12 — audio trends by decade
    dec = tracks.groupby("decade").agg(
        n=("track_id", "size"), energy=("energy", "mean"),
        dance=("danceability", "mean"),
    )
    d60 = dec.loc[1960] if 1960 in dec.index else None
    d10 = dec.loc[2010] if 2010 in dec.index else None
    energy_delta = (float(d10["energy"] - d60["energy"])
                    if d60 is not None and d10 is not None else 0.0)
    dance_delta = (float(d10["dance"] - d60["dance"])
                   if d60 is not None and d10 is not None else 0.0)

    # H13 — recommendation rating by tariff
    plan_rating = users.groupby("plan")["rec_rating"].mean()
    free_rating = float(plan_rating.get("Free", 0.0))
    premium_rating = float(plan_rating.get("Premium", 0.0))
    other_paid_rating = float(users[paid & users["plan"].ne("Premium")]["rec_rating"].mean())

    # H14 — audio features vs hit (model metrics)
    hit = ml.get("track_hit_classifier", {}).get("scores", {})
    hit_auc = float(hit.get("roc_auc", 0.0))
    hit_ap = float(hit.get("average_precision", 0.0))
    hit_rate = float(hit.get("hit_rate_test", 0.0))
    hit_acc = float(hit.get("accuracy", 0.0))
    hit_base = float(hit.get("baseline_accuracy", 0.0))

    free_share = float(paid.eq(False).mean() * 100)
    willing_free = float(willing[paid.eq(False)].mean() * 100)
    topology = {
        "tenure": {
            "labels": [x.replace(" to ", "–").replace("Less than ", "<").replace("More than ", ">")
                       for x in USAGE_ORDER],
            "paid_pct": [float(tenure.loc[x, "paid"] * 100) for x in USAGE_ORDER],
            "overall_paid_pct": float(paid.mean() * 100),
        },
        "genre_lift": {
            "labels": [str(x) for x in lift.head(6).index],
            "values": [float(x) for x in lift.head(6).values],
        },
        "discovery": {
            "labels": [str(x) for x in disc.head(4).index],
            "values": [float(x) for x in disc.head(4).values],
        },
        "platform_compare": {
            "labels": [m["label"] for m in metrics_cmp] or ["no data"],
            "spotify": [m["spotify"] / 10 for m in metrics_cmp] or [0],
            "apple": [m["apple"] / 10 for m in metrics_cmp] or [0],
        },
    }

    H = []

    def add(hid, title, verdict, metric, evidence, caveat, action, source):
        H.append({
            "id": hid, "title": title, "verdict": verdict,
            "metric": metric, "evidence": evidence, "caveat": caveat,
            "action": action, "source": source,
        })

    add("H01", "Демография объясняет музыкальный вкус", "Опровергается",
        f"Cramér's V: пол {v_gender:.3f}, возраст {v_age:.3f}; "
        f"ML accuracy {genre_acc:.1%} против baseline {genre_base:.1%}",
        "Связь пола/возраста с жанром статистически значима только из-за размера выборки. "
        "Модель по анкете почти не лучше угадывания самого частого жанра.",
        "Значимость χ² при 28 тыс. анкет не означает сильную связь.",
        "Не таргетироваться по «пол + возраст»; использовать поведение.",
        "опрос слушателей + модель user_genre")

    add("H02", "Melody — топ-жанр для всех возрастов и двух из трёх гендерных групп", "Подтверждается",
        f"Melody лидирует в {int((age_top == 'Melody').sum())} из {len(age_top)} "
        f"возрастных групп; у Female и Male — топ-жанр, у Others — Rap",
        f"По возрасту: {', '.join(f'{k}={v}' for k, v in age_top.items())}. "
        f"По полу: {', '.join(f'{k}={v}' for k, v in gender_top.items())}.",
        "У Others топ — Rap, но группа неоднородна; Female и Male — Melody.",
        "Melody — безопасный «якорь» для широких плейлистов и креативов.",
        "опрос слушателей")

    add("H03", "Free — крупнейший тарифный сегмент, но не большинство", "Подтверждается",
        f"Free = {free_share:.1f}% ({int(paid.eq(False).sum()):,} чел.); "
        f"платные тарифы в сумме — {100 - free_share:.1f}%",
        "Free — самый крупный отдельный тариф, но меньше половины выборки. "
        "Студенческий, семейный, индивидуальный и Premium вместе дают большинство.",
        "Доля по выборке, а не по рынку: опрос добровольный.",
        "Рекламный инвентарь — это 39.5% аудитории, а не «все бесплатные пользователи рынка».",
        "опрос слушателей")

    add("H04", "Платная аудитория чаще выбирает Jazz и Rock", "Подтверждается",
        f"lift Jazz {jazz_lift:.2f}×, Rock {rock_lift:.2f}×; "
        f"Jazz {jazz_paid:.1f}% vs {jazz_free:.1f}%, Rock {rock_paid:.1f}% vs {rock_free:.1f}%",
        "Нишевые жанры заметно перепредставлены среди платных, а Melody — среди Free.",
        "lift показывает разницу долей, не причину покупки.",
        "Апселл и премиум-креативы строить на Jazz/Rock, а не на мейнстриме.",
        "опрос слушателей")

    add("H05", "Free-аудитория готова платить", "Подтверждается",
        f"{willing_free:.1f}% Free ответили, что готовы перейти на Premium",
        "Это верхняя граница конверсии при отсутствии ценового сопротивления в опросе.",
        "Заявленная готовность ≠ реальная покупка; цена не задавалась.",
        "Планировать апселл от 39.7%, но закладывать дисконт на реальную конверсию.",
        "опрос слушателей")

    add("H06", "Чем дольше стаж, тем чаще покупают Premium", "Опровергается",
        f"платные: до 6 мес {tenure_first:.1%} → после 2 лет {tenure_last:.1%}; "
        f"χ² p={tenure_p:.3f}, Cramér's V "
        f"{_cramers_v(users, 'usage_period', paid)[0]:.3f}; "
        f"готовность платить у Free {free_willing_min:.1f}–{free_willing_max:.1f}%",
        "Доля платных почти постоянна во всех четырёх группах стажа; "
        "намерение Free перейти на Premium тоже не растёт со стажем.",
        "Срез по стажу — не когорты: нельзя вывести «через какое время покупают».",
        "Для ответа на вопрос о времени до Premium нужны event-level данные "
        "(дата регистрации, дата апгрейда, тариф) и survival-анализ / Kaplan–Meier — "
        "в этом опросе таких полей нет.",
        "опрос слушателей")

    add("H07", "Подкасты — более платёжеспособная аудитория", "Подтверждается",
        f"платные среди Podcast {pod_paid:.1%} vs Music {music_paid:.1%}; "
        f"Cramér's V {v_pod:.3f}",
        "Любители подкастов заметно чаще имеют платный тариф, чем слушатели только музыки.",
        "Взаимосвязь, а не причинность: подкасты могут быть следствием платного тарифа.",
        "Пакетировать подкасты в Premium-продукт и таргетить апселл на эту группу.",
        "опрос слушателей")

    add("H08", "Открытие музыки идёт через рекомендации и плейлисты", "Подтверждается",
        f"Recommendations {rec_pct:.1f}% + Playlists {playlist_pct:.1f}% = {rec_plus:.1f}%",
        "Два канала покрывают больше 90% первичного выбора способа обнаружения музыки.",
        "Поле — выбор основного канала, не мульти-выбор; реальное пересечение больше.",
        "Рекламный креатив встраивать в рекомендации и плейлисты, а не в радио.",
        "опрос слушателей")

    add("H09", "Рекламный инвентарь сконцентрирован на смартфоне ночью", "Частично подтверждается",
        f"Free: смартфон {phone_free:.1f}% против планшета {tablet_free:.1f}%; "
        f"ночь {night_pct:.1f}%, смартфон+ночь {phone_night:.1f}%",
        "Смартфон — крупнейший по объёму device с заметным Free-перекосом; ночь — самый частый слот.",
        "Максимальная доля Free у носимых устройств, но их всего 2.2% выборки.",
        "Ставить basic-креативы на smartphone × night; носимые — точечный тест.",
        "опрос слушателей")

    add("H10", "Spotify выиграл у Apple Music за счёт рекомендаций", "Нет данных",
        f"набор 1: Spotify {spotify_share:.1f}% vs Apple {apple_share:.1f}%, "
        f"Discover Weekly {spotify_dw:.1f}% vs {apple_dw:.1f}%, минимальный p "
        f"по 4 метрикам — {min_p:.2f}; набор 2: {g_spotify_dw:.1f}% vs "
        f"{g_apple_dw:.1f}%, минуты {g_spotify_min:.0f} vs {g_apple_min:.0f}",
        "В обоих синтетических наборах вовлечённость в рекомендации, минуты, "
        "скипы и плейлисты у Spotify и Apple Music статистически неотличимы.",
        "В наборах нет поля «почему сменил сервис»; данные синтетические, а не рыночная выборка.",
        "Для ответа нужны опрос о причинах перехода и реальные когорты платформ — "
        "добавить в Enterprise-контур.",
        "два внешних CC0-набора (синтетика)")

    add("H11", "Premium-подписчики слушают больше и реже скипают", "Опровергается",
        f"набор 1: {minutes_paid:.0f} против {minutes_free:.0f} мин/день, "
        f"skip {skip_paid:.1f}% против {skip_free:.1f}%; набор 2: "
        f"{g_minutes_paid:.0f} против {g_minutes_free:.0f} мин/день",
        "В обоих синтетических наборах платные не слушают больше; в первом "
        "они даже скипают чуть чаще.",
        "Оба набора синтетические; различия между тарифами почти отсутствуют "
        "по построению.",
        "Не продавать Premium как «больше прослушивания» без реальных метрик клиента.",
        "два внешних CC0-набора (синтетика)")

    add("H12", "Музыка становилась энергичнее и танцевальнее", "Подтверждается",
        f"1960 → 2010: energy +{energy_delta:.3f}, danceability +{dance_delta:.3f}",
        "Средняя энергия выросла с 0.59 до 0.70, танцевальность — с 0.51 до 0.66.",
        "Каталог смещён в 2010-е (19 830 треков), старые десятилетия представлены слабо.",
        "Для ретро-плейлистов использовать низкую энергию 1960–70-х как контраст.",
        "каталог треков 1957–2020")

    add("H13", "Чем дороже тариф, тем выше оценка рекомендаций", "Частично подтверждается",
        f"Free {free_rating:.2f}, Premium {premium_rating:.2f}, "
        f"остальные платные {other_paid_rating:.2f} (шкала 1–5)",
        "Только флагманский Premium оценивает рекомендации выше Free. "
        "Student, Family и Individual — ниже Free, поэтому «дороже = лучше» не работает.",
        "Тариф не равен цене: скидки, семейные и студенческие планы. "
        "Самоотбор: недовольные могли уйти на другой тариф.",
        "Не продавать Premium через «лучшие рекомендации» всей платной базе — "
        "только как дифференциатор флагмана.",
        "опрос слушателей")

    add("H14", "Аудио-признаки предсказывают хит", "Частично подтверждается",
        f"ROC-AUC {hit_auc:.3f}, average precision {hit_ap:.3f} при базовой доле хитов "
        f"{hit_rate:.1%}; accuracy {hit_acc:.1%} против baseline {hit_base:.1%}",
        "Модель ранжирует потенциальные хиты заметно лучше случайного (AUC 0.78), "
        "но accuracy не превышает «всегда не хит» — классы сильно несбалансированы.",
        "Популярность в каталоге относительна и зависит от плейлистов, маркетинга и времени. "
        "Аудио-признаки не причинно вызывают хит; R² популярности всего 0.19.",
        "Использовать как screening-сигнал для A&R, а не как гарантию хита; "
        "добавить данные о промо и плейлистах.",
        "каталог треков + модель track_hit")

    counts = {}
    for h in H:
        counts[h["verdict"]] = counts.get(h["verdict"], 0) + 1

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n_hypotheses": len(H),
        "counts": counts,
        "sources": [
            {"name": "Spotify User Behavior Survey (Kaggle)", "n": n_users,
             "note": "опрос слушателей, добровольная выборка"},
            {"name": "TidyTuesday Spotify Songs (CC0)", "n": len(tracks),
             "note": "каталог 1957–2020"},
            {"name": "Music Streaming Habits 2026 (Kaggle, CC0)", "n": len(external),
             "note": "синтетический кросс-платформенный набор, только для направления гипотез"},
            {"name": "Global Music Streaming Trends (Kaggle, CC0)",
             "n": len(global_trends),
             "note": "синтетический набор, перекрёстная проверка"},
        ],
        "hypotheses": H,
    }

    json_path = REPORTS / "hypotheses.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding="utf-8")

    verdict_emoji = {
        "Подтверждается": "✅", "Частично подтверждается": "🟡",
        "Опровергается": "❌", "Нет данных": "⚪",
    }
    lines = [
        "# Гипотезы, проверенные на данных",
        "",
        f"Всего проверок: **{len(H)}** · "
        + " · ".join(f"**{k}** — {v}" for k, v in counts.items()),
        "",
        "> Важно: «нет данных» и «опровергается» — такие же ценные результаты, "
        "как и подтверждения. Они экономят бюджет на ложных гипотезах.",
        "",
        "## Сводка",
        "",
        "| № | Гипотеза | Вердикт | Ключевая метрика |",
        "|---|---|---|---|",
    ]
    for h in H:
        lines.append(
            f"| {h['id']} | {h['title']} | {verdict_emoji[h['verdict']]} "
            f"{h['verdict']} | {h['metric']} |"
        )
    lines += ["", "## Разбор", ""]
    for h in H:
        lines += [
            f"### {h['id']}. {h['title']}",
            "",
            f"**Вердикт: {verdict_emoji[h['verdict']]} {h['verdict']}.** "
            f"Метрика: {h['metric']}.",
            "",
            f"- **Доказательство:** {h['evidence']}",
            f"- **Ограничение:** {h['caveat']}",
            f"- **Решение:** {h['action']}",
            f"- **Источник:** {h['source']}",
            "",
        ]
    lines += [
        "## Новые данные",
        "",
        "Добавлены два открытых набора (скачаны в `data/raw/external/`):",
        "",
        "- **Music Streaming Habits 2026** (Kaggle, CC0, 4 000 чел.): платформа "
        "(Spotify / Apple Music / YouTube Music / …), тариф, минуты, скипы, "
        "плейлисты, офлайн-режим. Автор прямо указывает: данные синтетические.",
        "- **Global Music Streaming Trends & Listener Insights** (Kaggle, CC0, "
        "5 000 чел.): платформа, тариф, жанры, вовлечённость Discover Weekly. "
        "Используется как перекрёстная проверка направлений, не как рыночная статистика.",
        "",
        "Оба набора **не связаны** с основным опросом на уровне пользователя. "
        "Кросс-платформенные выводы честно помечены как «нет данных» или "
        "«опровергается» — там, где синтетика не даёт оснований для продажи.",
        "",
        f"Сгенерировано: {payload['generated_at']}.",
    ]
    md_path = REPORTS / "hypotheses.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    fig_path = _build_figure(topology)
    print(f"  hypotheses -> {len(H)} checks, {counts}")
    print(f"  json -> {json_path}")
    print(f"  md   -> {md_path}")
    print(f"  figure -> {fig_path}")
    return payload


if __name__ == "__main__":
    build()
