# Data card — SoundScout

## Источники

| Набор | Файл | Происхождение | Лицензия |
|---|---|---|---|
| Опрос слушателей Spotify | `data/raw/spotify_user_research.xlsx` | Kaggle · Spotify User Behavior Survey | открытые данные, исследовательское использование |
| Каталог треков | `data/raw/spotify_songs.csv` | TidyTuesday · Spotify Songs | CC0 |
| Кросс-платформенные привычки | `data/raw/external/habits2026/music_streaming_habits_2026.csv` | Kaggle · Music Streaming Habits 2026 | CC0, **синтетика** |
| Глобальные тренды стриминга | `data/raw/external/global_trends/Global_Music_Streaming_Listener_Preferences.csv` | Kaggle · Global Music Streaming Trends & Listener Insights | CC0, **синтетика** |

Наборы **независимы**: в опросе нет треков, в каталоге нет респондентов.
Связывать их на уровне пользователя нельзя. Внешние наборы тоже не связаны
с основным опросом — это отдельные синтетические выборки.

## Объём и схема

### Опрос (`clean_users.csv`, 28 546 × 50)

Ключевые поля:

- демография: `age_group`, `age_index`, `age_mid`, `gender`;
- подписка: `plan` (Free / Student / Individual / Family / Premium),
  `premium_willing`, `premium_plan`;
- поведение: `listening_freq`, `time_slot`, `device_primary`, `device_list`,
  `uses_*`, `content_pref`, `podcast_freq`;
- вкус: `genre_primary`, `genre_list`, `genre_*` флаги, `mood_primary`,
  `mood_list`, `mood_*` флаги;
- обнаружение музыки: `discovery_method` / `discovery_primary`,
  `discovery_list`, `disc_*` флаги;
- опыт и оценка: `usage_period`, `usage_index`, `rec_rating`.

Очистка: нормализация 11 «сырых» жанров в 9 реальных + 2 мусорных
(`All`, `Trending (random)`), разбор multi-select (жанры, настроения,
устройства, каналы), канонизация тарифов, разбор частоты на
частоту + контекст, удаление дублей и пустых строк.

### Каталог (`clean_tracks.csv`, 28 352 × 23)

- идентификаторы: `track_id`, `track_name`, `track_artist`, `track_album`;
- жанр: `playlist_genre` (6), `playlist_subgenre`;
- звучание: `danceability`, `energy`, `loudness`, `speechiness`,
  `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`,
  `duration_min`, `key`, `mode`;
- релиз: `release_year` (1957–2020), `decade`;
- цель: `track_popularity` (0–100).

Очистка: уникальность `track_id`, фильтр длительности 0.3–15 мин,
диапазоны признаков, удаление дублей, вычисление `duration_min` и `decade`.

### Внешние синтетические наборы (`data/raw/external/`)

- **Music Streaming Habits 2026**, 4 000 строк: `platform` (Spotify, Apple
  Music, YouTube Music, Amazon Music, SoundCloud, Tidal), `subscription`
  (Free / Premium / Student / Family), `top_genre`, `daily_listening_minutes`,
  `songs_per_day`, `playlists_count`, `skip_rate_pct`,
  `discover_weekly_user`, `uses_offline_mode`, `podcasts_too`.
- **Global Music Streaming Trends & Listener Insights**, 5 000 строк:
  `Streaming Platform`, `Subscription Type`, `Top Genre`,
  `Minutes Streamed Per Day`, `Discover Weekly Engagement (%)`,
  `Repeat Song Rate (%)`, время суток.

Автор первого набора прямо указывает: **«no real user data is included»**.
Второй набор имеет почти равномерные платформы и подписку ~50/50 — это
признак синтетики. Оба используются только как **направление** для гипотез
и перекрёстной проверки, не как рыночная статистика.

Чего в данных **нет**: поля «почему ушёл из Apple Music в Spotify», дат
регистрации/апгрейда и event-level истории. Поэтому время до покупки Premium
и причины перехода платформ помечены как «нет данных», а не оценены
натянутым прокси.

## Покрытие и смещения

- Опрос — **добровольная выборка**, не репрезентативна для всех пользователей
  Spotify. Цены в рупиях → рынок Индии.
- Пол: Female 39.1%, Male 38.2%, Others 22.7% — группа «Others» непропорционально
  велика, трактовать осторожно.
- Возраст: 20–35 — 37.5%, 12–20 — 29.3%, 35–60 — 26.0%, 60+ — 3.6%, 6–12 — 3.5%.
- Free — 39.5% выборки; «готовы платить» — 43.9% (39.7% среди Free).
- В опросе **нет рекламных полей** (показы, клики, CTR). Рекламный модуль
  использует явные прокси: Free-тариф, каналы обнаружения, устройство,
  время, готовность платить.
- Каталог — плейлист-жанры TidyTuesday, а не таксономия Spotify; релизы
  заканчиваются 2020 годом.
- Внешние наборы синтетические: сравнения Spotify / Apple Music и Free /
  Premium в них показывают отсутствие различий, но это свойство генератора,
  а не доказательство про рынок.

## Приватность и этика

- Нет имён, email, телефонов, геолокации — только агрегированные ответы.
- API не принимает PII; логируются только технические поля.
- Малые срезы (< 50 респондентов) не показываются в конструкторе кампаний
  и возвращают 404 в API, чтобы избежать ложной точности.
- Данные не используются для дискриминации или таргетинга реальных людей.

## Воспроизведение

```bash
python -m src.prepare_data   # raw -> clean
python -m src.analysis       # EDA, 29 таблиц, 21 рисунок, insights.md
python -m src.train_models   # 5 моделей + model_metrics.json
python -m src.product_analysis # Free/Premium, реклама, годы, персоны
python -m src.hypotheses    # 14 гипотез + hypotheses.json/md
python -m src.make_report    # report.html
python -m src.landing        # landing.html
```

Контроль качества: `pytest -q` (пайплайн + модели + API).
