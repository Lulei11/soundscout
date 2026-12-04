"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"
RAW_DIR = DATA / "raw"
EXTERNAL_DIR = RAW_DIR / "external"
CLEAN_DIR = DATA / "clean"

RAW_USERS = RAW_DIR / "spotify_user_research.xlsx"
RAW_TRACKS = RAW_DIR / "spotify_songs.csv"

CLEAN_USERS = CLEAN_DIR / "clean_users.csv"
CLEAN_TRACKS = CLEAN_DIR / "clean_tracks.csv"

REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
FIGURES = REPORTS / "figures"
MODELS = ROOT / "models"
METRICS_FILE = REPORTS / "model_metrics.json"

RANDOM_STATE = 42

AGE_ORDER = ["6~12", "12~20", "20~35", "35~60", "60+"]
AGE_MID = {"6~12": 9.0, "12~20": 16.0, "20~35": 27.5, "35~60": 47.5, "60+": 68.0}
AGE_LABELS_RU = {
    "6~12": "6–12",
    "12~20": "12–20",
    "20~35": "20–35",
    "35~60": "35–60",
    "60+": "60+",
}

FREQ_ORDER = ["Never", "Rarely", "Once a week", "Several times a week", "Daily"]
FREQ_ORDER_FULL = FREQ_ORDER + ["Context only"]

USAGE_ORDER = [
    "Less than 6 months",
    "6 months to 1 year",
    "1 year to 2 years",
    "More than 2 years",
]

GENDER_ORDER = ["Female", "Male", "Others"]

GENRE_ORDER = [
    "Melody",
    "Rap",
    "Pop",
    "Classical",
    "Rock",
    "Jazz",
    "K-Pop",
    "Electronic/Dance",
    "Old Songs",
    "All",
    "Trending (random)",
]

# Genres that are real musical genres (used as ML labels)
ML_GENRES = ["Melody", "Rap", "Pop", "Classical", "Rock", "Jazz", "K-Pop", "Electronic/Dance", "Old Songs"]

MOOD_ORDER = [
    "Relaxation and stress relief",
    "Sadness or melancholy",
    "Social gatherings or parties",
    "Uplifting and motivational",
]

MOOD_LABELS_RU = {
    "Relaxation and stress relief": "Расслабление / снятие стресса",
    "Sadness or melancholy": "Грусть / меланхолия",
    "Social gatherings or parties": "Вечеринки / компании",
    "Uplifting and motivational": "Подъём / мотивация",
}

PLAN_ORDER = ["Free", "Student", "Individual", "Family", "Premium"]

TRACK_GENRES = ["pop", "rap", "rock", "latin", "r&b", "edm"]

AUDIO_FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_min",
]


def ensure_dirs() -> None:
    for path in (CLEAN_DIR, TABLES, FIGURES, MODELS):
        path.mkdir(parents=True, exist_ok=True)
