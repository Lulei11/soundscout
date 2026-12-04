"""Pydantic request schemas for the SoundScout API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class GenreRequest(BaseModel):
    age_group: str = "20~35"
    gender: str = "Female"
    plan: str = "Free"
    usage_period: str = "1 year to 2 years"
    content_pref: str = "Music"
    mood_primary: str = "Relaxation and stress relief"
    listening_freq: str = "Daily"
    discovery_method: str = "Recommendations"
    podcast_freq: str = "Rarely"
    device_primary: str = "Smartphone"
    time_slot: str = "Evening"
    rec_rating: float = Field(3, ge=1, le=5)


class TrackRequest(BaseModel):
    danceability: float = Field(0.65, ge=0, le=1)
    energy: float = Field(0.70, ge=0, le=1)
    loudness: float = Field(-6.0, ge=-60, le=5)
    speechiness: float = Field(0.07, ge=0, le=1)
    acousticness: float = Field(0.15, ge=0, le=1)
    instrumentalness: float = Field(0.02, ge=0, le=1)
    liveness: float = Field(0.18, ge=0, le=1)
    valence: float = Field(0.50, ge=0, le=1)
    tempo: float = Field(120.0, ge=40, le=250)
    duration_min: float = Field(3.6, ge=0.3, le=15)
    key: int = Field(5, ge=0, le=11)
    mode: int = Field(1, ge=0, le=1)
    release_year: int = Field(2019, ge=1900, le=2030)
    playlist_genre: str = "pop"


class ARRequest(TrackRequest):
    pass


class CampaignRequest(BaseModel):
    ages: list[str] = []
    genders: list[str] = ["Female", "Male", "Others"]
    genre: str | None = None
