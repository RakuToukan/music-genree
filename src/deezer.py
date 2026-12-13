"""Tempo, loudness (gain), and duration from the public Deezer API, without downloading audio.

Deezer needs no API key. It has no danceability, energy, valence, etc., so these three values only
feed the 3-feature fallback model.
"""
import requests
from rapidfuzz import fuzz

from .matching import normalize

BASE_URL = "https://api.deezer.com"
TIMEOUT = 15
TITLE_THRESHOLD = 80
ARTIST_THRESHOLD = 85


def find_track_audio(artist, song):
    """Return {"tempo", "loudness", "duration_ms", "track_name", "artists"} or None."""
    if not song:
        return None
    track = _search(f'artist:"{artist}" track:"{song}"', artist, song) if artist else None
    if track is None:
        track = _search(f"{artist} {song}".strip(), artist, song)
    if track is None:
        return None
    detail = _get(f"/track/{track['id']}")
    tempo, gain, duration = detail.get("bpm"), detail.get("gain"), detail.get("duration")
    if not tempo or gain is None or not duration:  # Deezer reports bpm 0 when it is unknown
        return None
    return {
        "track_name": detail.get("title", track["title"]),
        "artists": detail.get("artist", {}).get("name", ""),
        "tempo": float(tempo),
        "loudness": float(gain),
        "duration_ms": float(duration) * 1000,
    }


def _search(query, artist, song):
    results = _get("/search", {"q": query, "limit": 15}).get("data", [])
    wanted_artist, wanted_song = normalize(artist or ""), normalize(song)
    best, best_score = None, TITLE_THRESHOLD - 1
    for track in results:
        if wanted_artist and fuzz.partial_ratio(wanted_artist, normalize(track["artist"]["name"])) < ARTIST_THRESHOLD:
            continue
        score = fuzz.token_set_ratio(wanted_song, normalize(track["title"]))  # ignores "(feat. ...)"
        if score > best_score:
            best, best_score = track, score
    return best


def _get(path, params=None):
    response = requests.get(BASE_URL + path, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    data = response.json()
    if isinstance(data, dict) and "error" in data:  # Deezer returns errors (e.g. quota) with HTTP 200
        raise RuntimeError(data["error"].get("message", "Deezer error"))
    return data
