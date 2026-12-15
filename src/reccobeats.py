"""Look up Spotify-style audio features for songs that are not in the dataset (ReccoBeats API).

ReccoBeats needs no API key. Its search only works on the song title, so results are filtered by
artist name here.
"""
import threading
import time

import requests
from rapidfuzz import fuzz

from .matching import artist_matches, normalize

BASE_URL = "https://api.reccobeats.com/v1"
TIMEOUT = 10
MAX_ATTEMPTS = 5
MAX_CONCURRENT = 2
_slots = threading.Semaphore(MAX_CONCURRENT)
TITLE_THRESHOLD = 80
FEATURES = ["danceability", "energy", "speechiness", "acousticness", "instrumentalness",
            "liveness", "valence", "loudness", "tempo"]


def find_track_features(artist, song):
    """Return a dict with the matched track and its features, or None if no track matches."""
    if not artist or not song:
        return None
    tracks = _get("/track/search", {"searchText": song, "size": 50}).get("content", [])
    track = _best_match(tracks, artist, song)
    if track is None:
        return None
    features = _get(f"/track/{track['id']}/audio-features", {})
    if any(features.get(f) is None for f in FEATURES):
        return None
    return {
        "track_name": track["trackTitle"],
        "artists": ", ".join(a["name"] for a in track["artists"]),
        "duration_ms": track.get("durationMs"),
        "spotify_url": track.get("href"),
        **{f: features[f] for f in FEATURES},
    }


def _best_match(tracks, artist, song):
    wanted_artist, wanted_song = normalize(artist), normalize(song)
    best, best_score = None, TITLE_THRESHOLD - 1
    for track in tracks:
        if not any(artist_matches(artist, a["name"]) for a in track.get("artists", [])):
            continue
        score = fuzz.token_set_ratio(wanted_song, normalize(track["trackTitle"]))  # ignores "(feat. ...)"
        if score > best_score:
            best, best_score = track, score
    return best


def _get(path, params):
    # ReccoBeats rate-limits bursts, so at most MAX_CONCURRENT requests run at once and a 429 is
    # retried after the server's Retry-After delay.
    response = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            with _slots:
                response = requests.get(BASE_URL + path, params=params, timeout=TIMEOUT)
        except requests.Timeout:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            continue
        if response.status_code == 429:
            time.sleep(min(float(response.headers.get("Retry-After") or 1 + attempt), 10))
            continue
        if response.status_code == 404:
            return {}
        response.raise_for_status()
        return response.json()
    response.raise_for_status()
    return {}
