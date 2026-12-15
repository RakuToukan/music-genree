"""Tempo, loudness (gain), and duration from the public Deezer API, without downloading audio.

Deezer needs no API key. It has no danceability, energy, valence, etc., so these three values only
feed the 3-feature fallback model.
"""
import requests
from rapidfuzz import fuzz

from .matching import artist_matches, normalize

BASE_URL = "https://api.deezer.com"
TIMEOUT = 10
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
        if wanted_artist and not artist_matches(artist, track["artist"]["name"]):
            continue
        score = fuzz.token_set_ratio(wanted_song, normalize(track["title"]))  # ignores "(feat. ...)"
        if score > best_score:
            best, best_score = track, score
    return best


def _get(path, params=None):
    try:
        response = requests.get(BASE_URL + path, params=params, timeout=TIMEOUT)
    except requests.Timeout:  # one retry: Deezer occasionally stalls
        response = requests.get(BASE_URL + path, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    data = response.json()
    if isinstance(data, dict) and "error" in data:  # Deezer returns errors (e.g. quota) with HTTP 200
        raise RuntimeError(data["error"].get("message", "Deezer error"))
    return data


def find_artist_audio(artist, top=5):
    """Average tempo, loudness, and duration of the artist's top tracks on Deezer, or None."""
    wanted = normalize(artist or "")
    if len(wanted) < 3:
        return None
    candidates = _get("/search/artist", {"q": artist, "limit": 5}).get("data", [])
    match = next((a for a in candidates if fuzz.ratio(wanted, normalize(a["name"])) >= ARTIST_THRESHOLD),
                 None)
    if match is None:
        return None
    tracks = _get(f"/artist/{match['id']}/top", {"limit": top}).get("data", [])
    if not tracks:  # small artists often have no "top" list; fall back to any of their tracks
        tracks = [t for t in _get("/search", {"q": f'artist:"{match["name"]}"', "limit": 15}).get("data", [])
                  if t["artist"]["id"] == match["id"]]
    values = []
    for track in tracks[: top * 2]:
        if len(values) >= top:
            break
        detail = _get(f"/track/{track['id']}")
        if detail.get("bpm") and detail.get("gain") is not None and detail.get("duration"):
            values.append((float(detail["bpm"]), float(detail["gain"]), float(detail["duration"]) * 1000))
    if not values:
        return None
    tempo, gain, duration = (sum(v[i] for v in values) / len(values) for i in range(3))
    return {
        "track_name": f"Profil artis ({len(values)} lagu teratas Deezer)",
        "artists": match["name"],
        "tempo": tempo,
        "loudness": gain,
        "duration_ms": duration,
    }
