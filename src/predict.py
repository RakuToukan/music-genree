"""Collect features from the dataset, ReccoBeats, or Deezer, then predict genres with the saved models."""
from concurrent.futures import ThreadPoolExecutor, as_completed

import joblib
import numpy as np
import pandas as pd

from .matching import title_candidates

# Each genre class is shown with the musical character it stands for, so songs outside the three
# genres still get a sensible label (e.g. a pop song closest to salsa reads as "Ceria / dansa").
CHARACTER = {
    "classical": "Tenang / akustik",
    "grindcore": "Keras / agresif",
    "salsa": "Ceria / dansa",
}
SOURCE_DATASET = "Dataset Spotify"
SOURCE_ONLINE = "ReccoBeats (10 fitur)"
SOURCE_ARTIST = "Profil artis dataset (10 fitur)"
SOURCE_AUDIO_ONLY = "Deezer (3 fitur)"
SOURCE_ARTIST_DEEZER = "Profil artis Deezer (3 fitur)"
SOURCE_PLAYLIST = "Perkiraan dari playlist"
SOURCE_ESTIMATE = "Perkiraan kasar (durasi)"

# Sources that only provide tempo, loudness, and duration, so they use the 3-feature model.
THREE_FEATURE_SOURCES = {SOURCE_AUDIO_ONLY, SOURCE_ARTIST_DEEZER, SOURCE_ESTIMATE}
# Sources that describe the song only indirectly; the app flags them as estimates.
ESTIMATE_SOURCES = {SOURCE_ARTIST, SOURCE_ARTIST_DEEZER, SOURCE_PLAYLIST, SOURCE_ESTIMATE}

FEATURES = ["danceability", "energy", "speechiness", "acousticness", "instrumentalness",
            "liveness", "valence", "loudness", "tempo"]
AUDIO_FEATURES = ["loudness", "tempo"]
MAX_WORKERS = 6


def load_bundle(path):
    return joblib.load(path)


def build_feature_table(videos, matcher, lookup_online=None, lookup_audio=None,
                        lookup_artist_audio=None, on_progress=None):
    """Return (table with one row per video, list of (video, reason) that could not be processed).

    Every video gets a row. Sources, from most to least exact (no audio is downloaded):
    1. Dataset: the song's 10 Spotify features.
    2. ReccoBeats (lookup_online): the song's 10 features.
    3. Artist profile from the dataset: mean features of the artist's songs.
    4. Deezer (lookup_audio): the song's tempo, gain, and duration (3-feature model).
    5. Deezer artist profile (lookup_artist_audio): mean of the artist's tracks (3-feature model).
    6. Playlist profile: mean features of the other songs found in this playlist.
    7. Rough estimate: dataset median tempo and loudness with the video's duration.
    Each title is tried in several readings ("Artist - Song", "Song - Artist", channel as artist).
    """
    find = lambda video: _find_row(video, matcher, lookup_online, lookup_audio, lookup_artist_audio)
    found = {}
    # Lookups are network-bound, so several videos are searched at once. Progress is reported from
    # this thread because Streamlit elements cannot be updated from worker threads.
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(find, video): video for video in videos}
        for done, future in enumerate(as_completed(futures), start=1):
            video = futures[future]
            try:
                found[video.url] = future.result()
            except Exception:
                found[video.url] = None
            if on_progress:
                on_progress(done, len(videos), video.title)

    known = [found[v.url] for v in videos if found[v.url] is not None]
    rows, failed = [], []
    for video in videos:
        row = found[video.url] or _playlist_row(video, known, matcher)
        if row is None:
            failed.append((video, "Durasi video tidak tersedia"))
        else:
            rows.append(row)
    return pd.DataFrame(rows), failed


def _find_row(video, matcher, lookup_online, lookup_audio, lookup_artist_audio):
    row = _dataset_row(video, matcher)
    if row is not None:
        return row
    readings = title_candidates(video.title, video.channel)
    steps = [
        (lookup_online, lambda a, s: lookup_online(a, s), SOURCE_ONLINE, FEATURES),
        (True, lambda a, s: matcher.artist_profile(a, FEATURES), SOURCE_ARTIST, FEATURES),
        (lookup_audio, lambda a, s: lookup_audio(a, s), SOURCE_AUDIO_ONLY, AUDIO_FEATURES),
        (lookup_artist_audio, lambda a, s: lookup_artist_audio(a), SOURCE_ARTIST_DEEZER, AUDIO_FEATURES),
    ]
    for enabled, find, source, features in steps:
        if not enabled:
            continue
        tried = set()
        for artist, song in readings:
            key = (artist, None if source in (SOURCE_ARTIST, SOURCE_ARTIST_DEEZER) else song)
            if key in tried:
                continue
            tried.add(key)
            row = _row_from(video, find(artist, song), source, features)
            if row is not None:
                return row
    return None


def _dataset_row(video, matcher):
    match = matcher.match(video.title, video.channel)
    if match is None:
        return None
    song, score = match
    return {
        "judul_video": video.title,
        "url": video.url,
        "lagu_dikenali": song["track_name"],
        "artis": song["artists"].replace(";", ", "),
        "skor_cocok": score,
        "genre_dataset": song["track_genre"],
        **{f: song[f] for f in FEATURES},
        "duration_ms": song["duration_ms"],
        "sumber_fitur": SOURCE_DATASET,
    }


def _row_from(video, found, source, features):
    if not found:
        return None
    # A song's own length beats an artist average; Deezer/ReccoBeats durations beat a video length
    # that may include intros.
    if source in (SOURCE_ARTIST, SOURCE_ARTIST_DEEZER) and video.duration_s:
        duration = video.duration_s * 1000
    else:
        duration = found.get("duration_ms") or (video.duration_s * 1000 if video.duration_s else None)
    if duration is None:
        return None
    return {
        "judul_video": video.title,
        "url": video.url,
        "lagu_dikenali": found["track_name"],
        "artis": found["artists"],
        "genre_dataset": found.get("genre_dataset"),
        **{f: found[f] for f in features},
        "duration_ms": duration,
        "sumber_fitur": source,
    }


def _playlist_row(video, rows, matcher):
    """Estimate a song nobody knows from the other songs in the same playlist (playlists are usually
    coherent), or, if none were found, from dataset medians and the video's duration."""
    full = [r for r in rows if r["sumber_fitur"] not in THREE_FEATURE_SOURCES | {SOURCE_PLAYLIST}]
    base = {"judul_video": video.title, "url": video.url, "artis": video.channel}
    if full:
        profile = pd.DataFrame(full)[FEATURES + ["duration_ms"]].mean().to_dict()
        if video.duration_s:
            profile["duration_ms"] = video.duration_s * 1000
        return {**base, "lagu_dikenali": f"Rata-rata {len(full)} lagu lain di playlist", **profile,
                "sumber_fitur": SOURCE_PLAYLIST}
    if not video.duration_s:
        return None
    partial = [r for r in rows if r["sumber_fitur"] in THREE_FEATURE_SOURCES]
    audio = (pd.DataFrame(partial)[AUDIO_FEATURES].mean().to_dict() if partial
             else matcher.median_audio())
    return {**base, "lagu_dikenali": "Tidak dikenali", **audio,
            "duration_ms": video.duration_s * 1000, "sumber_fitur": SOURCE_ESTIMATE}


def character_label(genre):
    return CHARACTER.get(genre, genre)


def mood_label(valence, energy):
    """Mood quadrant from valence (negative-positive) and energy (calm-energetic), after Russell's
    circumplex model. Songs without these features (3-feature sources) get None."""
    if pd.isna(valence) or pd.isna(energy):
        return None
    if valence >= 0.5:
        return "Senang / bersemangat" if energy >= 0.5 else "Santai / damai"
    return "Tegang / marah" if energy >= 0.5 else "Sedih / melankolis"


def predict_genres(full_bundle, audio_bundle, table):
    """Label every song with its closest genre class (no rejection threshold).

    Matched songs use the 10-feature model, the rest the 3-feature model. The class probability is
    kept as a similarity score, and a valence-energy mood is added where those features exist.
    """
    result = table.copy()
    result["peluang"] = np.nan
    result["genre_prediksi"] = None
    audio_only = result["sumber_fitur"].isin(THREE_FEATURE_SOURCES)
    for bundle, mask in [(full_bundle, ~audio_only), (audio_bundle, audio_only)]:
        if not mask.any():
            continue
        pipeline = bundle["pipeline"]
        proba = pipeline.predict_proba(result.loc[mask, bundle["features"]])
        classes = np.asarray(pipeline.classes_)
        for j, genre in enumerate(classes):
            result.loc[mask, f"peluang_{genre}"] = proba[:, j]
        result.loc[mask, "peluang"] = proba.max(axis=1)
        result.loc[mask, "genre_prediksi"] = classes[proba.argmax(axis=1)]
    result["karakter"] = result["genre_prediksi"].map(character_label)
    result["mood"] = [mood_label(v, e) for v, e in
                      zip(result.get("valence", np.nan), result.get("energy", np.nan))] \
        if "valence" in result else None
    return result
