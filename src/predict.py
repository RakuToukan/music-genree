"""Collect features from the dataset, ReccoBeats, or Deezer, then predict genres with the saved models."""
import joblib
import numpy as np
import pandas as pd

from .matching import split_title

# Each genre class is shown with the musical character it stands for, so songs outside the three
# genres still get a sensible label (e.g. a pop song closest to salsa reads as "Ceria / dansa").
CHARACTER = {
    "classical": "Tenang / akustik",
    "grindcore": "Keras / agresif",
    "salsa": "Ceria / dansa",
}
SOURCE_DATASET = "Dataset Spotify"
SOURCE_ONLINE = "ReccoBeats (10 fitur)"
SOURCE_AUDIO_ONLY = "Deezer (3 fitur)"
NOT_FOUND = "Tidak ditemukan di dataset, ReccoBeats, maupun Deezer"

FEATURES = ["danceability", "energy", "speechiness", "acousticness", "instrumentalness",
            "liveness", "valence", "loudness", "tempo"]


def load_bundle(path):
    return joblib.load(path)


def build_feature_table(videos, matcher, lookup_online=None, lookup_audio=None, on_progress=None):
    """Return (table of processed songs, list of (video, reason) that could not be processed).

    Feature sources, in order (no audio is downloaded):
    1. Dataset match: all 10 Spotify features from the dataset.
    2. ReccoBeats (lookup_online): all 10 features, same scale as Spotify.
    3. Deezer (lookup_audio): tempo, gain (loudness), and duration for the 3-feature model.

    lookup_online(artist, song) and lookup_audio(artist, song) return a dict or None.
    """
    rows, failed = [], []
    for i, video in enumerate(videos, start=1):
        artist, song = split_title(video.title, video.channel)
        row = _dataset_row(video, matcher)
        if row is None and lookup_online:
            row = _online_row(video, lookup_online(artist, song), SOURCE_ONLINE, FEATURES)
        if row is None and lookup_audio:
            row = _online_row(video, lookup_audio(artist, song), SOURCE_AUDIO_ONLY,
                              ["loudness", "tempo"])
        if row is None:
            failed.append((video, NOT_FOUND))
        else:
            rows.append(row)
        if on_progress:
            on_progress(i, len(videos), video.title)
    return pd.DataFrame(rows), failed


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


def _online_row(video, found, source, features):
    if not found:
        return None
    duration = found.get("duration_ms") or (video.duration_s * 1000 if video.duration_s else None)
    if duration is None:
        return None
    return {
        "judul_video": video.title,
        "url": video.url,
        "lagu_dikenali": found["track_name"],
        "artis": found["artists"],
        **{f: found[f] for f in features},
        "duration_ms": duration,
        "sumber_fitur": source,
    }


def character_label(genre):
    return CHARACTER.get(genre, genre)


def mood_label(valence, energy):
    """Mood quadrant from valence (negative-positive) and energy (calm-energetic), after Russell's
    circumplex model. Songs without these features (Deezer only) get None."""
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
    audio_only = result["sumber_fitur"] == SOURCE_AUDIO_ONLY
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
