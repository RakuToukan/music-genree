"""Combine dataset, ReccoBeats, and extracted features, then predict genres with the saved models."""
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
SOURCE_EXTRACTED = "ekstraksi + dataset"
SOURCE_DATASET = "fitur dataset"
SOURCE_ONLINE = "ReccoBeats (10 fitur)"
SOURCE_AUDIO_ONLY = "3 fitur audio (tidak ditemukan)"

# Features that cannot be computed from audio, so they always come from the matched dataset row.
DATASET_FEATURES = ["danceability", "energy", "speechiness", "acousticness",
                    "instrumentalness", "liveness", "valence"]
ONLINE_FEATURES = DATASET_FEATURES + ["loudness", "tempo"]


def load_bundle(path):
    return joblib.load(path)


def build_feature_table(videos, matcher, extract, lookup_online=None, on_progress=None):
    """Return (table of processed songs, list of (video, reason) that could not be processed).

    Feature sources, in order:
    1. Dataset match: 7 features from the dataset, tempo and loudness extracted from the video
       (dataset values if extraction fails), duration from the video.
    2. ReccoBeats (lookup_online): all 10 features, same scale as Spotify.
    3. Audio only: tempo, loudness, and duration from the video, for the 3-feature model.

    extract(url, duration_s) returns (tempo, loudness), returns None when extraction is turned off,
    or raises an exception whose message is kept as the failure reason.
    lookup_online(artist, song) returns a dict of features or None.
    """
    rows, failed = [], []
    for i, video in enumerate(videos, start=1):
        row = _dataset_row(video, matcher, extract)
        if row is None and lookup_online:
            row = _online_row(video, lookup_online)
        if row is None:
            row = _audio_only_row(video, extract)
        if isinstance(row, dict):
            rows.append(row)
        else:
            failed.append((video, row))  # row holds the failure reason
        if on_progress:
            on_progress(i, len(videos), video.title)
    return pd.DataFrame(rows), failed


def _try_extract(extract, video):
    try:
        return extract(video.url, video.duration_s), None
    except Exception as err:
        return None, str(err)


def _dataset_row(video, matcher, extract):
    match = matcher.match(video.title, video.channel)
    if match is None:
        return None
    song, score = match
    extracted, reason = _try_extract(extract, video)
    tempo, loudness = extracted if extracted else (song["tempo"], song["loudness"])
    return {
        "judul_video": video.title,
        "url": video.url,
        "lagu_dikenali": song["track_name"],
        "artis": song["artists"].replace(";", ", "),
        "skor_cocok": score,
        "genre_dataset": song["track_genre"],
        **{f: song[f] for f in DATASET_FEATURES},
        "loudness": loudness,
        "tempo": tempo,
        "duration_ms": video.duration_s * 1000 if video.duration_s else song["duration_ms"],
        "sumber_fitur": SOURCE_EXTRACTED if extracted else SOURCE_DATASET,
        "alasan_gagal_ekstraksi": reason,
        "tempo_dataset": song["tempo"],
        "loudness_dataset": song["loudness"],
        "duration_ms_dataset": song["duration_ms"],
    }


def _online_row(video, lookup_online):
    artist, song = split_title(video.title, video.channel)
    found = lookup_online(artist, song)
    if not found:
        return None
    duration = found["duration_ms"] or (video.duration_s * 1000 if video.duration_s else None)
    if duration is None:
        return None
    return {
        "judul_video": video.title,
        "url": video.url,
        "lagu_dikenali": found["track_name"],
        "artis": found["artists"],
        **{f: found[f] for f in ONLINE_FEATURES},
        "duration_ms": duration,
        "sumber_fitur": SOURCE_ONLINE,
    }


def _audio_only_row(video, extract):
    """Return a row, or the failure reason (str) when the song cannot be processed at all."""
    extracted, reason = _try_extract(extract, video)
    if not extracted or not video.duration_s:
        return reason or "Tidak ditemukan di dataset maupun ReccoBeats"
    tempo, loudness = extracted
    return {
        "judul_video": video.title,
        "url": video.url,
        "artis": video.channel,
        "loudness": loudness,
        "tempo": tempo,
        "duration_ms": video.duration_s * 1000,
        "sumber_fitur": SOURCE_AUDIO_ONLY,
    }


def character_label(genre):
    return CHARACTER.get(genre, genre)


def mood_label(valence, energy):
    """Mood quadrant from valence (negative-positive) and energy (calm-energetic), after Russell's
    circumplex model. Songs without these features (not in the dataset) get None."""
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


def extraction_error(table):
    """Mean absolute difference between extracted and dataset values, for matched songs whose audio was processed."""
    done = table[table["sumber_fitur"] == SOURCE_EXTRACTED]
    if done.empty:
        return None
    return {
        "n": len(done),
        "tempo": (done["tempo"] - done["tempo_dataset"]).abs().mean(),
        "loudness": (done["loudness"] - done["loudness_dataset"]).abs().mean(),
        "durasi_detik": (done["duration_ms"] - done["duration_ms_dataset"]).abs().mean() / 1000,
    }
