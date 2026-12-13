"""Combine extracted and dataset features, then predict genres with the saved models."""
import joblib
import numpy as np
import pandas as pd

UNSURE_LABEL = "Tidak yakin / di luar 3 genre"
SOURCE_EXTRACTED = "ekstraksi + dataset"
SOURCE_DATASET = "fitur dataset"
SOURCE_AUDIO_ONLY = "3 fitur audio (tidak ada di dataset)"

# Features that cannot be computed from audio, so they always come from the matched dataset row.
DATASET_FEATURES = ["danceability", "energy", "speechiness", "acousticness",
                    "instrumentalness", "liveness", "valence"]


def load_bundle(path):
    return joblib.load(path)


def build_feature_table(videos, matcher, extract, on_progress=None):
    """Return (table of processed songs, list of videos that could not be processed).

    Matched songs get 7 features from the dataset plus tempo, loudness, and duration from the
    video (dataset values when extraction fails). Unmatched songs are kept with only the 3 audio
    features; they are dropped only if extraction fails too.
    extract(url, duration_s) returns (tempo, loudness), returns None when extraction is turned
    off, or raises an exception whose message is kept as the failure reason.
    """
    rows, failed = [], []
    for i, video in enumerate(videos, start=1):
        match = matcher.match(video.title, video.channel)
        reason = None
        try:
            extracted = extract(video.url, video.duration_s)
        except Exception as err:
            extracted, reason = None, str(err)
        row = {"judul_video": video.title, "url": video.url, "alasan_gagal_ekstraksi": reason}

        if match is not None:
            song, score = match
            tempo, loudness = extracted if extracted else (song["tempo"], song["loudness"])
            row.update({
                "lagu_dataset": song["track_name"],
                "artis_dataset": song["artists"].replace(";", ", "),
                "skor_cocok": score,
                "genre_dataset": song["track_genre"],
                **{f: song[f] for f in DATASET_FEATURES},
                "loudness": loudness,
                "tempo": tempo,
                "duration_ms": video.duration_s * 1000 if video.duration_s else song["duration_ms"],
                "sumber_fitur": SOURCE_EXTRACTED if extracted else SOURCE_DATASET,
                "tempo_dataset": song["tempo"],
                "loudness_dataset": song["loudness"],
                "duration_ms_dataset": song["duration_ms"],
            })
            rows.append(row)
        elif extracted and video.duration_s:
            tempo, loudness = extracted
            row.update({
                "artis_dataset": video.channel,
                "loudness": loudness,
                "tempo": tempo,
                "duration_ms": video.duration_s * 1000,
                "sumber_fitur": SOURCE_AUDIO_ONLY,
            })
            rows.append(row)
        else:
            failed.append((video, reason))

        if on_progress:
            on_progress(i, len(videos), video.title)
    return pd.DataFrame(rows), failed


def predict_genres(full_bundle, audio_bundle, table, threshold):
    """Predict with the 10-feature model for matched songs and the 3-feature model for the rest.

    Low-confidence songs get UNSURE_LABEL.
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
        result.loc[mask, "genre_prediksi"] = np.where(
            proba.max(axis=1) >= threshold, classes[proba.argmax(axis=1)], UNSURE_LABEL)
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
