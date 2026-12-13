"""Combine extracted and dataset features, then predict genres with the saved model."""
import joblib
import numpy as np
import pandas as pd

UNSURE_LABEL = "Tidak yakin / di luar 3 genre"
SOURCE_EXTRACTED = "ekstraksi + dataset"
SOURCE_DATASET = "fitur dataset"

# Features that cannot be computed from audio, so they always come from the matched dataset row.
DATASET_FEATURES = ["danceability", "energy", "speechiness", "acousticness",
                    "instrumentalness", "liveness", "valence"]


def load_bundle(path):
    return joblib.load(path)


def build_feature_table(videos, matcher, extract, on_progress=None):
    """Return (table of matched songs with 10 features, list of videos not found in the dataset).

    extract(url, duration_s) returns (tempo, loudness) or None; on failure the dataset values are used.
    """
    rows, not_found = [], []
    for i, video in enumerate(videos, start=1):
        match = matcher.match(video.title, video.channel)
        if match is None:
            not_found.append(video)
        else:
            song, score = match
            extracted = extract(video.url, video.duration_s)
            tempo, loudness = extracted if extracted else (song["tempo"], song["loudness"])
            row = {
                "judul_video": video.title,
                "url": video.url,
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
            }
            rows.append(row)
        if on_progress:
            on_progress(i, len(videos), video.title)
    return pd.DataFrame(rows), not_found


def predict_genres(bundle, table, threshold):
    """Add predicted genre and probability; low-confidence songs get UNSURE_LABEL."""
    pipeline = bundle["pipeline"]
    proba = pipeline.predict_proba(table[bundle["features"]])
    classes = np.asarray(pipeline.classes_)
    result = table.copy()
    for j, genre in enumerate(classes):
        result[f"peluang_{genre}"] = proba[:, j]
    result["peluang"] = proba.max(axis=1)
    result["genre_prediksi"] = np.where(result["peluang"] >= threshold,
                                        classes[proba.argmax(axis=1)], UNSURE_LABEL)
    return result


def extraction_error(table):
    """Mean absolute difference between extracted and dataset values, for songs whose audio was processed."""
    done = table[table["sumber_fitur"] == SOURCE_EXTRACTED]
    if done.empty:
        return None
    return {
        "n": len(done),
        "tempo": (done["tempo"] - done["tempo_dataset"]).abs().mean(),
        "loudness": (done["loudness"] - done["loudness_dataset"]).abs().mean(),
        "durasi_detik": (done["duration_ms"] - done["duration_ms_dataset"]).abs().mean() / 1000,
    }
