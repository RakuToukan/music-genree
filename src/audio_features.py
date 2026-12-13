"""Estimate tempo and loudness from a 60-second audio clip of a YouTube video."""
import os
import subprocess
import tempfile

import imageio_ffmpeg
import librosa
import numpy as np
import pyloudnorm
import yt_dlp
from yt_dlp.utils import download_range_func

SAMPLE_RATE = 22050
CLIP_SECONDS = 60
CLIP_OFFSET = 30  # skip intros when the song is long enough
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def extract_tempo_loudness(video_url, duration_s=None):
    """Return (tempo in BPM, loudness in LUFS), or None if the clip cannot be downloaded or decoded."""
    start = CLIP_OFFSET if (duration_s or 0) > CLIP_OFFSET + CLIP_SECONDS else 0
    with tempfile.TemporaryDirectory() as tmp:
        try:
            path = _download_clip(video_url, tmp, start, start + CLIP_SECONDS)
            samples = _decode(path)
        except Exception:
            return None
    if len(samples) < SAMPLE_RATE * 5:
        return None

    tempo = float(np.atleast_1d(librosa.feature.tempo(y=samples, sr=SAMPLE_RATE))[0])
    loudness = float(pyloudnorm.Meter(SAMPLE_RATE).integrated_loudness(samples))
    if not np.isfinite(loudness):  # silent clip
        return None
    return tempo, loudness


class _SilentLogger:
    """Unavailable videos are expected; the caller falls back to dataset values, so stay quiet."""

    def debug(self, msg):
        pass

    warning = error = debug


def _download_clip(video_url, folder, start, end):
    opts = {
        "logger": _SilentLogger(),
        "format": "bestaudio/best",
        "outtmpl": os.path.join(folder, "clip.%(ext)s"),
        "download_ranges": download_range_func(None, [(start, end)]),
        "ffmpeg_location": FFMPEG,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([video_url])
    files = [f for f in os.listdir(folder) if f.startswith("clip.")]
    if not files:
        raise FileNotFoundError("clip not downloaded")
    return os.path.join(folder, files[0])


def _decode(path):
    """Decode any audio file to mono float32 samples with ffmpeg."""
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", path, "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True, check=True, timeout=120,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)
