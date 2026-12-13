"""Estimate tempo and loudness from a 60-second audio clip of a YouTube video."""
import os
import shutil
import stat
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


def _find_ffmpeg():
    """Return a runnable ffmpeg path: the system one if installed (packages.txt on Streamlit Cloud),
    otherwise the binary bundled with imageio-ffmpeg, made executable and exposed under the name
    "ffmpeg" so yt-dlp recognises it."""
    candidates = [shutil.which("ffmpeg")]
    try:
        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        os.chmod(bundled, os.stat(bundled).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        folder = os.path.join(tempfile.gettempdir(), "karakter-musik-ffmpeg")
        os.makedirs(folder, exist_ok=True)
        alias = os.path.join(folder, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not os.path.exists(alias):
            shutil.copy2(bundled, alias)
        candidates.append(alias)
    except Exception:
        pass
    for path in candidates:
        if not path:
            continue
        try:
            subprocess.run([path, "-version"], capture_output=True, check=True, timeout=20)
            return path
        except Exception:
            continue
    return None


FFMPEG = _find_ffmpeg()


class ExtractionError(Exception):
    pass


def extract_tempo_loudness(video_url, duration_s=None):
    """Return (tempo in BPM, loudness in LUFS); raise ExtractionError with the reason on failure."""
    if FFMPEG is None:
        raise ExtractionError("ffmpeg tidak tersedia di server")
    start = CLIP_OFFSET if (duration_s or 0) > CLIP_OFFSET + CLIP_SECONDS else 0
    with tempfile.TemporaryDirectory() as tmp:
        try:
            samples = _download_and_decode(video_url, tmp, start)
        except Exception as err:
            raise ExtractionError(_short_reason(err)) from err
    if len(samples) < SAMPLE_RATE * 5:
        raise ExtractionError("Audio terlalu pendek")

    tempo = float(np.atleast_1d(librosa.feature.tempo(y=samples, sr=SAMPLE_RATE))[0])
    loudness = float(pyloudnorm.Meter(SAMPLE_RATE).integrated_loudness(samples))
    if not np.isfinite(loudness):
        raise ExtractionError("Audio hening")
    return tempo, loudness


def _short_reason(err):
    """First line of a yt-dlp/ffmpeg error without the 'ERROR: [youtube] <id>:' prefix."""
    text = str(err).strip().splitlines()[0] if str(err).strip() else type(err).__name__
    text = text.removeprefix("ERROR: ")
    if text.startswith("[youtube]") and ": " in text:
        text = text.split(": ", 1)[1]
    return text[:160]


class _SilentLogger:
    """Unavailable videos are expected; the caller falls back to dataset values, so stay quiet."""

    def debug(self, msg):
        pass

    warning = error = debug


def _download_and_decode(video_url, folder, start):
    """Try the whole audio stream first, then only the clip range.

    Each method fails on different videos (HTTP 403 for whole streams, ffmpeg errors for ranges),
    so the second one is a retry. Unavailable videos are not retried.
    """
    try:
        path = _download_audio(video_url, os.path.join(folder, "full"))
        return _decode(path, start, CLIP_SECONDS)
    except Exception as first:
        if "unavailable" in str(first).lower():
            raise
        try:
            path = _download_audio(video_url, os.path.join(folder, "range"),
                                   clip=(start, start + CLIP_SECONDS))
            return _decode(path, 0, CLIP_SECONDS)
        except Exception:
            raise first  # the full-download error explains the failure better


def _download_audio(video_url, folder, clip=None):
    opts = {
        "logger": _SilentLogger(),
        "format": "bestaudio[filesize<30M]/bestaudio[filesize_approx<30M]/bestaudio/best",
        "outtmpl": os.path.join(folder, "clip.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }
    if clip:
        opts["download_ranges"] = download_range_func(None, [clip])
        opts["ffmpeg_location"] = FFMPEG
    os.makedirs(folder, exist_ok=True)
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([video_url])
    files = [f for f in os.listdir(folder) if f.startswith("clip.")]
    if not files:
        raise FileNotFoundError("clip not downloaded")
    return os.path.join(folder, files[0])


def _decode(path, start, seconds):
    """Decode `seconds` of audio from `start` to mono float32 samples with ffmpeg."""
    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-ss", str(start), "-t", str(seconds), "-i", path,
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True, check=True, timeout=120,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32)
