"""Read video titles, channels, and durations from a YouTube playlist."""
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import requests
import yt_dlp

MAX_VIDEOS = 50
UNAVAILABLE_TITLES = {"[Private video]", "[Deleted video]"}


class PlaylistError(Exception):
    pass


@dataclass
class Video:
    video_id: str
    title: str
    channel: str
    duration_s: float | None

    @property
    def url(self):
        return f"https://www.youtube.com/watch?v={self.video_id}"


def playlist_id(url):
    ids = parse_qs(urlparse(url).query).get("list")
    return ids[0] if ids else None


def fetch_playlist(url, limit=MAX_VIDEOS, api_key=None):
    """Use yt-dlp first; if YouTube blocks it, fall back to the YouTube Data API when a key is set."""
    if not playlist_id(url):
        raise PlaylistError("Link bukan playlist YouTube (tidak ada parameter list=).")
    try:
        videos = _fetch_with_ytdlp(url, limit)
    except Exception as err:
        if not api_key:
            raise PlaylistError(f"Gagal membaca playlist: {err}") from err
        videos = _fetch_with_api(playlist_id(url), limit, api_key)
    if not videos:
        raise PlaylistError("Playlist kosong atau semua videonya tidak tersedia.")
    return videos


def _fetch_with_ytdlp(url, limit):
    opts = {"extract_flat": "in_playlist", "playlistend": limit, "quiet": True,
            "no_warnings": True, "skip_download": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    videos = []
    for entry in info.get("entries") or []:
        if not entry or entry.get("title") in UNAVAILABLE_TITLES:
            continue
        videos.append(Video(
            video_id=entry["id"],
            title=entry.get("title", ""),
            channel=entry.get("channel") or entry.get("uploader") or "",
            duration_s=entry.get("duration"),
        ))
    return videos[:limit]


def _fetch_with_api(list_id, limit, api_key):
    base = "https://www.googleapis.com/youtube/v3"
    items = requests.get(f"{base}/playlistItems", timeout=15, params={
        "part": "snippet", "playlistId": list_id, "maxResults": min(limit, 50), "key": api_key,
    }).json().get("items", [])
    snippets = [i["snippet"] for i in items if i["snippet"].get("title") not in UNAVAILABLE_TITLES]
    ids = [s["resourceId"]["videoId"] for s in snippets]
    details = requests.get(f"{base}/videos", timeout=15, params={
        "part": "contentDetails", "id": ",".join(ids), "key": api_key,
    }).json().get("items", [])
    durations = {d["id"]: _iso_duration_seconds(d["contentDetails"]["duration"]) for d in details}
    return [
        Video(video_id=vid, title=s["title"],
              channel=s.get("videoOwnerChannelTitle", ""), duration_s=durations.get(vid))
        for vid, s in zip(ids, snippets)
    ]


def _iso_duration_seconds(text):
    """'PT4M13S' -> 253."""
    match = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", text or "")
    if not match:
        return None
    hours, minutes, seconds = (int(x or 0) for x in match.groups())
    return hours * 3600 + minutes * 60 + seconds
