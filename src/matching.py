"""Match YouTube video titles to songs in the Spotify dataset."""
import re
import unicodedata

from rapidfuzz import fuzz, process

MATCH_THRESHOLD = 85

# Bracketed extras such as "(Official Video)" or "[Lyrics]".
BRACKET_NOISE = re.compile(
    r"[\(\[][^\)\]]*\b(official|video|audio|lyrics?|hd|hq|4k|visuali[sz]er|mv|m/v|remaster(ed)?|"
    r"live|full|topic|radio|edit|\d{4})\b[^\)\]]*[\)\]]",
    re.IGNORECASE,
)
FEATURING = re.compile(r"\s+(ft\.?|feat\.?|featuring)\s+.*$", re.IGNORECASE)
CHANNEL_SUFFIX = re.compile(r"\s*(-\s*topic|vevo|official|oficial)$", re.IGNORECASE)
DASHES = re.compile(r"\s+[-–—|]\s+")


def normalize(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(text.split())


def split_title(title, channel):
    """Return (artist, song) guessed from a video title, using the channel as the artist if needed."""
    title = BRACKET_NOISE.sub(" ", title)
    parts = DASHES.split(title, maxsplit=1)
    if len(parts) == 2:
        artist, song = parts
    else:
        artist, song = CHANNEL_SUFFIX.sub("", channel), title
    return artist.strip(), FEATURING.sub("", song).strip()


class TrackMatcher:
    def __init__(self, lookup):
        self.lookup = lookup.reset_index(drop=True)
        first_artist = self.lookup["artists"].str.split(";").str[0]
        self.keys = (first_artist + " " + self.lookup["track_name"]).map(normalize).tolist()

    def match(self, title, channel, threshold=MATCH_THRESHOLD):
        """Return (dataset row, score) for the best match, or None if no song scores above threshold."""
        artist, song = split_title(title, channel)
        query = normalize(f"{artist} {song}")
        if not query:
            return None
        # token_sort_ratio ignores word order, so "Song - Artist" titles still match.
        best = process.extractOne(query, self.keys, scorer=fuzz.token_sort_ratio,
                                  score_cutoff=threshold)
        if best is None:
            return None
        _, score, index = best
        return self.lookup.iloc[index], score
