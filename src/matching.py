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
TIGHT_DASH = re.compile(r"(?<=[A-Za-z])-(?=[A-Z])")  # "Electro Hippies-Acid Rain"
ARTIST_THRESHOLD = 90


def normalize(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[^a-z0-9]+", " ", text.lower())
    return " ".join(text.split())


def artist_matches(wanted, name, threshold=85):
    """True if a found artist name is the wanted artist. Normalised names must be near-identical, or
    the wanted name must appear inside a longer credit ("celia cruz" in "celia cruz y la sonora").
    A short credit inside the wanted name ("rise" in "dead shall rise") does not count."""
    wanted, name = normalize(wanted or ""), normalize(name or "")
    if not wanted or not name:
        return False
    return fuzz.ratio(wanted, name) >= threshold or (len(wanted) >= 4 and f" {wanted} " in f" {name} ")


def split_title(title, channel):
    """Return (artist, song) guessed from a video title, using the channel as the artist if needed."""
    title = BRACKET_NOISE.sub(" ", title)
    parts = DASHES.split(title, maxsplit=1)
    if len(parts) == 2:
        artist, song = parts
    else:
        artist, song = CHANNEL_SUFFIX.sub("", channel), title
    return artist.strip(), FEATURING.sub("", song).strip()


def title_candidates(title, channel):
    """All plausible (artist, song) readings of a video title, most likely first.

    Covers "Artist - Song", "Song - Artist", "Artist-Song" without spaces, and the channel as artist.
    """
    artist, song = split_title(title, channel)
    candidates = [(artist, song)]
    cleaned = FEATURING.sub("", BRACKET_NOISE.sub(" ", title)).strip()
    parts = DASHES.split(cleaned, maxsplit=1)
    if len(parts) == 2:
        candidates.append((parts[1].strip(), parts[0].strip()))
    tight = TIGHT_DASH.split(cleaned, maxsplit=1)
    if len(parts) == 1 and len(tight) == 2:
        candidates.append((tight[0].strip(), tight[1].strip()))
    candidates.append((CHANNEL_SUFFIX.sub("", channel).strip(), cleaned))
    unique = []
    for a, s in candidates:
        if s and (a, s) not in unique:
            unique.append((a, s))
    return unique


class TrackMatcher:
    def __init__(self, lookup):
        self.lookup = lookup.reset_index(drop=True)
        first_artist = self.lookup["artists"].str.split(";").str[0]
        self.keys = (first_artist + " " + self.lookup["track_name"]).map(normalize).tolist()
        self.artist_keys = first_artist.map(normalize)
        self.artist_names = sorted(set(self.artist_keys) - {""})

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

    def artist_profile(self, artist, features):
        """Average features of the artist's songs in the dataset, or None if the artist is unknown.

        Songs by the same artist tend to sound alike, so this is a usable stand-in for a song that is
        missing from every source."""
        key = normalize(artist or "")
        if len(key) < 3:
            return None
        best = process.extractOne(key, self.artist_names, scorer=fuzz.ratio,
                                  score_cutoff=ARTIST_THRESHOLD)
        if best is None:
            return None
        rows = self.lookup[self.artist_keys == best[0]]
        return {
            "track_name": f"Profil artis ({len(rows)} lagu di dataset)",
            "artists": rows["artists"].iloc[0].split(";")[0],
            "genre_dataset": rows["track_genre"].mode().iloc[0],
            **rows[features].mean().to_dict(),
            "duration_ms": float(rows["duration_ms"].median()),
        }

    def median_audio(self):
        """Dataset-wide median tempo and loudness, the last-resort estimate."""
        return {"tempo": float(self.lookup["tempo"].median()),
                "loudness": float(self.lookup["loudness"].median())}
