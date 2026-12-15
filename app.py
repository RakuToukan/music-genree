from pathlib import Path

import pandas as pd
import streamlit as st

from src.matching import MATCH_THRESHOLD, TrackMatcher
from src import ui
from src.playlist import MAX_VIDEOS, PlaylistError, fetch_playlist, playlist_id
from src.deezer import find_artist_audio, find_track_audio
from src.predict import (ESTIMATE_SOURCES, build_feature_table, character_label,
                         load_bundle, predict_genres)
from src.reccobeats import find_track_features

APP_DIR = Path(__file__).parent

st.set_page_config(page_title="Pengelompok Karakter Musik", page_icon=":musical_note:", layout="wide")


@st.cache_resource(show_spinner="Memuat model dan dataset...")
def load_resources():
    bundle = load_bundle(APP_DIR / "model" / "model_terbaik.joblib")
    audio_bundle = load_bundle(APP_DIR / "model" / "model_3fitur.joblib")
    matcher = TrackMatcher(pd.read_parquet(APP_DIR / "data" / "lookup.parquet"))
    return bundle, audio_bundle, matcher


@st.cache_data(show_spinner=False, max_entries=2000, ttl=24 * 3600)
def _cached_online(artist, song):
    return find_track_features(artist, song)


@st.cache_data(show_spinner=False, max_entries=2000, ttl=24 * 3600)
def _cached_deezer(artist, song):
    return find_track_audio(artist, song)


def lookup_online(artist, song):
    # A network problem with one API should not stop the playlist: move on to the next source.
    try:
        return _cached_online(artist, song)
    except Exception:
        return None


def lookup_deezer(artist, song):
    try:
        return _cached_deezer(artist, song)
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=1000, ttl=24 * 3600)
def _cached_deezer_artist(artist):
    return find_artist_audio(artist)


def lookup_deezer_artist(artist):
    try:
        return _cached_deezer_artist(artist)
    except Exception:
        return None


def youtube_api_key():
    try:
        return st.secrets.get("YOUTUBE_API_KEY")
    except FileNotFoundError:  # no secrets.toml when running locally
        return None


bundle, audio_bundle, matcher = load_resources()
GENRES = bundle["genres"]
CHARACTER_COLORS = {character_label(g): ui.CHARACTER_STYLE[g]["bar"] for g in GENRES}
ui.inject_css()

with st.sidebar:
    ui.sidebar(bundle, GENRES)
    use_online = st.toggle(
        "Cari fitur di ReccoBeats", value=True,
        help="Untuk lagu yang tidak ada di dataset, 10 fitur diambil dari API ReccoBeats "
             "(tanpa API key, skala sama dengan Spotify).",
    )
    use_deezer = st.toggle(
        "Cadangan Deezer", value=True,
        help="Jika lagu tidak ada di dataset maupun ReccoBeats, tempo, loudness, dan durasi diambil "
             "dari API Deezer (tanpa API key) untuk model 3 fitur.",
    )
    limit = st.number_input("Maksimal video", 1, MAX_VIDEOS, 20,
                            help="Jumlah video yang akan dianalisis.")
    st.caption("Jumlah video yang akan dianalisis.")


def reset():
    for key in ("table", "failed", "error"):
        st.session_state.pop(key, None)


ui.hero()
col_input, col_button = st.columns([5, 1], vertical_alignment="bottom")
url = col_input.text_input("Link playlist YouTube",
                           placeholder="https://www.youtube.com/playlist?list=...").strip()
clicked = col_button.button("Proses", type="primary", disabled=not url, width="stretch")

if clicked and not playlist_id(url):
    ui.html(f'<p style="color:#B91C1C;font-size:.85rem;margin:-.5rem 0 0">{ui.icon("alert", "#B91C1C", 16)} '
            'Link tidak valid. Masukkan link playlist YouTube yang berisi parameter <code>list=</code>.</p>')
    clicked = False

if clicked:
    reset()
    status = st.empty()
    bar = st.progress(0.0)
    placeholder = st.empty()
    status.markdown(ui.progress_card("Membaca playlist..."), unsafe_allow_html=True)
    with placeholder.container():
        ui.section("Hasil analisis", "Hasil akan muncul setelah semua video selesai diproses.")
        ui.html(ui.skeletons(2))
    try:
        videos = fetch_playlist(url, int(limit), youtube_api_key())
    except PlaylistError as err:
        st.session_state["error"] = str(err)
    else:
        def show_progress(i, total, title):
            status.markdown(ui.progress_card(f"Memproses {i}/{total}: {title}"), unsafe_allow_html=True)
            bar.progress(i / total, text=f"{i / total:.0%} selesai")

        table, failed = build_feature_table(
            videos, matcher,
            lookup_online=lookup_online if use_online else None,
            lookup_audio=lookup_deezer if use_deezer else None,
            lookup_artist_audio=lookup_deezer_artist if use_deezer else None,
            on_progress=show_progress,
        )
        st.session_state["table"], st.session_state["failed"] = table, failed
        if table.empty:
            st.session_state["error"] = "Periksa link atau pengaturan fitur, lalu coba lagi."
    status.empty(); bar.empty(); placeholder.empty()

table = st.session_state.get("table")
error_text = st.session_state.get("error")

if error_text:
    ui.banner("error", "Tidak ada lagu yang berhasil diproses", error_text)
    if st.button("Coba lagi"):
        reset()
        st.rerun()
    ui.section("Butuh bantuan?",
               "Pastikan playlist bersifat publik dan berisi video musik yang dapat diakses.")

elif table is None:
    ui.section("Tiga karakter, satu playlist",
               "Setiap lagu dikelompokkan berdasarkan ciri musiknya, dari genre yang paling mirip.")
    ui.character_cards(GENRES)

else:
    failed = st.session_state["failed"]
    total = len(table) + len(failed)
    result = predict_genres(bundle, audio_bundle, table)
    sources = result["sumber_fitur"].value_counts()
    exact = int(sources.drop(list(ESTIMATE_SOURCES), errors="ignore").sum())
    estimated = len(result) - exact
    ui.banner("success", f"{len(result)} lagu berhasil diproses",
              f"Dari {total} video • {exact} dikenali langsung • {estimated} diperkirakan")
    if failed:
        reasons = sorted({(r or "Tidak diketahui") for _, r in failed})
        ui.banner("warning", f"{len(failed)} video tidak diproses", " • ".join(reasons[:3]))
        with st.expander("Lihat rincian"):
            st.dataframe(
                pd.DataFrame([{"Judul video": v.title, "Channel": v.channel,
                               "Alasan": reason, "Link": v.url} for v, reason in failed]),
                column_config={"Link": st.column_config.LinkColumn(display_text="Buka")},
                hide_index=True, width="stretch",
            )
    if estimated:
        ui.banner("info", f"{estimated} lagu diperkirakan karena datanya tidak ditemukan",
                  "Perkiraan diambil dari lagu lain artis yang sama atau dari lagu lain di playlist ini, "
                  "jadi labelnya kurang pasti. Lihat kolom \"Sumber fitur\".")
    with st.expander("Rincian sumber fitur"):
        st.dataframe(sources.rename_axis("Sumber fitur").reset_index(name="Jumlah lagu"),
                     hide_index=True, width="stretch")

    ui.section("Ringkasan playlist", f"Distribusi dari {len(result)} lagu yang berhasil dianalisis.")
    left, right = st.columns(2)
    char_counts = [(character_label(g), int((result["genre_prediksi"] == g).sum())) for g in GENRES]
    left.markdown(ui.distribution_card("Karakter musik", char_counts, CHARACTER_COLORS),
                  unsafe_allow_html=True)
    moods = result["mood"].dropna()
    mood_counts = [(m, int((moods == m).sum())) for m in ui.MOOD_COLOR]
    right.markdown(ui.distribution_card("Mood", mood_counts, ui.MOOD_COLOR), unsafe_allow_html=True)
    if len(moods) < len(result):
        right.caption(f"{len(result) - len(moods)} lagu hanya punya tempo, loudness, dan durasi, jadi mood-nya tidak "
                      "bisa dihitung.")

    ui.section("Peta playlist",
               "Setiap titik adalah satu lagu: makin ke kanan makin keras, makin ke kiri makin tenang, "
               "makin ke atas makin ceria, makin ke bawah makin sedih. Arahkan kursor ke titik untuk "
               "melihat datanya, klik untuk membuka videonya.")
    chart, hidden = ui.playlist_map(result, GENRES)
    if chart is None:
        ui.banner("info", "Peta belum bisa ditampilkan",
                  "Lagu-lagu ini tidak punya nilai energy dan valence.")
    else:
        st.altair_chart(chart, width="stretch")
        if hidden:
            st.caption(f"{hidden} lagu tidak ditampilkan karena hanya punya tempo, loudness, dan durasi "
                       "(tanpa energy dan valence).")

    ui.section("Daftar lagu", "Hasil dikelompokkan menurut karakter musik.")
    columns = {
        "judul_video": "Judul video",
        "lagu_dikenali": "Lagu dikenali",
        "artis": "Artis",
        "mood": "Mood",
        "genre_prediksi": "Genre terdekat",
        "peluang": "Kemiripan",
        "sumber_fitur": "Sumber fitur",
        "url": "Link",
    }
    column_config = {
        "Kemiripan": st.column_config.ProgressColumn(
            min_value=0.0, max_value=1.0, format="%.2f",
            help="Peluang kelas terdekat menurut model. Nilai rendah berarti lagu tidak mirip "
                 "dengan salah satu genre secara jelas."),
        "Link": st.column_config.LinkColumn(display_text="Buka"),
    }
    groups = [g for g in GENRES if (result["genre_prediksi"] == g).any()]
    labels = [f"{ui.CHARACTER_STYLE[g]['name']}  {(result['genre_prediksi'] == g).sum()}" for g in groups]
    for tab, genre in zip(st.tabs(labels), groups):
        with tab:
            rows = result[result["genre_prediksi"] == genre].sort_values("peluang", ascending=False)
            st.dataframe(rows.reindex(columns=list(columns)).rename(columns=columns),
                         column_config=column_config, hide_index=True, width="stretch")
            st.caption(f"Menampilkan {len(rows)} lagu {ui.CHARACTER_STYLE[genre]['name']}.")

    st.write("")
    st.download_button(
        "Unduh hasil (CSV)",
        result.drop(columns=["tempo_dataset", "loudness_dataset", "duration_ms_dataset"],
                    errors="ignore").to_csv(index=False).encode("utf-8"),
        file_name="hasil_genre_playlist.csv", mime="text/csv", icon=":material/download:",
    )

st.write("")
with st.expander("Tentang aplikasi"):
    st.markdown(f"""
**Sumber fitur.** Model membutuhkan 10 fitur audio Spotify. Aplikasi tidak mengunduh audio.
Judul video dibaca dalam beberapa bentuk ("Artis - Lagu", "Lagu - Artis", dan channel sebagai
artis), lalu fitur dicari berurutan dari yang paling pasti:
1. **Dataset Spotify.** Judul + artis dicocokkan ke Spotify Tracks Dataset (skor kemiripan minimal
   {MATCH_THRESHOLD}); kesepuluh fitur diambil dari dataset.
2. **ReccoBeats.** Kesepuluh fitur lagu tersebut dari API ReccoBeats (skala sama dengan Spotify).
3. **Profil artis dataset.** Jika lagunya tidak ada tetapi artisnya ada di dataset, dipakai
   rata-rata fitur lagu-lagu artis tersebut.
4. **Deezer.** Tempo (`bpm`), loudness (`gain`), dan durasi lagu dari API Deezer, untuk model
   cadangan 3 fitur (akurasi uji {ui.decimal(audio_bundle["test_accuracy"], 3)}, dibanding
   {ui.decimal(bundle["test_accuracy"], 3)} untuk model 10 fitur).
5. **Profil artis Deezer.** Rata-rata tempo, gain, dan durasi lagu-lagu artis di Deezer.
6. **Perkiraan dari playlist.** Jika lagu dan artisnya tidak dikenal sama sekali, dipakai rata-rata
   fitur lagu lain yang ditemukan di playlist yang sama, karena isi playlist biasanya sejenis.
7. **Perkiraan kasar.** Jika tidak ada satu pun lagu di playlist yang dikenali, dipakai median tempo
   dan loudness dataset dengan durasi video.

Langkah 3, 5, 6, dan 7 adalah perkiraan, bukan data lagu itu sendiri.

**Label karakter.** Model dilatih untuk 3 genre yang karakternya sangat berbeda, jadi setiap lagu
diberi label sesuai genre terdekatnya: {"; ".join(f"{g} → {character_label(g)}" for g in bundle["genres"])}.
Ini bukan pengukuran mood sungguhan: lagu pop yang paling mirip salsa akan berlabel
"{character_label("salsa")}". Kolom "Kemiripan" menunjukkan seberapa yakin model.

**Mood** dihitung dari valence dan energy (model sirkumpleks Russell, batas 0,5):
senang/bersemangat (valence dan energy tinggi), santai/damai (valence tinggi, energy rendah),
sedih/melankolis (keduanya rendah), dan tegang/marah (valence rendah, energy tinggi). Mood tidak
tersedia untuk lagu yang hanya punya fitur audio, karena valence dan energy tidak bisa dihitung
dari audio.

**Batasan.** Pencarian ReccoBeats dan Deezer bisa salah memilih versi lagu (misalnya versi live
atau remix dengan judul sama). Nilai `gain` Deezer tidak dihitung dengan cara yang sama seperti
loudness Spotify, dan sebagian lagu di Deezer tidak punya nilai bpm, sehingga prediksi model 3 fitur
kurang akurat.
""")

ui.footer()
