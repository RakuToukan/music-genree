from pathlib import Path

import pandas as pd
import streamlit as st

from src.audio_features import extract_tempo_loudness
from src.matching import MATCH_THRESHOLD, TrackMatcher
from src import ui
from src.playlist import MAX_VIDEOS, PlaylistError, fetch_playlist, playlist_id
from src.predict import (SOURCE_AUDIO_ONLY, SOURCE_ONLINE, build_feature_table, character_label,
                         extraction_error, load_bundle, predict_genres)
from src.reccobeats import find_track_features

APP_DIR = Path(__file__).parent

st.set_page_config(page_title="Pengelompok Karakter Musik", page_icon=":musical_note:", layout="wide")


@st.cache_resource(show_spinner="Memuat model dan dataset...")
def load_resources():
    bundle = load_bundle(APP_DIR / "model" / "model_terbaik.joblib")
    audio_bundle = load_bundle(APP_DIR / "model" / "model_3fitur.joblib")
    matcher = TrackMatcher(pd.read_parquet(APP_DIR / "data" / "lookup.parquet"))
    return bundle, audio_bundle, matcher


@st.cache_data(show_spinner=False, max_entries=1000)
def cached_extract(url, duration_s):
    return extract_tempo_loudness(url, duration_s)


def skip_extract(url, duration_s):
    return None


@st.cache_data(show_spinner=False, max_entries=2000, ttl=24 * 3600)
def _cached_online(artist, song):
    return find_track_features(artist, song)


def lookup_online(artist, song):
    # A network problem with ReccoBeats should not stop the playlist: fall back to audio features.
    try:
        return _cached_online(artist, song)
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
    use_audio = st.toggle(
        "Ekstraksi audio", value=True,
        help="Tempo dan loudness dihitung dari audio YouTube. Jika dimatikan, proses jauh lebih cepat, "
             "tetapi lagu yang tidak ditemukan di mana pun tidak bisa diproses.",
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
clicked = col_button.button("Proses", type="primary", disabled=not url, use_container_width=True)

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
            videos, matcher, cached_extract if use_audio else skip_extract,
            lookup_online=lookup_online if use_online else None, on_progress=show_progress,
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
    audio_only = int((result["sumber_fitur"] == SOURCE_AUDIO_ONLY).sum())
    online = int((result["sumber_fitur"] == SOURCE_ONLINE).sum())
    ui.banner("success", f"{len(result)} lagu berhasil diproses",
              f"Dari {total} video • Dataset: {len(result) - online - audio_only} • "
              f"ReccoBeats: {online} • Audio saja: {audio_only}")
    if failed:
        reasons = sorted({(r or "Tidak diketahui") for _, r in failed})
        ui.banner("warning", f"{len(failed)} video tidak diproses", " • ".join(reasons[:3]))
        with st.expander("Lihat rincian"):
            st.dataframe(
                pd.DataFrame([{"Judul video": v.title, "Channel": v.channel,
                               "Alasan": reason, "Link": v.url} for v, reason in failed]),
                column_config={"Link": st.column_config.LinkColumn(display_text="Buka")},
                hide_index=True, use_container_width=True,
            )
    if audio_only:
        ui.banner("info", f"{audio_only} lagu hanya diprediksi dari fitur audio",
                  f"Tidak ditemukan di dataset maupun ReccoBeats; akurasi uji model 3 fitur "
                  f"{audio_bundle['test_accuracy']:.3f} dan mood tidak bisa dihitung.")

    ui.section("Ringkasan playlist", f"Distribusi dari {len(result)} lagu yang berhasil dianalisis.")
    left, right = st.columns(2)
    char_counts = [(character_label(g), int((result["genre_prediksi"] == g).sum())) for g in GENRES]
    left.markdown(ui.distribution_card("Karakter musik", char_counts, CHARACTER_COLORS),
                  unsafe_allow_html=True)
    moods = result["mood"].dropna()
    mood_counts = [(m, int((moods == m).sum())) for m in ui.MOOD_COLOR]
    right.markdown(ui.distribution_card("Mood", mood_counts, ui.MOOD_COLOR), unsafe_allow_html=True)
    if len(moods) < len(result):
        right.caption(f"{len(result) - len(moods)} lagu hanya punya fitur audio, jadi mood-nya tidak "
                      "bisa dihitung.")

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
                         column_config=column_config, hide_index=True, use_container_width=True)
            st.caption(f"Menampilkan {len(rows)} lagu {ui.CHARACTER_STYLE[genre]['name']}.")

    error = extraction_error(result)
    extracted = int((result["sumber_fitur"] == "ekstraksi + dataset").sum())
    ui.section("Kualitas ekstraksi audio",
               f"Selisih rata-rata (MAE) nilai ekstraksi terhadap nilai Spotify, dari {extracted} lagu "
               "yang audionya berhasil diproses.")
    if error is None:
        ui.banner("info", "Belum ada data kualitas ekstraksi",
                  "Tidak ada lagu dari dataset yang audionya berhasil diekstraksi.")
    else:
        for col, (label, value) in zip(st.columns(3), [
            ("Audio diekstraksi", f"{error['n']} lagu"),
            ("Selisih tempo", f"{error['tempo']:.1f} BPM"),
            ("Selisih loudness", f"{error['loudness']:.2f} dB"),
        ]):
            col.markdown(ui.metric_card(label, value), unsafe_allow_html=True)

    reasons = pd.concat([result["alasan_gagal_ekstraksi"].dropna(),
                         pd.Series([r for _, r in failed if r and not r.startswith("Tidak ditemukan")],
                                   dtype=object)])
    if not reasons.empty:
        with st.expander(f"Alasan ekstraksi audio gagal ({len(reasons)} lagu)"):
            st.dataframe(reasons.value_counts().rename_axis("Alasan").reset_index(name="Jumlah lagu"),
                         hide_index=True, use_container_width=True)
            if reasons.str.contains("bot|Sign in", case=False).any():
                st.caption("YouTube meminta verifikasi bot. Ini biasanya terjadi di server cloud karena "
                           "YouTube memblokir alamat IP pusat data; jalankan aplikasi di komputer "
                           "sendiri agar ekstraksi audio berfungsi.")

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
**Sumber fitur.** Model membutuhkan 10 fitur audio Spotify. Untuk setiap video:
1. **Dataset.** Judul video dibersihkan (misalnya "(Official Video)" dihapus), lalu dicocokkan ke
   judul + artis di Spotify Tracks Dataset (skor kemiripan minimal {MATCH_THRESHOLD}). Tujuh fitur
   diambil dari dataset; `tempo` (librosa) dan `loudness` (LUFS, pyloudnorm) dihitung dari potongan
   audio 60 detik, atau diambil dari dataset jika ekstraksi gagal; `duration_ms` dari durasi video.
2. **ReccoBeats.** Jika tidak ada di dataset, judul dicari di API ReccoBeats dan hasilnya disaring
   berdasarkan nama artis. Kesepuluh fitur diambil dari sana dengan skala yang sama seperti Spotify.
3. **Audio saja.** Jika tidak ditemukan di keduanya, lagu diprediksi dengan model cadangan yang
   hanya memakai tempo, loudness, dan durasi (akurasi uji {audio_bundle["test_accuracy"]:.3f},
   dibanding {bundle["test_accuracy"]:.3f} untuk model 10 fitur).

Lagu dilewati hanya jika ketiga langkah gagal.

**Label karakter.** Model dilatih untuk 3 genre yang karakternya sangat berbeda, jadi setiap lagu
diberi label sesuai genre terdekatnya: {"; ".join(f"{g} → {character_label(g)}" for g in bundle["genres"])}.
Ini bukan pengukuran mood sungguhan: lagu pop yang paling mirip salsa akan berlabel
"{character_label("salsa")}". Kolom "Kemiripan" menunjukkan seberapa yakin model.

**Mood** dihitung dari valence dan energy (model sirkumpleks Russell, batas 0,5):
senang/bersemangat (valence dan energy tinggi), santai/damai (valence tinggi, energy rendah),
sedih/melankolis (keduanya rendah), dan tegang/marah (valence rendah, energy tinggi). Mood tidak
tersedia untuk lagu yang hanya punya fitur audio, karena valence dan energy tidak bisa dihitung
dari audio.

**Batasan.** Pencarian ReccoBeats bisa salah memilih versi lagu (misalnya versi live atau remix
dengan judul sama). Tempo hasil librosa kadang setengah atau dua kali tempo sebenarnya, loudness YouTube
biasanya lebih rendah karena volumenya dinormalkan, dan video bisa berbeda versi dengan rekaman di
Spotify.
""")

ui.footer()
