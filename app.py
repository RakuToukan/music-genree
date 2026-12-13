from pathlib import Path

import pandas as pd
import streamlit as st

from src.audio_features import extract_tempo_loudness
from src.matching import MATCH_THRESHOLD, TrackMatcher
from src.playlist import MAX_VIDEOS, PlaylistError, fetch_playlist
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

with st.sidebar:
    st.header("Model")
    for label, b in [("Model utama (10 fitur)", bundle),
                     ("Model cadangan (3 fitur audio)", audio_bundle)]:
        st.write(f"**{label}**  \n{b['name']}")
        col1, col2 = st.columns(2)
        col1.metric("Akurasi uji", f"{b['test_accuracy']:.3f}")
        col2.metric("Macro-F1 uji", f"{b['test_macro_f1']:.3f}")
    st.write("**Label karakter**")
    st.markdown("\n".join(f"- {character_label(g)} ← {g}" for g in bundle["genres"]))

    st.header("Pengaturan")
    use_online = st.toggle(
        "Cari fitur di ReccoBeats", value=True,
        help="Untuk lagu yang tidak ada di dataset, 10 fitur diambil dari API ReccoBeats "
             "(tanpa API key, skala sama dengan Spotify).",
    )
    use_audio = st.toggle(
        "Ekstraksi tempo dan loudness dari audio", value=True,
        help="Jika dimatikan, proses jauh lebih cepat: lagu dari dataset memakai tempo dan loudness "
             "dataset, dan lagu yang tidak ditemukan di mana pun tidak bisa diproses.",
    )
    limit = st.number_input("Maksimal video diproses", 1, MAX_VIDEOS, 20)

st.title("Pengelompok Karakter Musik dari Playlist YouTube")
st.caption(
    "Tempel link playlist YouTube. Setiap lagu diberi label karakter dari genre terdekatnya "
    "(classical, grindcore, atau salsa), ditambah mood dari valence dan energy. Fitur diambil dari "
    "Spotify Tracks Dataset atau ReccoBeats. Aplikasi ini hanya untuk keperluan akademik."
)

url = st.text_input("Link playlist YouTube", placeholder="https://www.youtube.com/playlist?list=...")

if st.button("Proses", type="primary", disabled=not url.strip()):
    progress = st.progress(0.0, text="Membaca playlist...")
    try:
        videos = fetch_playlist(url.strip(), int(limit), youtube_api_key())
    except PlaylistError as err:
        progress.empty()
        st.error(str(err))
        st.stop()

    def show_progress(i, total, title):
        progress.progress(i / total, text=f"Memproses {i}/{total}: {title}")

    table, failed = build_feature_table(
        videos, matcher, cached_extract if use_audio else skip_extract,
        lookup_online=lookup_online if use_online else None, on_progress=show_progress,
    )
    progress.empty()
    st.session_state["table"] = table
    st.session_state["failed"] = failed

table = st.session_state.get("table")
if table is not None:
    failed = st.session_state["failed"]
    total = len(table) + len(failed)

    if failed:
        st.warning(
            f"{len(failed)} dari {total} lagu tidak bisa diproses: tidak ditemukan di dataset maupun "
            "ReccoBeats, dan fitur audionya tidak tersedia (ekstraksi dimatikan atau gagal)."
        )
        with st.expander("Daftar lagu yang tidak bisa diproses"):
            st.dataframe(
                pd.DataFrame([{"Judul video": v.title, "Channel": v.channel,
                               "Alasan": reason, "Link": v.url}
                              for v, reason in failed]),
                column_config={"Link": st.column_config.LinkColumn(display_text="Buka")},
                hide_index=True, use_container_width=True,
            )
    if table.empty:
        st.error("Tidak ada satu pun lagu di playlist ini yang bisa diproses.")
        st.stop()

    result = predict_genres(bundle, audio_bundle, table)
    audio_only = (result["sumber_fitur"] == SOURCE_AUDIO_ONLY).sum()
    online = (result["sumber_fitur"] == SOURCE_ONLINE).sum()
    st.success(f"{len(result)} dari {total} lagu berhasil dikelompokkan "
               f"({len(result) - online - audio_only} dari dataset, {online} dari ReccoBeats, "
               f"{audio_only} hanya dari audio).")
    if audio_only:
        st.info(
            f"{audio_only} lagu tidak ditemukan di dataset maupun ReccoBeats, jadi diprediksi hanya dari "
            f"tempo, loudness, dan durasi (akurasi uji model ini {audio_bundle['test_accuracy']:.3f}, "
            f"lebih rendah dari model 10 fitur {bundle['test_accuracy']:.3f}). Mood lagu ini tidak "
            "bisa dihitung."
        )

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("Karakter musik")
        st.bar_chart(result["karakter"].value_counts(), horizontal=True)
    with chart_right:
        st.subheader("Mood (valence × energy)")
        moods = result["mood"].dropna()
        if moods.empty:
            st.caption("Mood butuh valence dan energy, yang tidak tersedia untuk lagu-lagu ini.")
        else:
            st.bar_chart(moods.value_counts(), horizontal=True)
            if len(moods) < len(result):
                st.caption(f"{len(result) - len(moods)} lagu hanya punya fitur audio, jadi mood-nya "
                           "tidak bisa dihitung.")

    columns = {
        "judul_video": "Judul video",
        "lagu_dikenali": "Lagu dikenali",
        "artis": "Artis",
        "mood": "Mood",
        "genre_prediksi": "Genre terdekat",
        "peluang": "Kemiripan",
        "genre_dataset": "Genre di dataset",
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
    groups = [g for g in bundle["genres"] if (result["genre_prediksi"] == g).any()]
    labels = [f"{character_label(g)} ({(result['genre_prediksi'] == g).sum()})" for g in groups]
    for tab, genre in zip(st.tabs(labels), groups):
        with tab:
            rows = result[result["genre_prediksi"] == genre].sort_values("peluang", ascending=False)
            st.dataframe(rows.reindex(columns=list(columns)).rename(columns=columns),
                         column_config=column_config,
                         hide_index=True, use_container_width=True)

    error = extraction_error(result)
    st.subheader("Kualitas ekstraksi audio")
    if error is None:
        st.info("Tidak ada lagu dari dataset yang audionya berhasil diekstraksi, jadi selisihnya tidak bisa dihitung.")
    else:
        st.caption(
            f"Selisih rata-rata (MAE) nilai ekstraksi terhadap nilai Spotify di dataset, "
            f"dari {error['n']} lagu yang audionya berhasil diproses."
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Tempo", f"{error['tempo']:.1f} BPM")
        c2.metric("Loudness", f"{error['loudness']:.2f} dB")
        c3.metric("Durasi", f"{error['durasi_detik']:.1f} detik")
        fallback = (result["sumber_fitur"] == "fitur dataset").sum()
        if use_audio and fallback:
            st.caption(f"{fallback} lagu gagal diekstraksi dan memakai tempo dan loudness dari dataset.")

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

    st.download_button(
        "Unduh hasil (CSV)",
        result.drop(columns=["tempo_dataset", "loudness_dataset", "duration_ms_dataset"],
                    errors="ignore")
              .to_csv(index=False).encode("utf-8"),
        file_name="hasil_genre_playlist.csv", mime="text/csv",
    )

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
