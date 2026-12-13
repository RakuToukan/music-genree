from pathlib import Path

import pandas as pd
import streamlit as st

from src.audio_features import extract_tempo_loudness
from src.matching import MATCH_THRESHOLD, TrackMatcher
from src.playlist import MAX_VIDEOS, PlaylistError, fetch_playlist
from src.predict import (SOURCE_AUDIO_ONLY, SOURCE_EXTRACTED, UNSURE_LABEL, build_feature_table,
                         extraction_error, load_bundle, predict_genres)

APP_DIR = Path(__file__).parent

st.set_page_config(page_title="Pengelompok Genre Playlist", page_icon=":musical_note:", layout="wide")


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


def youtube_api_key():
    try:
        return st.secrets.get("YOUTUBE_API_KEY")
    except FileNotFoundError:  # no secrets.toml when running locally
        return None


bundle, audio_bundle, matcher = load_resources()

with st.sidebar:
    st.header("Model")
    for label, b in [("Lagu ada di dataset (10 fitur)", bundle),
                     ("Lagu tidak ada di dataset (3 fitur)", audio_bundle)]:
        st.write(f"**{label}**  \n{b['name']}")
        col1, col2 = st.columns(2)
        col1.metric("Akurasi uji", f"{b['test_accuracy']:.3f}")
        col2.metric("Macro-F1 uji", f"{b['test_macro_f1']:.3f}")
    st.write("Genre yang dikenali: " + ", ".join(bundle["genres"]))

    st.header("Pengaturan")
    threshold = st.slider(
        "Ambang keyakinan", 0.34, 0.95, 0.60, 0.01,
        help="Lagu dengan peluang tertinggi di bawah ambang diberi label tidak yakin.",
    )
    use_audio = st.toggle(
        "Ekstraksi tempo dan loudness dari audio", value=True,
        help="Jika dimatikan, proses jauh lebih cepat: tempo dan loudness memakai nilai dataset, "
             "tetapi lagu yang tidak ada di dataset tidak bisa diproses.",
    )
    limit = st.number_input("Maksimal video diproses", 1, MAX_VIDEOS, 20)

st.title("Pengelompok Genre Musik dari Playlist YouTube")
st.caption(
    "Tempel link playlist YouTube. Lagu yang ada di Spotify Tracks Dataset diprediksi dengan 10 fitur; "
    "lagu lainnya diprediksi hanya dari tempo, loudness, dan durasi audionya. "
    "Aplikasi ini hanya untuk keperluan akademik."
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
        videos, matcher, cached_extract if use_audio else skip_extract, show_progress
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
            f"{len(failed)} dari {total} lagu tidak bisa diproses: tidak ada di dataset dan "
            "audionya gagal diunduh."
        )
        with st.expander("Daftar lagu yang tidak bisa diproses"):
            st.dataframe(
                pd.DataFrame([{"Judul video": v.title, "Channel": v.channel,
                               "Alasan": reason or "Ekstraksi audio dimatikan", "Link": v.url}
                              for v, reason in failed]),
                column_config={"Link": st.column_config.LinkColumn(display_text="Buka")},
                hide_index=True, use_container_width=True,
            )
    if table.empty:
        st.error("Tidak ada satu pun lagu di playlist ini yang bisa diproses.")
        st.stop()

    result = predict_genres(bundle, audio_bundle, table, threshold)
    audio_only = (result["sumber_fitur"] == SOURCE_AUDIO_ONLY).sum()
    st.success(f"{len(result)} dari {total} lagu berhasil dikelompokkan.")
    if audio_only:
        st.info(
            f"{audio_only} lagu tidak ada di dataset, jadi diprediksi hanya dari tempo, loudness, dan "
            f"durasi (akurasi uji model ini {audio_bundle['test_accuracy']:.3f}, lebih rendah dari "
            f"model 10 fitur {bundle['test_accuracy']:.3f})."
        )

    st.subheader("Jumlah lagu per genre")
    st.bar_chart(result["genre_prediksi"].value_counts(), horizontal=True)

    columns = {
        "judul_video": "Judul video",
        "lagu_dataset": "Lagu di dataset",
        "artis_dataset": "Artis",
        "peluang": "Peluang",
        "genre_dataset": "Genre di dataset",
        "sumber_fitur": "Sumber fitur",
        "url": "Link",
    }
    column_config = {
        "Peluang": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f"),
        "Link": st.column_config.LinkColumn(display_text="Buka"),
    }
    groups = [g for g in [*bundle["genres"], UNSURE_LABEL] if (result["genre_prediksi"] == g).any()]
    for tab, genre in zip(st.tabs([f"{g} ({(result['genre_prediksi'] == g).sum()})" for g in groups]),
                          groups):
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
                         pd.Series([r for _, r in failed if r], dtype=object)])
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
**Sumber fitur.** Model membutuhkan 10 fitur audio Spotify.
- `duration_ms` diambil dari durasi video YouTube.
- `tempo` (librosa) dan `loudness` (LUFS, pyloudnorm) dihitung dari potongan audio 60 detik.
  Jika ekstraksi gagal, nilainya diambil dari dataset.
- Tujuh fitur lain (danceability, energy, speechiness, acousticness, instrumentalness, liveness,
  valence) tidak bisa dihitung dari audio, sehingga diambil dari lagu yang cocok di dataset.

**Pencocokan.** Judul video dibersihkan (misalnya "(Official Video)" dihapus), lalu dicocokkan ke
judul + artis di dataset. Lagu dengan skor kemiripan di bawah {MATCH_THRESHOLD} dianggap tidak
ada di dataset.

**Lagu yang tidak ada di dataset** tetap diproses dengan model cadangan yang hanya memakai tempo,
loudness, dan durasi (akurasi uji {audio_bundle["test_accuracy"]:.3f}, dibanding
{bundle["test_accuracy"]:.3f} untuk model 10 fitur). Lagu dilewati hanya jika tidak ada di dataset
dan audionya juga gagal diunduh.

**Batasan.** Model hanya mengenal genre {", ".join(bundle["genres"])}, jadi lagu bergenre lain
tetap dimasukkan ke salah satunya, sering dengan peluang tinggi. Ambang keyakinan hanya menyaring
sebagian ke label "{UNSURE_LABEL}"; bandingkan dengan kolom "Genre di dataset". Tempo hasil librosa
kadang setengah atau dua kali tempo sebenarnya, loudness YouTube biasanya lebih rendah karena
volumenya dinormalkan, dan video bisa berbeda versi dengan rekaman di Spotify.
""")
