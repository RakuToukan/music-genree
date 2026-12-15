# Pengelompok Karakter Musik dari Playlist YouTube

Aplikasi Streamlit yang mengelompokkan lagu dari playlist YouTube berdasarkan karakter musik
(genre terdekat: classical, grindcore, atau salsa) dan mood, menggunakan model Random Forest
terbaik dari Notebook 2.

## Cara kerja

1. Judul, channel, dan durasi video dibaca dari playlist dengan `yt-dlp`.
2. Fitur dicari tanpa mengunduh audio, dari yang paling pasti. Judul dibaca dalam beberapa bentuk
   ("Artis - Lagu", "Lagu - Artis", channel sebagai artis), dan beberapa video dicari bersamaan.
   1. **Dataset Spotify** (`data/lookup.parquet`): 10 fitur lagu.
   2. **ReccoBeats** (`https://api.reccobeats.com/v1`, tanpa API key): 10 fitur lagu.
   3. **Profil artis dataset:** rata-rata 10 fitur lagu-lagu artis yang sama di dataset.
   4. **Deezer** (`https://api.deezer.com`, tanpa API key): tempo, gain, dan durasi lagu untuk model
      cadangan 3 fitur (`model/model_3fitur.joblib`).
   5. **Profil artis Deezer:** rata-rata tempo, gain, dan durasi lagu-lagu artis di Deezer.
   6. **Perkiraan dari playlist:** rata-rata fitur lagu lain di playlist yang dikenali langsung.
   7. **Perkiraan kasar:** median tempo dan loudness dataset dengan durasi video.
   Langkah 3, 5, 6, dan 7 adalah perkiraan dan ditandai di kolom "Sumber fitur".
3. Setiap lagu diberi genre terdekat (tanpa ambang) dengan label karakter:
   classical → Tenang / akustik, grindcore → Keras / agresif, salsa → Ceria / dansa.
4. Mood dihitung dari valence dan energy (model sirkumpleks Russell, batas 0,5): Senang /
   bersemangat, Santai / damai, Sedih / melankolis, Tegang / marah. Mood tidak tersedia untuk lagu
   yang hanya punya fitur audio.

## Menjalankan di komputer sendiri

Dari folder `genre-app`, di PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di http://localhost:8501.

## Memperbarui model

Jalankan ulang Notebook 2 sampai sel **Ekspor Model untuk Aplikasi Streamlit**, lalu salin
`model_terbaik.joblib` dan `model_3fitur.joblib` ke `model/` dan `lookup.parquet` ke `data/`. Versi scikit-learn saat
menjalankan notebook harus sama dengan versi di `requirements.txt` (1.10.0). Jika berbeda, ubah
versi di `requirements.txt` agar sama.

## Deploy ke Streamlit Community Cloud

1. Unggah isi folder `genre-app` ke repository GitHub (termasuk `model/` dan `data/`).
2. Buka https://share.streamlit.io, pilih **Create app**, pilih repository, dan isi
   **Main file path** dengan `app.py`.
3. Di **Advanced settings**, pilih Python 3.13.
4. (Opsional) Jika YouTube memblokir `yt-dlp` dari server, buat API key YouTube Data API v3 di
   Google Cloud Console, lalu isi di **Settings → Secrets**:

   ```toml
   YOUTUBE_API_KEY = "isi-api-key"
   ```

   Untuk menjalankan lokal dengan API key, simpan baris yang sama di `.streamlit/secrets.toml`.
   File ini tidak boleh di-commit.

## Batasan

- ReccoBeats tidak mencantumkan batas permintaan, dan dokumentasinya tidak menyatakan nilainya
  setara Spotify (pada lagu yang dicek, nilainya identik). Pencarian bisa memilih versi lagu lain
  dengan judul dan artis sama (live, remix).
- Lagu yang tidak ditemukan di dataset maupun ReccoBeats hanya diprediksi dari 3 fitur Deezer.
  Nilai `gain` Deezer tidak dihitung dengan cara yang sama seperti loudness Spotify, dan sebagian
  lagu tidak punya nilai bpm. Akurasi uji model ini 0,797 (model 10 fitur 0,966), dan pada data
  Deezer hasilnya bisa lebih buruk karena nilainya berbeda dari nilai Spotify saat pelatihan.
- Lagu yang diperkirakan (profil artis atau playlist) belum tentu sesuai dengan lagu aslinya;
  perkiraan playlist mengandalkan isi playlist yang sejenis.
- Label karakter adalah genre terdekat, bukan pengukuran mood sungguhan: lagu pop yang paling
  mirip salsa berlabel "Ceria / dansa".
