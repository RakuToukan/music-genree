# Pengelompok Genre Musik dari Playlist YouTube

Aplikasi Streamlit yang mengelompokkan lagu dari playlist YouTube ke genre classical, grindcore,
atau salsa menggunakan model Random Forest terbaik dari Notebook 2.

## Cara kerja

1. Judul, channel, dan durasi video dibaca dari playlist dengan `yt-dlp`.
2. Judul dibersihkan lalu dicocokkan ke Spotify Tracks Dataset (`data/lookup.parquet`).
3. Untuk lagu yang cocok (model 10 fitur, `model/model_terbaik.joblib`):
   - `duration_ms` diambil dari durasi video;
   - `tempo` (librosa) dan `loudness` (LUFS, pyloudnorm) dihitung dari potongan audio 60 detik;
   - tujuh fitur lain diambil dari dataset.
   Jika ekstraksi audio gagal, tempo dan loudness memakai nilai dataset.
4. Lagu yang tidak ada di dataset diprediksi dengan model cadangan yang hanya memakai tempo,
   loudness, dan durasi (`model/model_3fitur.joblib`). Lagu dilewati hanya jika tidak ada di
   dataset dan audionya juga gagal diunduh.
5. Model memprediksi genre. Lagu dengan peluang di bawah ambang diberi label
   "Tidak yakin / di luar 3 genre".

## Menjalankan di komputer sendiri

Dari folder `genre-app`, di PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi terbuka di http://localhost:8501. ffmpeg tidak perlu dipasang terpisah karena sudah
disediakan paket `imageio-ffmpeg`.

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

- Lagu yang tidak ada di dataset hanya diprediksi dari 3 fitur. Akurasi uji model ini 0,797
  (model 10 fitur 0,966), dan pada audio YouTube hasilnya lebih buruk lagi karena nilai ekstraksi
  berbeda dari nilai Spotify yang dipakai saat pelatihan.
- Model hanya mengenal 3 genre. Lagu bergenre lain sering tetap diprediksi dengan peluang tinggi
  (misalnya lagu pop banyak masuk salsa), sehingga ambang keyakinan hanya menyaring sebagian.
  Kolom "Genre di dataset" ditampilkan sebagai pembanding.
- Nilai ekstraksi berbeda dari nilai Spotify: tempo librosa bisa setengah atau dua kali lipat,
  dan loudness YouTube umumnya lebih rendah karena YouTube menormalkan volume. Selisihnya
  ditampilkan di bagian "Kualitas ekstraksi audio".
- Sebagian video tidak bisa diunduh (dibatasi wilayah atau pemilik). Lagu ini memakai tempo dan
  loudness dari dataset.
- Mengunduh audio YouTube bertentangan dengan ketentuan layanan YouTube; aplikasi ini hanya untuk
  keperluan akademik.
