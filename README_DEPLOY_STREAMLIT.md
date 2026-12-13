# Panduan Deploy Streamlit Community Cloud Private App (Anti-OOM < 1 GB RAM)

Aplikasi web ini merupakan antarmuka produksi **Kelompok 2 Kelas H7C.5 (`H7C.5-2`)** untuk topik *"Pemahaman Produk dan Pelanggan untuk Pencarian, RAG & Rekomendasi E-Commerce (Studi Kasus: Nibras House Surabaya)"*.

## 1. Fitur Keamanan Lapis Ganda (Double Access Control)
1. **Lapis 1 - Streamlit Community Cloud Private App**: repositori GitHub di-set **Private**, lalu visibilitas aplikasi di `share.streamlit.io` di-set **Private** sehingga hanya akun dosen pengampu dan 5 anggota kelompok yang dapat membuka URL.
2. **Lapis 2 - In-App Authentication (`app.py`)**: gerbang login `APP_USERNAME` dan `APP_PASSWORD` dibaca dari `st.secrets` menggunakan `hmac.compare_digest` (fail-closed tanpa kredensial *hardcode*).

## 2. Arsitektur Anti-OOM (< 1 GB RAM), Offline FAISS RAG & Opsional Gemini REST
- `tensorflow` tidak diimpor saat startup modul (`server_engine.py`).
- Startup hanya memuat katalog 251 produk Nibras, 71 foto gerai lokal terkompresi, JSON evaluasi, dan profil warna CIELAB lalu menjalankan `gc.collect()` (< 250 MB RSS).
- Indeks FAISS IndexFlatIP, model `SVM RBF`, `Spherical vMF-IDEC (Subakti 2022) W_enc`, `Native Price K-Means++`, dan `Condition-CNN .onnx` dimuat secara **lazy** per tab.
- Asisten Belanja Tab 3 berjalan 100% offline berbasis **FAISS IndexFlatIP + BM25 Adaptive RRF (k=60)**, serta mendukung integrasi opsional **Gemini API (Vision Assist, Review Insight, dan Generative RAG)** via REST murni (`urllib.request`, tanpa SDK berat) menggunakan `GEMINI_API_KEY` dan `GEMINI_MODEL` di Secrets, dengan auto-fallback mulus ke mode offline bila key kosong atau kuota habis.
- Tab 5 memisahkan secara eksplisit **Juara Benchmark Jurnal per Modalitas** (`A4 Gambar 92,13%`, `A5 Numerik 98,85%`, `A5 Teks 84,57%`, `A3 Dokumen AG News ACC=88,76%`) dan **Engine Produksi & Koneksi 16 Model M01-M16 (Tab 1-4)**.

## 3. Langkah Deploy ke GitHub Private & Streamlit Community Cloud
1. Pastikan kode ter-push ke repositori GitHub Private `muhardan/nibras-ai-h7c5-2` (branch `main`, berkas utama `app.py`).
2. Buka `share.streamlit.io` -> **Create app**:
   - Repository: `muhardan/nibras-ai-h7c5-2`
   - Branch: `main`
   - Main file path: `app.py`
   - Buka **Advanced settings** -> isi **Secrets**:
     ```toml
     APP_USERNAME = "kelompok_h7c5_2"
     APP_PASSWORD = "<buat-password-kuat-anda>"
     GEMINI_API_KEY = "<opsional-api-key-google-ai-studio>"
     GEMINI_MODEL = "gemini-2.5-flash"
     ```
3. Klik **Deploy**, verifikasi 5 tab interaktif, lalu ubah **Settings -> Sharing -> Make private** dan undang email dosen pengampu serta seluruh anggota kelompok.
