# Mesin Pencari Makalah Multi-Field (BM25F) & Evaluasi Kuesioner A/B (20 Responden)

Proyek UAS Information Retrieval: mesin pencari makalah ilmiah berbasis **SQLite + Inverted Index + BM25F** yang mencari dan me-ranking dokumen pada seluruh field (`title`, `authors`, `categories`, `year`, `abstract`), dibandingkan secara *blind A/B evaluation* terhadap baseline TF-IDF abstrak menggunakan kuesioner evaluasi hasil pencarian dari minimal 20 responden.

## Struktur Berkas

- `fetch_papers.py` — Pengambil korpus nyata arXiv (`cs.IR`, `cs.CL`, `cs.LG`, `cs.CV`) ke `data/papers.csv`.
- `search_engine.py` — Penyimpanan SQLite, preprocessing field-aware, inverted index, ranking **BM25F Multi-Field** (`Daftar B`), baseline **TF-IDF Abstrak** (`Daftar A`), dan evaluator kuesioner (`evaluate_questionnaire` + uji Wilcoxon).
- `app.py` — Aplikasi web ringan (Python stdlib, port `8000`) berisi tab pencarian, **Kuesioner Evaluasi Hasil Pencarian Abstrak Makalah** sesuai template 2 halaman (lengkap tombol **Cetak / PDF**), dan dashboard hasil evaluasi.
- `UAS_IR_Mesin_Pencari_Makalah.ipynb` — Notebook laporan dan demonstrasi lengkap (siap dijalankan ulang).
- `data/papers.csv` & `data/papers.sqlite` — Korpus 154 makalah arXiv.
- `data/eval_queries.json` — 5 query uji A/B (`Q01`–`Q05`) lengkap dengan maksud pencarian dan Top-5 `list_a` & `list_b`.
- `data/questionnaire_responses.csv` — Berkas penampung jawaban responden asli (teman sekelas).
- `data/questionnaire_responses_sample.csv` — Simulasi 20 responden (`DEMO_R01`–`DEMO_R20`) untuk verifikasi pipeline evaluasi.

## Cara Menjalankan

### 1. Uji Engine & Jalankan Aplikasi Web
```bash
python search_engine.py
python app.py
```
Buka `http://127.0.0.1:8000` di browser:
- **Tab 1 (Pencarian Makalah)**: pilih model **BM25F Multi-Field** atau **Baseline TF-IDF Abstrak**, lalu cari berdasarkan `Semua Field`, `Judul`, `Penulis`, `Abstrak`, `Kategori`, atau `Tahun`.
- **Tab 2 (Kuesioner Evaluasi 20 Responden)**: mengikuti template resmi 2 halaman (*Profil responden*, *Penilaian Daftar A*, *Penilaian Daftar B* dengan skala `1–5` + `TM`, serta *Perbandingan kedua daftar* Q5 & Q6). Klik **Cetak / PDF** bila ingin membagikan versi cetak. Untuk membuka akses ke teman sekelas di Wi-Fi yang sama:
  - PowerShell: `$env:HOST="0.0.0.0"; python app.py`
  - Lalu bagikan alamat IP lokal Anda (`http://<IP-LOKAL>:8000`).
- **Tab 3 (Hasil Evaluasi)**: lihat statistik rata-rata, SD, `% Setuju`, `TM`, `Delta (B - A)`, uji Wilcoxon p-value, distribusi preferensi (Q5), profil responden (Q1–Q2), dan alasan kualitatif (Q6).

### 2. Format CSV Jika Memakai Google Form
Jika mengumpulkan lewat Google Form, ekspor hasilnya ke `data/questionnaire_responses.csv` dengan kolom persis:
```
respondent_id,respondent_name,query_id,query_text,search_freq,topic_familiarity,a_s1,a_s2,a_s3,a_s4,a_s5,a_s6,b_s1,b_s2,b_s3,b_s4,b_s5,b_s6,preference,reason,timestamp
```
Nilai `a_s1`–`b_s6` harus `1`, `2`, `3`, `4`, `5`, atau `TM`.

### 3. Mengambil Ulang Korpus arXiv
```bash
python fetch_papers.py
```
