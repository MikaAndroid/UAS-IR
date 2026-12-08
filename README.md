# Mesin Pencari Makalah Multi-Field (BM25F) & Evaluasi 20 Responden

Proyek UAS Information Retrieval: mesin pencari makalah ilmiah berbasis **SQLite + Inverted Index + BM25F** yang mencari dan me-ranking dokumen pada seluruh field (`title`, `authors`, `categories`, `year`, `abstract`), lengkap dengan antarmuka web dan evaluasi **relevance judgement** minimal 20 responden.

## Struktur Berkas

- `fetch_papers.py` — Pengambil korpus nyata arXiv (`cs.IR`, `cs.CL`, `cs.LG`, `cs.CV`) ke `data/papers.csv`.
- `search_engine.py` — Penyimpanan SQLite, preprocessing field-aware, inverted index, ranking BM25F, dan evaluator (`P@5`, `Strict P@5`, `MAP@5`, `MRR`, `nDCG@5`, `Fleiss' Kappa`).
- `app.py` — Aplikasi web ringan (Python stdlib, port `8000`) untuk demo pencarian, pengisian kuesioner 20 responden, dan dashboard evaluasi.
- `UAS_IR_Mesin_Pencari_Makalah.ipynb` — Notebook laporan dan demonstrasi lengkap (siap dijalankan ulang).
- `data/papers.csv` & `data/papers.sqlite` — Korpus 154 makalah arXiv.
- `data/eval_queries.json` — 10 query uji beserta Top-5 makalah hasil retrieval.
- `data/relevance_judgements.csv` — Berkas penampung penilaian responden asli (teman sekelas).
- `data/relevance_judgements_sample.csv` — Simulasi 20 responden untuk verifikasi pipeline evaluasi.

## Cara Menjalankan

### 1. Uji Engine & Jalankan Aplikasi Web
```bash
python search_engine.py
python app.py
```
Buka `http://127.0.0.1:8000` di browser:
- **Tab 1 (Pencarian Makalah)**: cari berdasarkan semua field atau pilih `Judul`, `Penulis`, `Abstrak`, `Kategori`, `Tahun`.
- **Tab 2 (Kuesioner 20 Responden)**: isi Nama/NIM dan beri skor relevansi `0` (Tidak Relevan), `1` (Cukup Relevan), atau `2` (Sangat Relevan). Untuk membuka akses ke teman sekelas di jaringan Wi-Fi yang sama:
  - PowerShell: `$env:HOST="0.0.0.0"; python app.py`
  - Lalu bagikan alamat IP lokal Anda (`http://<IP-LOKAL>:8000`).
- **Tab 3 (Hasil Evaluasi)**: lihat metrik `P@5`, `MAP@5`, `MRR`, `nDCG@5`, dan `Fleiss' Kappa` dari data asli maupun simulasi.

### 2. Format CSV Jika Memakai Google Form
Jika mengumpulkan lewat Google Form, ekspor hasilnya ke `data/relevance_judgements.csv` dengan kolom persis:
```
respondent_id,respondent_name,query_id,query_text,rank,doc_id,relevance,timestamp
```
Nilai `relevance` harus `0`, `1`, atau `2`.

### 3. Mengambil Ulang Korpus arXiv
```bash
python fetch_papers.py
```
