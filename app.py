"""Lightweight stdlib web app for multi-field paper search and 20-respondent evaluation."""

from __future__ import annotations

import csv
import json
import os
import threading
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from search_engine import DATA_DIR, PaperSearchEngine, evaluate_judgements

QUERIES_PATH = DATA_DIR / "eval_queries.json"
REAL_JUDGEMENTS_PATH = DATA_DIR / "relevance_judgements.csv"
SAMPLE_JUDGEMENTS_PATH = DATA_DIR / "relevance_judgements_sample.csv"
CSV_HEADER = [
    "respondent_id",
    "respondent_name",
    "query_id",
    "query_text",
    "rank",
    "doc_id",
    "relevance",
    "timestamp",
]

HTML_PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Mesin Pencari Makalah (BM25F) &amp; Evaluasi 20 Responden</title>
<style>
  :root {
    --bg: #f5f7fb; --card: #ffffff; --ink: #172033; --muted: #5a657d;
    --line: #dce2ee; --accent: #1d4ed8; --accent-soft: #e8efff;
    --ok: #15803d; --warn: #b45309;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.5;
  }
  header {
    background: #0f172a; color: #f8fafc; padding: 1.25rem 1.5rem;
    border-bottom: 3px solid var(--accent);
  }
  header h1 { margin: 0 0 .25rem; font-size: 1.35rem; }
  header p { margin: 0; color: #cbd5e1; font-size: .92rem; }
  .wrap { max-width: 1040px; margin: 1.25rem auto 3rem; padding: 0 1rem; }
  .tabs { display: flex; gap: .5rem; flex-wrap: wrap; margin-bottom: 1rem; }
  .tab {
    border: 1px solid var(--line); background: var(--card); color: var(--ink);
    padding: .6rem 1rem; border-radius: 8px; cursor: pointer; font-weight: 600;
  }
  .tab.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .panel { display: none; }
  .panel.active { display: block; }
  .card {
    background: var(--card); border: 1px solid var(--line); border-radius: 10px;
    padding: 1rem 1.2rem; margin-bottom: .9rem;
  }
  .search-bar { display: flex; gap: .5rem; flex-wrap: wrap; }
  .search-bar input {
    flex: 1 1 260px; padding: .65rem .8rem; border: 1px solid var(--line);
    border-radius: 8px; font-size: 1rem;
  }
  .search-bar select, .search-bar button, .btn {
    padding: .65rem .95rem; border-radius: 8px; border: 1px solid var(--line);
    font-size: .95rem; background: var(--card); cursor: pointer;
  }
  .btn-primary {
    background: var(--accent); color: #fff; border-color: var(--accent); font-weight: 600;
  }
  .chips { display: flex; gap: .4rem; flex-wrap: wrap; margin-top: .7rem; }
  .chip {
    font-size: .82rem; padding: .25rem .6rem; border-radius: 999px;
    background: var(--accent-soft); color: var(--accent); border: none; cursor: pointer;
  }
  .badge {
    display: inline-block; font-size: .76rem; padding: .15rem .5rem; border-radius: 999px;
    background: var(--accent-soft); color: var(--accent); font-weight: 600; margin-right: .3rem;
  }
  .badge-score { background: #ecfdf5; color: var(--ok); }
  .meta { color: var(--muted); font-size: .88rem; margin: .35rem 0; }
  .title-link { color: var(--ink); text-decoration: none; font-weight: 700; font-size: 1.05rem; }
  .title-link:hover { color: var(--accent); text-decoration: underline; }
  .progress-bar {
    height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin: .5rem 0;
  }
  .progress-fill { height: 100%; background: var(--accent); transition: width .2s; }
  .q-block { border-left: 4px solid var(--accent); }
  .judge-item {
    border-top: 1px solid var(--line); padding-top: .75rem; margin-top: .75rem;
  }
  .rel-group { display: flex; gap: .75rem; flex-wrap: wrap; margin-top: .45rem; }
  .rel-opt {
    display: inline-flex; align-items: center; gap: .35rem; padding: .35rem .65rem;
    border: 1px solid var(--line); border-radius: 6px; cursor: pointer; font-size: .88rem;
  }
  .metrics-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .75rem;
    margin-bottom: 1rem;
  }
  .metric-box {
    background: var(--card); border: 1px solid var(--line); border-radius: 10px;
    padding: .85rem 1rem;
  }
  .metric-val { font-size: 1.45rem; font-weight: 700; color: var(--accent); }
  .metric-lbl { font-size: .82rem; color: var(--muted); }
  table { width: 100%; border-collapse: collapse; font-size: .9rem; }
  th, td { text-align: left; padding: .55rem .6rem; border-bottom: 1px solid var(--line); }
  th { background: #f8fafc; font-weight: 600; }
  .notice {
    padding: .75rem 1rem; border-radius: 8px; margin-bottom: .9rem; font-size: .92rem;
    background: #fffbeb; border: 1px solid #fde68a; color: #92400e;
  }
  .notice.ok { background: #f0fdf4; border-color: #bbf7d0; color: #166534; }
</style>
</head>
<body>
<header>
  <h1>Mesin Pencari Makalah Ilmiah (Multi-Field BM25F)</h1>
  <p>Pencarian pada judul, penulis, abstrak, kategori, dan tahun &middot; Evaluasi Relevance Judgement (&ge; 20 Responden)</p>
</header>

<div class="wrap">
  <div class="tabs">
    <button class="tab active" onclick="showTab('search', this)">1. Pencarian Makalah</button>
    <button class="tab" onclick="showTab('survey', this)">2. Kuesioner 20 Responden</button>
    <button class="tab" onclick="showTab('eval', this)">3. Hasil Evaluasi</button>
  </div>

  <section id="tab-search" class="panel active">
    <div class="card">
      <form class="search-bar" onsubmit="event.preventDefault(); runSearch();">
        <input id="q" type="text" placeholder="Cari judul, penulis, abstrak, kategori (mis. cs.IR), atau tahun (mis. 2020)..." value="neural information retrieval ranking">
        <select id="field">
          <option value="all">Semua Field</option>
          <option value="title">Judul (Title)</option>
          <option value="authors">Penulis (Authors)</option>
          <option value="abstract">Abstrak (Abstract)</option>
          <option value="categories">Kategori</option>
          <option value="year">Tahun</option>
        </select>
        <select id="k">
          <option value="5">Top 5</option>
          <option value="10" selected>Top 10</option>
          <option value="20">Top 20</option>
        </select>
        <button class="btn-primary" type="submit">Cari</button>
      </form>
      <div class="chips">
        <button class="chip" onclick="quickSearch('neural information retrieval ranking', 'all')">neural information retrieval ranking</button>
        <button class="chip" onclick="quickSearch('Wang', 'authors')">Penulis: Wang</button>
        <button class="chip" onclick="quickSearch('recommendation 2020', 'all')">recommendation 2020</button>
        <button class="chip" onclick="quickSearch('cs.IR neural query', 'all')">cs.IR neural query</button>
        <button class="chip" onclick="quickSearch('object detection segmentation', 'title')">Judul: object detection segmentation</button>
      </div>
    </div>
    <div id="search-status" class="meta"></div>
    <div id="search-results"></div>
  </section>

  <section id="tab-survey" class="panel">
    <div class="card">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.5rem;">
        <div>
          <strong>Progres Responden: <span id="resp-count">0</span> / 20 responden</strong>
          <div class="meta">Skala penilaian: <strong>0</strong> = Tidak Relevan, <strong>1</strong> = Cukup Relevan, <strong>2</strong> = Sangat Relevan</div>
        </div>
        <div>
          <label for="resp-name" style="font-size:.9rem; font-weight:600;">Nama / NIM Responden:</label><br>
          <input id="resp-name" type="text" placeholder="Contoh: Budi Santoso (22083010001)" style="padding:.5rem .7rem; border:1px solid var(--line); border-radius:6px; width:270px;">
        </div>
      </div>
      <div class="progress-bar"><div id="resp-bar" class="progress-fill" style="width:0%"></div></div>
    </div>
    <div id="survey-msg"></div>
    <form id="survey-form" onsubmit="event.preventDefault(); submitSurvey();">
      <div id="survey-questions"></div>
      <div class="card" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.5rem;">
        <span class="meta">Pastikan seluruh 50 pasangan query-dokumen telah dinilai sebelum mengirim.</span>
        <button class="btn-primary" type="submit">Simpan Penilaian Responden</button>
      </div>
    </form>
  </section>

  <section id="tab-eval" class="panel">
    <div class="card" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.5rem;">
      <div>
        <strong>Sumber Data Evaluasi:</strong>
        <select id="eval-source" onchange="loadEval()" style="margin-left:.4rem; padding:.45rem .7rem; border:1px solid var(--line); border-radius:6px;">
          <option value="real">Data Responden Asli (relevance_judgements.csv)</option>
          <option value="sample">Data Simulasi 20 Responden (Verifikasi Pipeline)</option>
        </select>
      </div>
      <button class="btn" onclick="loadEval()">Muat Ulang Metrik</button>
    </div>
    <div id="eval-banner"></div>
    <div id="eval-summary" class="metrics-grid"></div>
    <div class="card">
      <h3 style="margin-top:0;">Evaluasi Per Query (Top-5)</h3>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>ID</th><th>Query</th><th>P@5</th><th>Strict P@5</th><th>AP@5</th><th>RR</th><th>nDCG@5</th>
            </tr>
          </thead>
          <tbody id="eval-tbody"></tbody>
        </table>
      </div>
    </div>
  </section>
</div>

<script>
let evalQueries = [];

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
  if (name === 'survey' && !evalQueries.length) loadQueries();
  if (name === 'eval') loadEval();
}

function quickSearch(q, field) {
  document.getElementById('q').value = q;
  document.getElementById('field').value = field;
  runSearch();
}

async function runSearch() {
  const q = document.getElementById('q').value;
  const field = document.getElementById('field').value;
  const k = document.getElementById('k').value;
  const res = await fetch(`/api/search?q=${encodeURIComponent(q)}&field=${encodeURIComponent(field)}&k=${encodeURIComponent(k)}`);
  const data = await res.json();
  document.getElementById('search-status').textContent =
    `Menampilkan ${data.count} makalah ter-ranking untuk query "${data.query}" (field: ${data.field}).`;
  const box = document.getElementById('search-results');
  if (!data.results.length) {
    box.innerHTML = '<div class="card">Tidak ada dokumen yang cocok dengan query.</div>';
    return;
  }
  box.innerHTML = data.results.map(r => `
    <div class="card">
      <div>
        <span class="badge">#${r.rank} &middot; Doc ${r.doc_id}</span>
        <span class="badge badge-score">Skor BM25F: ${r.score.toFixed(4)}</span>
        ${r.matched_fields.map(f => `<span class="badge">${esc(f)}</span>`).join('')}
      </div>
      <div style="margin-top:.4rem;">
        <a class="title-link" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title)}</a>
      </div>
      <div class="meta"><strong>Penulis:</strong> ${esc(r.authors)} &middot; <strong>Tahun:</strong> ${esc(r.year)} &middot; <strong>Kategori:</strong> ${esc(r.categories)}</div>
      <div style="font-size:.93rem;">${esc(r.abstract)}</div>
    </div>
  `).join('');
}

async function loadQueries() {
  const res = await fetch('/api/queries');
  const data = await res.json();
  evalQueries = data.queries || [];
  updateProgress(data.n_respondents || 0);
  const host = document.getElementById('survey-questions');
  host.innerHTML = evalQueries.map(q => `
    <div class="card q-block">
      <div><span class="badge">${esc(q.query_id)}</span><span class="badge">field: ${esc(q.field)}</span></div>
      <h3 style="margin:.35rem 0 .15rem;">Query: "${esc(q.query_text)}"</h3>
      <div class="meta">${esc(q.description)}</div>
      ${q.top5.map(item => `
        <div class="judge-item">
          <div><strong>Rank #${item.rank} (Doc ${item.doc_id}):</strong> ${esc(item.title)}</div>
          <div class="meta">${esc(item.authors)} (${esc(item.year)}) &middot; ${esc(item.categories)}</div>
          <div style="font-size:.88rem; color:#334155;">${esc(item.abstract.slice(0, 260))}${item.abstract.length > 260 ? '...' : ''}</div>
          <div class="rel-group">
            ${[0, 1, 2].map(v => `
              <label class="rel-opt">
                <input type="radio" name="r_${q.query_id}_${item.doc_id}" value="${v}" required>
                ${v === 0 ? '0 &middot; Tidak Relevan' : v === 1 ? '1 &middot; Cukup Relevan' : '2 &middot; Sangat Relevan'}
              </label>
            `).join('')}
          </div>
        </div>
      `).join('')}
    </div>
  `).join('');
}

function updateProgress(n) {
  document.getElementById('resp-count').textContent = n;
  document.getElementById('resp-bar').style.width = Math.min(100, (n / 20) * 100) + '%';
}

async function submitSurvey() {
  const name = document.getElementById('resp-name').value.trim();
  const msg = document.getElementById('survey-msg');
  if (!name) {
    msg.innerHTML = '<div class="notice">Isi Nama / NIM responden terlebih dahulu.</div>';
    return;
  }
  const ratings = [];
  for (const q of evalQueries) {
    for (const item of q.top5) {
      const sel = document.querySelector(`input[name="r_${q.query_id}_${item.doc_id}"]:checked`);
      if (!sel) {
        msg.innerHTML = `<div class="notice">Lengkapi penilaian untuk ${q.query_id} Doc ${item.doc_id}.</div>`;
        return;
      }
      ratings.push({
        query_id: q.query_id, query_text: q.query_text,
        rank: item.rank, doc_id: item.doc_id, relevance: Number(sel.value)
      });
    }
  }
  const res = await fetch('/api/judge', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({respondent_name: name, ratings})
  });
  const data = await res.json();
  if (!res.ok) {
    msg.innerHTML = `<div class="notice">${esc(data.error || 'Gagal menyimpan.')}</div>`;
    return;
  }
  updateProgress(data.n_respondents);
  document.getElementById('survey-form').reset();
  document.getElementById('resp-name').value = '';
  msg.innerHTML = `<div class="notice ok">Terima kasih, <strong>${esc(name)}</strong>! Data tersimpan sebagai ${esc(data.respondent_id)} (${data.n_respondents}/20 responden).</div>`;
  window.scrollTo({top: 0, behavior: 'smooth'});
}

async function loadEval() {
  const src = document.getElementById('eval-source').value;
  const res = await fetch(`/api/eval?source=${encodeURIComponent(src)}`);
  const data = await res.json();
  const banner = document.getElementById('eval-banner');
  if (src === 'sample') {
    banner.innerHTML = '<div class="notice">Menampilkan <strong>Data Simulasi 20 Responden</strong> untuk verifikasi alur evaluasi. Ganti dengan penilaian teman sekelas di tab Kuesioner untuk data asli.</div>';
  } else if (data.n_respondents < 20) {
    banner.innerHTML = `<div class="notice">Saat ini tercatat <strong>${data.n_respondents} / 20</strong> responden asli. Kumpulkan minimal 20 responden di tab Kuesioner.</div>`;
  } else {
    banner.innerHTML = `<div class="notice ok">Memenuhi syarat minimal 20 responden (${data.n_respondents} responden, ${data.n_ratings} penilaian).</div>`;
  }
  const m = data.macro || {};
  const ag = data.agreement || {};
  const cards = [
    ['Responden', `${data.n_respondents} / 20`],
    ['Precision@5', (m['precision@5'] ?? 0).toFixed(4)],
    ['Strict P@5', (m['strict_precision@5'] ?? 0).toFixed(4)],
    ['MAP@5', (m['map@5'] ?? 0).toFixed(4)],
    ['MRR', (m['mrr'] ?? 0).toFixed(4)],
    ['nDCG@5', (m['ndcg@5'] ?? 0).toFixed(4)],
    ["Fleiss' Kappa", ag.fleiss_kappa !== null && ag.fleiss_kappa !== undefined ? ag.fleiss_kappa.toFixed(4) : '-'],
    ['Agreement (>=1)', ag.binary_agreement_pct !== null && ag.binary_agreement_pct !== undefined ? ag.binary_agreement_pct.toFixed(1) + '%' : '-'],
  ];
  document.getElementById('eval-summary').innerHTML = cards.map(([lbl, val]) => `
    <div class="metric-box"><div class="metric-val">${val}</div><div class="metric-lbl">${lbl}</div></div>
  `).join('');
  const tbody = document.getElementById('eval-tbody');
  if (!data.per_query.length) {
    tbody.innerHTML = '<tr><td colspan="7">Belum ada data penilaian pada sumber ini.</td></tr>';
    return;
  }
  tbody.innerHTML = data.per_query.map(r => `
    <tr>
      <td><strong>${esc(r.query_id)}</strong></td>
      <td>${esc(r.query_text)}</td>
      <td>${r['precision@5'].toFixed(4)}</td>
      <td>${r['strict_precision@5'].toFixed(4)}</td>
      <td>${r['ap@5'].toFixed(4)}</td>
      <td>${r['rr'].toFixed(4)}</td>
      <td>${r['ndcg@5'].toFixed(4)}</td>
    </tr>
  `).join('');
}

runSearch();
loadQueries();
</script>
</body>
</html>
"""


def _count_respondents(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        return len({r["respondent_id"].strip() for r in csv.DictReader(f) if r.get("respondent_id")})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    engine: PaperSearchEngine | None = None,
    queries_path: Path = QUERIES_PATH,
    real_csv_path: Path = REAL_JUDGEMENTS_PATH,
    sample_csv_path: Path = SAMPLE_JUDGEMENTS_PATH,
) -> ThreadingHTTPServer:
    """Create configured ThreadingHTTPServer for paper search and evaluation."""
    search_engine = engine or PaperSearchEngine()
    csv_lock = threading.Lock()

    class AppHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/search":
                q = qs.get("q", [""])[0]
                field = qs.get("field", ["all"])[0]
                try:
                    k = int(qs.get("k", ["10"])[0])
                    results = search_engine.search(q, field=field, k=k)
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"query": q, "field": field, "count": len(results), "results": results})
                return

            if parsed.path == "/api/queries":
                queries = json.loads(queries_path.read_text(encoding="utf-8"))
                with csv_lock:
                    n_resp = _count_respondents(real_csv_path)
                self._send_json(
                    {"queries": queries, "n_respondents": n_resp, "target_respondents": 20}
                )
                return

            if parsed.path == "/api/eval":
                source = qs.get("source", ["real"])[0]
                target = sample_csv_path if source == "sample" else real_csv_path
                with csv_lock:
                    report = evaluate_judgements(target, k=5)
                self._send_json({"source": source, **report})
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/judge":
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return

            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json({"error": "Payload JSON tidak valid."}, HTTPStatus.BAD_REQUEST)
                return

            name = str(payload.get("respondent_name", "")).strip()
            ratings = payload.get("ratings")
            if not name or not isinstance(ratings, list) or not ratings:
                self._send_json(
                    {"error": "Nama responden dan daftar penilaian wajib diisi."},
                    HTTPStatus.BAD_REQUEST,
                )
                return

            rows_to_write = []
            ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for item in ratings:
                try:
                    rel = int(item["relevance"])
                    rank = int(item["rank"])
                    doc_id = int(item["doc_id"])
                    qid = str(item["query_id"]).strip()
                    qtext = str(item["query_text"]).strip()
                except (KeyError, TypeError, ValueError):
                    self._send_json({"error": "Format item penilaian tidak valid."}, HTTPStatus.BAD_REQUEST)
                    return
                if rel not in (0, 1, 2):
                    self._send_json({"error": "Skor relevansi harus 0, 1, atau 2."}, HTTPStatus.BAD_REQUEST)
                    return
                rows_to_write.append((qid, qtext, rank, doc_id, rel))

            with csv_lock:
                real_csv_path.parent.mkdir(parents=True, exist_ok=True)
                existing_n = _count_respondents(real_csv_path)
                rid = f"R{existing_n + 1:03d}"
                write_header = not real_csv_path.exists() or real_csv_path.stat().st_size == 0
                with real_csv_path.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    if write_header:
                        writer.writerow(CSV_HEADER)
                    for qid, qtext, rank, doc_id, rel in rows_to_write:
                        writer.writerow([rid, name, qid, qtext, rank, doc_id, rel, ts])
                new_n = _count_respondents(real_csv_path)

            self._send_json(
                {
                    "status": "saved",
                    "respondent_id": rid,
                    "n_respondents": new_n,
                    "saved_ratings": len(rows_to_write),
                }
            )

    return ThreadingHTTPServer((host, port), AppHandler)


def main() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    server = create_server(host=host, port=port)
    print(f"Server berjalan di http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
