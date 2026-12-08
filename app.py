"""Lightweight stdlib web app for multi-field paper search and A/B questionnaire evaluation."""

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

from search_engine import (
    DATA_DIR,
    FAMILIARITY_OPTIONS,
    LIKERT_OPTIONS,
    PREFERENCE_OPTIONS,
    QUESTIONNAIRE_CSV_HEADER,
    QUESTIONNAIRE_STATEMENTS,
    SEARCH_FREQ_OPTIONS,
    PaperSearchEngine,
    evaluate_questionnaire,
)

QUERIES_PATH = DATA_DIR / "eval_queries.json"
REAL_RESPONSES_PATH = DATA_DIR / "questionnaire_responses.csv"
SAMPLE_RESPONSES_PATH = DATA_DIR / "questionnaire_responses_sample.csv"

HTML_PAGE = """<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kuesioner Evaluasi Hasil Pencarian Abstrak Makalah</title>
<style>
  :root {
    --bg: #f5f7fb; --card: #ffffff; --ink: #172033; --muted: #475569;
    --line: #cbd5e1; --accent: #1d4ed8; --accent-soft: #e8efff;
    --ok: #15803d;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.5;
  }
  header {
    background: #0f172a; color: #f8fafc; padding: 1.15rem 1.5rem;
    border-bottom: 3px solid var(--accent);
  }
  header h1 { margin: 0 0 .2rem; font-size: 1.25rem; }
  header p { margin: 0; color: #cbd5e1; font-size: .9rem; }
  .wrap { max-width: 980px; margin: 1.25rem auto 3rem; padding: 0 1rem; }
  .tabs { display: flex; gap: .5rem; flex-wrap: wrap; margin-bottom: 1rem; }
  .tab {
    border: 1px solid var(--line); background: var(--card); color: var(--ink);
    padding: .55rem 1rem; border-radius: 8px; cursor: pointer; font-weight: 600;
  }
  .tab.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .panel { display: none; }
  .panel.active { display: block; }
  .card {
    background: var(--card); border: 1px solid var(--line); border-radius: 10px;
    padding: 1.1rem 1.3rem; margin-bottom: 1rem;
  }
  .search-bar { display: flex; gap: .5rem; flex-wrap: wrap; }
  .search-bar input {
    flex: 1 1 240px; padding: .6rem .8rem; border: 1px solid var(--line);
    border-radius: 8px; font-size: .95rem;
  }
  .search-bar select, .btn {
    padding: .6rem .9rem; border-radius: 8px; border: 1px solid var(--line);
    font-size: .92rem; background: var(--card); cursor: pointer;
  }
  .btn-primary {
    background: var(--accent); color: #fff; border-color: var(--accent);
    font-weight: 600; padding: .6rem 1.1rem; border-radius: 8px; border: none; cursor: pointer;
  }
  .chips { display: flex; gap: .4rem; flex-wrap: wrap; margin-top: .65rem; }
  .chip {
    font-size: .8rem; padding: .25rem .6rem; border-radius: 999px;
    background: var(--accent-soft); color: var(--accent); border: none; cursor: pointer;
  }
  .badge {
    display: inline-block; font-size: .76rem; padding: .15rem .5rem; border-radius: 999px;
    background: var(--accent-soft); color: var(--accent); font-weight: 600; margin-right: .3rem;
  }
  .badge-score { background: #ecfdf5; color: var(--ok); }
  .meta { color: var(--muted); font-size: .88rem; }
  .title-link { color: var(--ink); text-decoration: none; font-weight: 700; font-size: 1.03rem; }
  .title-link:hover { color: var(--accent); text-decoration: underline; }
  .progress-bar { height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; margin: .45rem 0; }
  .progress-fill { height: 100%; background: var(--accent); transition: width .2s; }
  .paper-sheet {
    background: #fff; border: 1px solid var(--line); border-radius: 10px;
    padding: 1.6rem 1.8rem; margin-bottom: 1rem;
  }
  .sheet-title { font-size: 1.45rem; font-weight: 700; margin: 0 0 .35rem; }
  .sec-title { font-size: 1.12rem; font-weight: 700; margin: 1.35rem 0 .5rem; border-bottom: 1px solid #e2e8f0; padding-bottom: .25rem; }
  .q-label { font-weight: 700; margin: .85rem 0 .35rem; }
  .inline-opts { display: flex; gap: .9rem; flex-wrap: wrap; margin: .3rem 0 .5rem; }
  .inline-opt { display: inline-flex; align-items: center; gap: .35rem; cursor: pointer; font-size: .93rem; }
  .query-meta-box {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px;
    padding: .75rem 1rem; margin: .5rem 0 .8rem; font-size: .93rem;
  }
  .snippet-list { margin: .4rem 0 1rem; padding-left: 1.25rem; }
  .snippet-list li { margin-bottom: .65rem; }
  .snippet-abs { color: var(--muted); font-size: .88rem; margin-top: .15rem; }
  table { width: 100%; border-collapse: collapse; font-size: .9rem; margin-top: .5rem; }
  th, td { border: 1px solid #94a3b8; padding: .5rem .55rem; }
  th { background: #f8fafc; font-weight: 700; }
  .likert-table th.col-opt, .likert-table td.col-opt { text-align: center; width: 46px; }
  .metrics-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .75rem;
    margin-bottom: 1rem;
  }
  .metric-box { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: .85rem 1rem; }
  .metric-val { font-size: 1.4rem; font-weight: 700; color: var(--accent); }
  .metric-lbl { font-size: .82rem; color: var(--muted); }
  .notice {
    padding: .75rem 1rem; border-radius: 8px; margin-bottom: .9rem; font-size: .92rem;
    background: #fffbeb; border: 1px solid #fde68a; color: #92400e;
  }
  .notice.ok { background: #f0fdf4; border-color: #bbf7d0; color: #166534; }
  .page-break-print { margin-top: 1.5rem; }
  @media print {
    header, .tabs, .no-print { display: none !important; }
    body { background: #fff; }
    .wrap { max-width: 100%; margin: 0; padding: 0; }
    .paper-sheet { border: none; padding: 0; }
    .page-break-print { page-break-before: always; break-before: page; margin-top: 0; }
  }
</style>
</head>
<body>
<header>
  <h1>Mesin Pencari Makalah Ilmiah (BM25F Multi-Field &amp; TF-IDF Baseline)</h1>
  <p>Pencarian pada judul, penulis, abstrak, kategori, dan tahun &middot; Kuesioner A/B (&ge; 20 Responden)</p>
</header>

<div class="wrap">
  <div class="tabs">
    <button class="tab active" onclick="showTab('search', this)">1. Pencarian Makalah</button>
    <button class="tab" onclick="showTab('survey', this)">2. Kuesioner Evaluasi (20 Responden)</button>
    <button class="tab" onclick="showTab('eval', this)">3. Hasil Evaluasi</button>
  </div>

  <section id="tab-search" class="panel active">
    <div class="card">
      <form class="search-bar" onsubmit="event.preventDefault(); runSearch();">
        <input id="q" type="text" placeholder="Cari judul, penulis, abstrak, kategori (cs.IR), atau tahun (2020)..." value="neural information retrieval ranking">
        <select id="model" onchange="toggleFieldSelect()">
          <option value="bm25f" selected>BM25F Multi-Field (Daftar B)</option>
          <option value="tfidf">Baseline TF-IDF Abstrak (Daftar A)</option>
        </select>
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
        <button class="chip" onclick="quickSearch('object detection segmentation deep learning', 'all')">object detection segmentation deep learning</button>
        <button class="chip" onclick="quickSearch('Wang', 'authors')">Penulis: Wang</button>
        <button class="chip" onclick="quickSearch('recommendation 2020', 'all')">recommendation 2020</button>
        <button class="chip" onclick="quickSearch('cs.IR neural query', 'all')">cs.IR neural query</button>
      </div>
    </div>
    <div id="search-status" class="meta" style="margin-bottom:.5rem;"></div>
    <div id="search-results"></div>
  </section>

  <section id="tab-survey" class="panel">
    <div class="card no-print">
      <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.6rem;">
        <div>
          <strong>Progres Responden: <span id="resp-count">0</span> / 20 responden</strong>
          <div class="progress-bar" style="width:260px;"><div id="resp-bar" class="progress-fill" style="width:0%"></div></div>
        </div>
        <div style="display:flex; gap:.5rem; align-items:center; flex-wrap:wrap;">
          <label for="survey-query" style="font-size:.9rem; font-weight:600;">Topik / Query:</label>
          <select id="survey-query" onchange="renderSurveyQuery()" style="padding:.45rem .7rem; border:1px solid var(--line); border-radius:6px;"></select>
          <button type="button" class="btn" onclick="window.print()">Cetak / PDF</button>
        </div>
      </div>
    </div>

    <div id="survey-msg" class="no-print"></div>

    <form id="survey-form" onsubmit="event.preventDefault(); submitQuestionnaire();">
      <div class="paper-sheet">
        <h2 class="sheet-title">Kuesioner Evaluasi Hasil Pencarian Abstrak Makalah</h2>
        <p style="margin-top:.2rem;">Baca maksud pencarian, lalu tinjau judul dan cuplikan abstrak pada tiap daftar. Berikan penilaian berdasarkan isi dan urutan hasil yang ditampilkan.</p>

        <div class="sec-title">Profil responden</div>
        <div class="no-print" style="margin:.6rem 0;">
          <label for="resp-name" style="font-weight:700; font-size:.92rem;">Nama / NIM Responden:</label><br>
          <input id="resp-name" type="text" required placeholder="Contoh: Budi Santoso (22083010001)" style="margin-top:.25rem; padding:.5rem .7rem; border:1px solid var(--line); border-radius:6px; width:min(100%, 340px);">
        </div>

        <div class="q-label">1. Seberapa sering Anda mencari makalah melalui mesin pencari akademik?</div>
        <div id="q1-opts" class="inline-opts"></div>

        <div class="q-label">2. Seberapa familiar Anda dengan topik pencarian ini?</div>
        <div id="q2-opts" class="inline-opts"></div>

        <div class="sec-title">Penilaian Daftar A</div>
        <div id="list-a-meta" class="query-meta-box"></div>
        <ol id="list-a-items" class="snippet-list"></ol>

        <div class="q-label">3. Seberapa setuju Anda dengan pernyataan berikut tentang Daftar A?</div>
        <div style="font-size:.9rem;">Centang satu pilihan per baris.<br>1 Sangat tidak setuju, 2 Tidak setuju, 3 Netral, 4 Setuju, 5 Sangat setuju, TM Tidak dapat menilai.</div>
        <table class="likert-table">
          <thead>
            <tr>
              <th>Pernyataan</th>
              <th class="col-opt">1</th><th class="col-opt">2</th><th class="col-opt">3</th><th class="col-opt">4</th><th class="col-opt">5</th><th class="col-opt">TM</th>
            </tr>
          </thead>
          <tbody id="tbody-a"></tbody>
        </table>

        <div class="page-break-print">
          <div class="sec-title">Penilaian Daftar B</div>
          <div id="list-b-meta" class="query-meta-box"></div>
          <ol id="list-b-items" class="snippet-list"></ol>

          <div class="q-label">4. Seberapa setuju Anda dengan pernyataan berikut tentang Daftar B?</div>
          <div style="font-size:.9rem;">Centang satu pilihan per baris.<br>1 Sangat tidak setuju, 2 Tidak setuju, 3 Netral, 4 Setuju, 5 Sangat setuju, TM Tidak dapat menilai.</div>
          <table class="likert-table">
            <thead>
              <tr>
                <th>Pernyataan</th>
                <th class="col-opt">1</th><th class="col-opt">2</th><th class="col-opt">3</th><th class="col-opt">4</th><th class="col-opt">5</th><th class="col-opt">TM</th>
              </tr>
            </thead>
            <tbody id="tbody-b"></tbody>
          </table>

          <div class="sec-title">Perbandingan kedua daftar</div>
          <div class="q-label">5. Daftar mana yang lebih membantu Anda menemukan makalah yang sesuai?</div>
          <div id="q5-opts" class="inline-opts"></div>

          <div class="q-label">6. Apa alasan utama pilihan Anda? (Opsional)</div>
          <div style="font-size:.9rem; margin-bottom:.4rem;">Jika ada makalah yang memengaruhi pilihan Anda, sebutkan judul atau peringkatnya.</div>
          <textarea id="q6-reason" rows="3" placeholder="Tulis alasan atau judul/peringkat makalah yang memengaruhi pilihan Anda..." style="width:100%; padding:.6rem .75rem; border:1px solid var(--line); border-radius:6px; font-family:inherit; font-size:.93rem;"></textarea>
        </div>

        <div class="no-print" style="margin-top:1.1rem; display:flex; justify-content:flex-end;">
          <button type="submit" class="btn-primary">Simpan Jawaban Kuesioner</button>
        </div>
      </div>
    </form>
  </section>

  <section id="tab-eval" class="panel">
    <div class="card" style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:.5rem;">
      <div>
        <strong>Sumber Data Evaluasi:</strong>
        <select id="eval-source" onchange="loadEval()" style="margin-left:.4rem; padding:.45rem .7rem; border:1px solid var(--line); border-radius:6px;">
          <option value="real">Data Responden Asli (questionnaire_responses.csv)</option>
          <option value="sample">Data Simulasi 20 Responden (Verifikasi Pipeline)</option>
        </select>
      </div>
      <button class="btn" onclick="loadEval()">Muat Ulang Metrik</button>
    </div>
    <div id="eval-banner"></div>
    <div id="eval-summary" class="metrics-grid"></div>

    <div class="card">
      <h3 style="margin-top:0;">Perbandingan Pernyataan Daftar A vs Daftar B (Skala 1–5)</h3>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Pernyataan</th><th>Mean A (SD)</th><th>% Setuju A</th><th>TM A</th><th>Mean B (SD)</th><th>% Setuju B</th><th>TM B</th><th>Delta (B-A)</th>
            </tr>
          </thead>
          <tbody id="eval-stmt-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card" style="display:grid; grid-template-columns:repeat(auto-fit, minmax(260px, 1fr)); gap:1rem;">
      <div>
        <h3 style="margin-top:0;">Preferensi Daftar (Q5)</h3>
        <table><thead><tr><th>Pilihan</th><th>Jumlah</th><th>%</th></tr></thead><tbody id="eval-pref-tbody"></tbody></table>
      </div>
      <div>
        <h3 style="margin-top:0;">Profil Responden (Q1 &amp; Q2)</h3>
        <table><thead><tr><th>Pertanyaan &amp; Kategori</th><th>Jumlah</th><th>%</th></tr></thead><tbody id="eval-prof-tbody"></tbody></table>
      </div>
    </div>

    <div class="card">
      <h3 style="margin-top:0;">Ringkasan Per Query &amp; Alasan Responden (Q6)</h3>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>ID</th><th>Query</th><th>N</th><th>Mean A</th><th>Mean B</th><th>Pilih A</th><th>Pilih B</th><th>Seri/Lain</th></tr></thead>
          <tbody id="eval-q-tbody"></tbody>
        </table>
      </div>
      <div id="eval-reasons" style="margin-top:1rem;"></div>
    </div>
  </section>
</div>

<script>
let surveyMeta = null;

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function showTab(name, btn) {
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  btn.classList.add('active');
  if (name === 'survey' && !surveyMeta) loadQueries();
  if (name === 'eval') loadEval();
}

function toggleFieldSelect() {
  const isTfidf = document.getElementById('model').value === 'tfidf';
  const fieldEl = document.getElementById('field');
  if (isTfidf) fieldEl.value = 'abstract';
  fieldEl.disabled = isTfidf;
}

function quickSearch(q, field) {
  document.getElementById('model').value = 'bm25f';
  toggleFieldSelect();
  document.getElementById('q').value = q;
  document.getElementById('field').value = field;
  runSearch();
}

async function runSearch() {
  const q = document.getElementById('q').value;
  const field = document.getElementById('field').value;
  const k = document.getElementById('k').value;
  const model = document.getElementById('model').value;
  const res = await fetch(`/api/search?q=${encodeURIComponent(q)}&field=${encodeURIComponent(field)}&k=${encodeURIComponent(k)}&model=${encodeURIComponent(model)}`);
  const data = await res.json();
  document.getElementById('search-status').textContent =
    `Menampilkan ${data.count} makalah ter-ranking (${data.model.toUpperCase()}) untuk "${data.query}" (field: ${data.field}).`;
  const box = document.getElementById('search-results');
  if (!data.results.length) {
    box.innerHTML = '<div class="card">Tidak ada dokumen yang cocok dengan query.</div>';
    return;
  }
  box.innerHTML = data.results.map(r => `
    <div class="card">
      <div>
        <span class="badge">#${r.rank} &middot; Doc ${r.doc_id}</span>
        <span class="badge badge-score">Skor: ${r.score.toFixed(4)}</span>
        ${r.matched_fields.map(f => `<span class="badge">${esc(f)}</span>`).join('')}
      </div>
      <div style="margin-top:.35rem;">
        <a class="title-link" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title)}</a>
      </div>
      <div class="meta"><strong>Penulis:</strong> ${esc(r.authors)} &middot; <strong>Tahun:</strong> ${esc(r.year)} &middot; <strong>Kategori:</strong> ${esc(r.categories)}</div>
      <div style="font-size:.92rem; margin-top:.25rem;">${esc(r.abstract)}</div>
    </div>
  `).join('');
}

function updateProgress(n) {
  document.getElementById('resp-count').textContent = n;
  document.getElementById('resp-bar').style.width = Math.min(100, (n / 20) * 100) + '%';
}

function renderRadioGroup(containerId, name, options) {
  document.getElementById(containerId).innerHTML = options.map(opt => `
    <label class="inline-opt">
      <input type="radio" name="${esc(name)}" value="${esc(opt)}" required> ${esc(opt)}
    </label>
  `).join('');
}

function renderLikertTable(tbodyId, prefix, statements, likertOpts) {
  document.getElementById(tbodyId).innerHTML = statements.map(([key, text]) => `
    <tr>
      <td>${esc(text)}</td>
      ${likertOpts.map(opt => `
        <td class="col-opt"><input type="radio" name="${prefix}_${key}" value="${opt}" required></td>
      `).join('')}
    </tr>
  `).join('');
}

function renderSnippetList(metaId, listId, query, items) {
  document.getElementById(metaId).innerHTML =
    `<strong>Kata kunci:</strong> ${esc(query.query_text)}<br><strong>Maksud pencarian:</strong> ${esc(query.intent)}`;
  document.getElementById(listId).innerHTML = items.map(item => {
    const snippet = item.abstract.length > 260 ? item.abstract.slice(0, 260) + '...' : item.abstract;
    return `
      <li>
        <strong>${esc(item.title)}</strong>
        <div class="snippet-abs">${esc(snippet)}</div>
      </li>
    `;
  }).join('');
}

function renderSurveyQuery() {
  if (!surveyMeta) return;
  const qid = document.getElementById('survey-query').value;
  const q = surveyMeta.queries.find(x => x.query_id === qid) || surveyMeta.queries[0];
  renderSnippetList('list-a-meta', 'list-a-items', q, q.list_a);
  renderSnippetList('list-b-meta', 'list-b-items', q, q.list_b);
}

async function loadQueries() {
  const res = await fetch('/api/queries');
  surveyMeta = await res.json();
  updateProgress(surveyMeta.n_respondents || 0);
  const sel = document.getElementById('survey-query');
  sel.innerHTML = surveyMeta.queries.map(q =>
    `<option value="${esc(q.query_id)}">${esc(q.query_id)}: ${esc(q.query_text)}</option>`
  ).join('');
  renderRadioGroup('q1-opts', 'search_freq', surveyMeta.options.search_freq);
  renderRadioGroup('q2-opts', 'topic_familiarity', surveyMeta.options.topic_familiarity);
  renderRadioGroup('q5-opts', 'preference', surveyMeta.options.preference);
  renderLikertTable('tbody-a', 'a', surveyMeta.statements, surveyMeta.options.likert);
  renderLikertTable('tbody-b', 'b', surveyMeta.statements, surveyMeta.options.likert);
  renderSurveyQuery();
}

async function submitQuestionnaire() {
  const msg = document.getElementById('survey-msg');
  const form = document.getElementById('survey-form');
  const name = document.getElementById('resp-name').value.trim();
  const qid = document.getElementById('survey-query').value;
  const freq = form.querySelector('input[name="search_freq"]:checked')?.value;
  const fam = form.querySelector('input[name="topic_familiarity"]:checked')?.value;
  const pref = form.querySelector('input[name="preference"]:checked')?.value;
  const aRatings = {};
  const bRatings = {};
  for (const [key] of surveyMeta.statements) {
    aRatings[key] = form.querySelector(`input[name="a_${key}"]:checked`)?.value;
    bRatings[key] = form.querySelector(`input[name="b_${key}"]:checked`)?.value;
  }
  const res = await fetch('/api/questionnaire', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({
      respondent_name: name,
      query_id: qid,
      search_freq: freq,
      topic_familiarity: fam,
      a_ratings: aRatings,
      b_ratings: bRatings,
      preference: pref,
      reason: document.getElementById('q6-reason').value.trim(),
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    msg.innerHTML = `<div class="notice">${esc(data.error || 'Gagal menyimpan jawaban.')}</div>`;
    return;
  }
  updateProgress(data.n_respondents);
  form.reset();
  document.getElementById('survey-query').value = qid;
  renderSurveyQuery();
  msg.innerHTML = `<div class="notice ok">Terima kasih, <strong>${esc(name)}</strong>! Jawaban tersimpan sebagai ${esc(data.respondent_id)} (${data.n_respondents}/20 responden).</div>`;
  window.scrollTo({top: 0, behavior: 'smooth'});
}

function fmt(v, d = 2) {
  return (v === null || v === undefined) ? '-' : Number(v).toFixed(d);
}

async function loadEval() {
  const src = document.getElementById('eval-source').value;
  const res = await fetch(`/api/eval?source=${encodeURIComponent(src)}`);
  const data = await res.json();
  const banner = document.getElementById('eval-banner');
  if (src === 'sample') {
    banner.innerHTML = '<div class="notice">Menampilkan <strong>Data Simulasi 20 Responden</strong> untuk verifikasi pipeline evaluasi kuesioner.</div>';
  } else if (data.n_respondents < 20) {
    banner.innerHTML = `<div class="notice">Tercatat <strong>${data.n_respondents} / 20</strong> responden asli. Kumpulkan minimal 20 responden di tab Kuesioner Evaluasi.</div>`;
  } else {
    banner.innerHTML = `<div class="notice ok">Memenuhi syarat minimal 20 responden (${data.n_respondents} responden).</div>`;
  }

  const ov = data.overall || {};
  const prefB = (data.preferences || []).find(p => p.label === 'Daftar B') || {pct: 0, count: 0};
  const cards = [
    ['Responden', `${data.n_respondents} / 20`],
    ['Mean Daftar A', ov.mean_a !== null ? `${fmt(ov.mean_a)} (SD ${fmt(ov.sd_a)})` : '-'],
    ['Mean Daftar B', ov.mean_b !== null ? `${fmt(ov.mean_b)} (SD ${fmt(ov.sd_b)})` : '-'],
    ['Delta (B - A)', ov.delta !== null ? (ov.delta >= 0 ? '+' : '') + fmt(ov.delta) : '-'],
    ['Pilih Daftar B', `${prefB.count} (${fmt(prefB.pct, 1)}%)`],
    ['Wilcoxon p-value', ov.wilcoxon_p !== null ? fmt(ov.wilcoxon_p, 4) : '-'],
  ];
  document.getElementById('eval-summary').innerHTML = cards.map(([lbl, val]) => `
    <div class="metric-box"><div class="metric-val">${val}</div><div class="metric-lbl">${lbl}</div></div>
  `).join('');

  const stBody = document.getElementById('eval-stmt-tbody');
  stBody.innerHTML = data.statements.length ? data.statements.map(s => `
    <tr>
      <td>${esc(s.statement)}</td>
      <td>${fmt(s.mean_a)} (${fmt(s.sd_a)})</td>
      <td>${s.agree_pct_a !== null ? fmt(s.agree_pct_a, 1) + '%' : '-'}</td>
      <td>${s.tm_a}</td>
      <td>${fmt(s.mean_b)} (${fmt(s.sd_b)})</td>
      <td>${s.agree_pct_b !== null ? fmt(s.agree_pct_b, 1) + '%' : '-'}</td>
      <td>${s.tm_b}</td>
      <td><strong>${s.delta !== null ? (s.delta >= 0 ? '+' : '') + fmt(s.delta) : '-'}</strong></td>
    </tr>
  `).join('') : '<tr><td colspan="8">Belum ada data pada sumber ini.</td></tr>';

  document.getElementById('eval-pref-tbody').innerHTML = (data.preferences || []).map(p => `
    <tr><td>${esc(p.label)}</td><td>${p.count}</td><td>${fmt(p.pct, 1)}%</td></tr>
  `).join('');

  const profRows = [
    ...(data.profile?.search_freq || []).map(x => ['Q1: ' + x.label, x.count, x.pct]),
    ...(data.profile?.topic_familiarity || []).map(x => ['Q2: ' + x.label, x.count, x.pct]),
  ];
  document.getElementById('eval-prof-tbody').innerHTML = profRows.map(([l, c, p]) => `
    <tr><td>${esc(l)}</td><td>${c}</td><td>${fmt(p, 1)}%</td></tr>
  `).join('');

  document.getElementById('eval-q-tbody').innerHTML = data.per_query.length ? data.per_query.map(q => `
    <tr>
      <td><strong>${esc(q.query_id)}</strong></td><td>${esc(q.query_text)}</td><td>${q.n_responses}</td>
      <td>${fmt(q.mean_a)}</td><td>${fmt(q.mean_b)}</td><td>${q.pref_a}</td><td>${q.pref_b}</td><td>${q.pref_tie}</td>
    </tr>
  `).join('') : '<tr><td colspan="8">Belum ada data per query.</td></tr>';

  const rList = data.reasons || [];
  document.getElementById('eval-reasons').innerHTML = rList.length
    ? '<strong>Alasan Responden (Q6):</strong><ul>' + rList.map(r =>
        `<li><strong>[${esc(r.respondent_id)} &middot; ${esc(r.query_id)} &middot; ${esc(r.preference)}]</strong> ${esc(r.reason)}</li>`
      ).join('') + '</ul>'
    : '';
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
    real_csv_path: Path = REAL_RESPONSES_PATH,
    sample_csv_path: Path = SAMPLE_RESPONSES_PATH,
) -> ThreadingHTTPServer:
    """Create configured ThreadingHTTPServer for search and A/B questionnaire evaluation."""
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
                model = qs.get("model", ["bm25f"])[0]
                try:
                    k = int(qs.get("k", ["10"])[0])
                    if model == "tfidf":
                        results = search_engine.search_tfidf_abstract(q, k=k)
                        used_field = "abstract"
                    else:
                        results = search_engine.search(q, field=field, k=k)
                        used_field = field
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(
                    {"query": q, "field": used_field, "model": model, "count": len(results), "results": results}
                )
                return

            if parsed.path == "/api/queries":
                queries = json.loads(queries_path.read_text(encoding="utf-8"))
                with csv_lock:
                    n_resp = _count_respondents(real_csv_path)
                self._send_json(
                    {
                        "queries": queries,
                        "statements": [list(s) for s in QUESTIONNAIRE_STATEMENTS],
                        "options": {
                            "search_freq": list(SEARCH_FREQ_OPTIONS),
                            "topic_familiarity": list(FAMILIARITY_OPTIONS),
                            "preference": list(PREFERENCE_OPTIONS),
                            "likert": list(LIKERT_OPTIONS),
                        },
                        "n_respondents": n_resp,
                        "target_respondents": 20,
                    }
                )
                return

            if parsed.path == "/api/eval":
                source = qs.get("source", ["real"])[0]
                target = sample_csv_path if source == "sample" else real_csv_path
                with csv_lock:
                    report = evaluate_questionnaire(target)
                self._send_json({"source": source, **report})
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/questionnaire":
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
                return

            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json({"error": "Payload JSON tidak valid."}, HTTPStatus.BAD_REQUEST)
                return

            name = str(payload.get("respondent_name", "")).strip()
            qid = str(payload.get("query_id", "")).strip()
            freq = str(payload.get("search_freq", "")).strip()
            fam = str(payload.get("topic_familiarity", "")).strip()
            pref = str(payload.get("preference", "")).strip()
            reason = " ".join(str(payload.get("reason", "")).split())
            a_ratings = payload.get("a_ratings") or {}
            b_ratings = payload.get("b_ratings") or {}

            queries_map = {
                q["query_id"]: q["query_text"]
                for q in json.loads(queries_path.read_text(encoding="utf-8"))
            }
            if (
                not name
                or qid not in queries_map
                or freq not in SEARCH_FREQ_OPTIONS
                or fam not in FAMILIARITY_OPTIONS
                or pref not in PREFERENCE_OPTIONS
            ):
                self._send_json(
                    {"error": "Lengkapi Nama/NIM, Topik, Profil Responden, dan Pilihan Daftar."},
                    HTTPStatus.BAD_REQUEST,
                )
                return

            stmt_keys = [k for k, _ in QUESTIONNAIRE_STATEMENTS]
            a_vals = [str(a_ratings.get(k, "")).strip() for k in stmt_keys]
            b_vals = [str(b_ratings.get(k, "")).strip() for k in stmt_keys]
            if any(v not in LIKERT_OPTIONS for v in (*a_vals, *b_vals)):
                self._send_json(
                    {"error": "Semua 6 pernyataan pada Daftar A dan Daftar B wajib diisi (1-5 atau TM)."},
                    HTTPStatus.BAD_REQUEST,
                )
                return

            ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
            with csv_lock:
                real_csv_path.parent.mkdir(parents=True, exist_ok=True)
                existing_n = _count_respondents(real_csv_path)
                rid = f"R{existing_n + 1:03d}"
                write_header = not real_csv_path.exists() or real_csv_path.stat().st_size == 0
                with real_csv_path.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    if write_header:
                        writer.writerow(QUESTIONNAIRE_CSV_HEADER)
                    writer.writerow(
                        [rid, name, qid, queries_map[qid], freq, fam, *a_vals, *b_vals, pref, reason, ts]
                    )
                new_n = _count_respondents(real_csv_path)

            self._send_json({"status": "saved", "respondent_id": rid, "n_respondents": new_n})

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
