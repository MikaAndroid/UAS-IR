"""Multi-field academic paper search engine (SQLite + BM25F + TF-IDF baseline) and A/B questionnaire evaluator."""

from __future__ import annotations

import csv
import math
import re
import sqlite3
import statistics
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

try:
    from scipy.stats import wilcoxon
except ImportError:
    wilcoxon = None

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_CSV_PATH = DATA_DIR / "papers.csv"
DEFAULT_DB_PATH = DATA_DIR / "papers.sqlite"

FIELD_WEIGHTS = {
    "title": 3.0,
    "authors": 2.5,
    "categories": 1.5,
    "year": 1.0,
    "abstract": 1.0,
}
FIELD_B = {
    "title": 0.6,
    "authors": 0.4,
    "categories": 0.3,
    "year": 0.0,
    "abstract": 0.75,
}
ALL_FIELDS = tuple(FIELD_WEIGHTS.keys())
TEXT_FIELDS = {"title", "abstract"}

SEARCH_FREQ_OPTIONS = (
    "Tidak pernah",
    "Jarang",
    "Kadang-kadang",
    "Sering",
    "Sangat sering",
)
FAMILIARITY_OPTIONS = (
    "Belum familiar",
    "Sedikit familiar",
    "Cukup familiar",
    "Sangat familiar",
)
PREFERENCE_OPTIONS = (
    "Daftar A",
    "Daftar B",
    "Keduanya sama membantu",
    "Keduanya kurang membantu",
    "Tidak dapat menilai",
)
LIKERT_OPTIONS = ("1", "2", "3", "4", "5", "TM")
QUESTIONNAIRE_STATEMENTS = (
    ("s1", "Makalah pada peringkat pertama sesuai dengan maksud pencarian."),
    ("s2", "Sebagian besar makalah pada tiga peringkat teratas relevan dengan maksud pencarian."),
    ("s3", "Makalah yang paling relevan muncul lebih awal dalam daftar."),
    ("s4", "Saya menemukan makalah yang sesuai tanpa perlu melihat seluruh daftar."),
    ("s5", "Judul dan cuplikan abstrak membantu saya menilai relevansi makalah."),
    ("s6", "Secara keseluruhan, saya puas dengan hasil pada daftar ini."),
)
QUESTIONNAIRE_CSV_HEADER = [
    "respondent_id",
    "respondent_name",
    "query_id",
    "query_text",
    "search_freq",
    "topic_familiarity",
    "a_s1",
    "a_s2",
    "a_s3",
    "a_s4",
    "a_s5",
    "a_s6",
    "b_s1",
    "b_s2",
    "b_s3",
    "b_s4",
    "b_s5",
    "b_s6",
    "preference",
    "reason",
    "timestamp",
]


def stem_token(token: str) -> str:
    """Lightweight deterministic suffix normalizer for English tokens.

    # ponytail: simple rule-based stemmer; swap in Porter/Snowball stemmer if higher morphological recall is needed.
    """
    if len(token) <= 4 or token.isdigit():
        return token
    if token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if token.endswith("ed"):
        return token[:-2]
    if token.endswith(("sses", "xes", "zes", "ches", "shes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def preprocess_text(
    text: str, stem: bool = True, remove_stopwords: bool = True
) -> list[str]:
    """Lowercase, tokenize alphanumerics, optionally remove stopwords and stem."""
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t.isdigit() or t not in ENGLISH_STOP_WORDS]
    if stem:
        tokens = [stem_token(t) for t in tokens]
    return tokens


def preprocess_field(field: str, text: str) -> list[str]:
    """Field-aware preprocessing preserving author names, years, and category tags."""
    if field in ("authors", "year"):
        return preprocess_text(text, stem=False, remove_stopwords=False)
    if field == "categories":
        tokens: list[str] = []
        for raw in re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", (text or "").lower()):
            tokens.append(raw)
            if "." in raw:
                tokens.extend(raw.split("."))
        return tokens
    if field in TEXT_FIELDS:
        return preprocess_text(text, stem=True, remove_stopwords=True)
    raise ValueError(f"Unknown field: {field}")


class PaperSearchEngine:
    """Inverted-index search engine supporting multi-field BM25F and TF-IDF abstract baseline."""

    def __init__(
        self,
        csv_path: Path | str = DEFAULT_CSV_PATH,
        db_path: Path | str = DEFAULT_DB_PATH,
        rebuild: bool = False,
    ) -> None:
        self.csv_path = Path(csv_path)
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.sync_sqlite(rebuild=rebuild)
        self.build_index()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def sync_sqlite(self, rebuild: bool = False) -> None:
        """Create/refresh SQLite papers table from CSV when missing or stale."""
        needs_load = rebuild or not self.db_path.exists()
        if (
            not needs_load
            and self.csv_path.exists()
            and self.csv_path.stat().st_mtime > self.db_path.stat().st_mtime
        ):
            needs_load = True

        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    doc_id INTEGER PRIMARY KEY,
                    arxiv_id TEXT,
                    title TEXT NOT NULL,
                    authors TEXT NOT NULL,
                    year TEXT NOT NULL,
                    categories TEXT NOT NULL,
                    abstract TEXT NOT NULL,
                    url TEXT
                )
                """
            )
            count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            if not needs_load and count > 0:
                return
            if not self.csv_path.exists():
                raise FileNotFoundError(f"Dataset CSV not found: {self.csv_path}")

            with self.csv_path.open(encoding="utf-8-sig", newline="") as f:
                rows = [
                    (
                        int(r["doc_id"]),
                        r.get("arxiv_id", "").strip(),
                        r["title"].strip(),
                        r["authors"].strip(),
                        r["year"].strip(),
                        r["categories"].strip(),
                        r["abstract"].strip(),
                        r.get("url", "").strip(),
                    )
                    for r in csv.DictReader(f)
                ]
            conn.execute("DELETE FROM papers")
            conn.executemany(
                "INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows
            )

    def build_index(self) -> None:
        """Build multi-field BM25F index and baseline TF-IDF abstract-only index."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, title, authors, year, categories, abstract FROM papers ORDER BY doc_id"
            ).fetchall()

        self.num_docs = len(rows)
        self.dl: dict[str, dict[int, int]] = {f: {} for f in ALL_FIELDS}
        self.postings: dict[str, dict[int, dict[str, int]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        df: Counter[str] = Counter()

        tfidf_counts: dict[int, Counter[str]] = {}
        for row in rows:
            doc_id = int(row["doc_id"])
            doc_terms: set[str] = set()
            for field in ALL_FIELDS:
                tokens = preprocess_field(field, row[field])
                self.dl[field][doc_id] = len(tokens)
                for term, tf in Counter(tokens).items():
                    self.postings[term][doc_id][field] = tf
                    doc_terms.add(term)
            for term in doc_terms:
                df[term] += 1

            # Baseline TF-IDF abstract-only tokens (matching Praktikum_IR_Pencarian_Abstrak.ipynb).
            tfidf_counts[doc_id] = Counter(
                re.findall(r"[a-z0-9]+", (row["abstract"] or "").lower())
            )

        self.avgdl: dict[str, float] = {
            f: (sum(lengths.values()) / self.num_docs if self.num_docs else 1.0) or 1.0
            for f, lengths in self.dl.items()
        }
        self.vocab: dict[str, int] = {
            term: idx for idx, term in enumerate(sorted(df))
        }
        self.idf: dict[str, float] = {
            term: math.log((self.num_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

        tfidf_df = Counter(term for terms in tfidf_counts.values() for term in terms)
        self.tfidf_idf: dict[str, float] = {
            term: 1.0 + math.log((1 + self.num_docs) / (1 + freq))
            for term, freq in tfidf_df.items()
        }
        self.tfidf_postings: dict[str, dict[int, float]] = defaultdict(dict)
        self.tfidf_norms: dict[int, float] = {}
        for doc_id, terms in tfidf_counts.items():
            weights = {t: tf * self.tfidf_idf[t] for t, tf in terms.items()}
            self.tfidf_norms[doc_id] = math.sqrt(sum(w * w for w in weights.values())) or 1.0
            for term, weight in weights.items():
                self.tfidf_postings[term][doc_id] = weight

    def _fetch_results(
        self,
        ranked: list[tuple[int, float]],
        matched_fields_map: dict[int, list[str]],
    ) -> list[dict]:
        """Hydrate ranked (doc_id, score) tuples with paper metadata from SQLite."""
        if not ranked:
            return []
        doc_ids = [doc_id for doc_id, _ in ranked]
        placeholders = ",".join("?" for _ in doc_ids)
        with self._connect() as conn:
            meta_rows = {
                int(r["doc_id"]): dict(r)
                for r in conn.execute(
                    f"SELECT doc_id, arxiv_id, title, authors, year, categories, abstract, url "
                    f"FROM papers WHERE doc_id IN ({placeholders})",
                    doc_ids,
                ).fetchall()
            }
        return [
            {
                "rank": rank,
                "doc_id": doc_id,
                "score": round(score, 4),
                "matched_fields": matched_fields_map[doc_id],
                **meta_rows[doc_id],
            }
            for rank, (doc_id, score) in enumerate(ranked, 1)
        ]

    def _query_terms_by_field(self, query: str, field: str) -> list[dict[str, tuple[str, ...]]]:
        """Map each unique query unit to candidate indexed terms per active field."""
        if field != "all":
            seen: set[str] = set()
            units = []
            for tok in preprocess_field(field, query):
                if tok not in seen:
                    seen.add(tok)
                    units.append({field: (tok,)})
            return units

        seen_raw: set[str] = set()
        units = []
        for raw in re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", (query or "").lower()):
            if raw in seen_raw:
                continue
            if not raw.isdigit() and raw in ENGLISH_STOP_WORDS:
                continue
            seen_raw.add(raw)
            text_terms = tuple(
                dict.fromkeys(preprocess_text(raw, stem=True, remove_stopwords=True))
            )
            meta_terms = tuple(
                dict.fromkeys(preprocess_text(raw, stem=False, remove_stopwords=False))
            )
            cat_terms = (raw, *raw.split(".")) if "." in raw else (raw,)
            unit: dict[str, tuple[str, ...]] = {}
            if text_terms:
                unit["title"] = text_terms
                unit["abstract"] = text_terms
            if meta_terms:
                unit["authors"] = meta_terms
                unit["year"] = meta_terms
            unit["categories"] = tuple(dict.fromkeys(cat_terms))
            units.append(unit)
        return units

    def search(
        self, query: str, field: str = "all", k: int = 10, k1: float = 1.5
    ) -> list[dict]:
        """Rank documents using multi-field BM25F and return top-k metadata dicts."""
        if k < 1:
            raise ValueError("k must be >= 1")
        if field != "all" and field not in ALL_FIELDS:
            raise ValueError(f"field must be 'all' or one of {ALL_FIELDS}")

        active_fields = ALL_FIELDS if field == "all" else (field,)
        query_units = self._query_terms_by_field(query, field)
        if not query_units:
            return []

        scores: dict[int, float] = defaultdict(float)
        matched_fields: dict[int, set[str]] = defaultdict(set)

        for unit in query_units:
            doc_pseudo_tf: dict[int, float] = defaultdict(float)
            rep_idf = 0.0
            for f in active_fields:
                terms = unit.get(f, ())
                if not terms:
                    continue
                w_f = FIELD_WEIGHTS[f]
                b_f = FIELD_B[f]
                avgdl_f = self.avgdl[f]
                for term in terms:
                    plist = self.postings.get(term)
                    if not plist:
                        continue
                    rep_idf = max(rep_idf, self.idf[term])
                    for doc_id, field_tfs in plist.items():
                        tf = field_tfs.get(f, 0)
                        if tf:
                            norm = 1.0 - b_f + b_f * (self.dl[f][doc_id] / avgdl_f)
                            doc_pseudo_tf[doc_id] += w_f * tf / norm
                            matched_fields[doc_id].add(f)

            for doc_id, pseudo_tf in doc_pseudo_tf.items():
                if pseudo_tf > 0 and rep_idf > 0:
                    scores[doc_id] += (
                        rep_idf * (pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1)
                    )

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        ordered_map = {
            doc_id: [f for f in ALL_FIELDS if f in matched_fields[doc_id]]
            for doc_id, _ in ranked
        }
        return self._fetch_results(ranked, ordered_map)

    def search_tfidf_abstract(self, query: str, k: int = 5) -> list[dict]:
        """Baseline TF-IDF cosine ranking on abstract only (Praktikum IR baseline)."""
        if k < 1:
            raise ValueError("k must be >= 1")
        q_tf = Counter(re.findall(r"[a-z0-9]+", (query or "").lower()))
        q_weights = {t: tf * self.tfidf_idf[t] for t, tf in q_tf.items() if t in self.tfidf_idf}
        qnorm = math.sqrt(sum(w * w for w in q_weights.values()))
        if not qnorm:
            return []

        dots: dict[int, float] = defaultdict(float)
        for term, qw in q_weights.items():
            for doc_id, dw in self.tfidf_postings[term].items():
                dots[doc_id] += qw * dw

        ranked = sorted(
            ((doc_id, dot / (qnorm * self.tfidf_norms[doc_id])) for doc_id, dot in dots.items()),
            key=lambda item: (-item[1], item[0]),
        )[:k]
        return self._fetch_results(ranked, {doc_id: ["abstract"] for doc_id, _ in ranked})


def _summarize_likert(values: list[str]) -> dict:
    """Compute numeric mean, sample sd, agree % (4/5), and TM count for Likert items."""
    nums = [int(v) for v in values if v in ("1", "2", "3", "4", "5")]
    tm_count = sum(1 for v in values if v == "TM")
    if not nums:
        return {"n_numeric": 0, "tm_count": tm_count, "mean": None, "sd": None, "agree_pct": None}
    return {
        "n_numeric": len(nums),
        "tm_count": tm_count,
        "mean": round(sum(nums) / len(nums), 4),
        "sd": round(statistics.stdev(nums), 4) if len(nums) >= 2 else 0.0,
        "agree_pct": round(100.0 * sum(1 for x in nums if x >= 4) / len(nums), 2),
    }


def _distribution(values: list[str], options: tuple[str, ...]) -> list[dict]:
    counts = Counter(values)
    total = len(values) or 1
    return [
        {"label": opt, "count": counts[opt], "pct": round(100.0 * counts[opt] / total, 2)}
        for opt in options
    ]


def evaluate_questionnaire(csv_path: Path | str) -> dict:
    """Summarize A/B questionnaire responses, Likert stats, Wilcoxon p-value, and preferences."""
    path = Path(csv_path)
    empty = {
        "n_responses": 0,
        "n_respondents": 0,
        "meets_min_20": False,
        "overall": {
            "mean_a": None,
            "sd_a": None,
            "mean_b": None,
            "sd_b": None,
            "delta": None,
            "wilcoxon_p": None,
        },
        "statements": [],
        "preferences": _distribution([], PREFERENCE_OPTIONS),
        "profile": {
            "search_freq": _distribution([], SEARCH_FREQ_OPTIONS),
            "topic_familiarity": _distribution([], FAMILIARITY_OPTIONS),
        },
        "per_query": [],
        "reasons": [],
    }
    if not path.exists():
        return empty

    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return empty

    respondents = {r["respondent_id"].strip() for r in rows if r.get("respondent_id")}
    stmt_cols = [(key, text) for key, text in QUESTIONNAIRE_STATEMENTS]
    statements_summary = []
    for key, text in stmt_cols:
        a_vals = [r[f"a_{key}"].strip() for r in rows]
        b_vals = [r[f"b_{key}"].strip() for r in rows]
        sa = _summarize_likert(a_vals)
        sb = _summarize_likert(b_vals)
        delta = (
            round(sb["mean"] - sa["mean"], 4)
            if sa["mean"] is not None and sb["mean"] is not None
            else None
        )
        statements_summary.append(
            {
                "key": key,
                "statement": text,
                "mean_a": sa["mean"],
                "sd_a": sa["sd"],
                "agree_pct_a": sa["agree_pct"],
                "tm_a": sa["tm_count"],
                "mean_b": sb["mean"],
                "sd_b": sb["sd"],
                "agree_pct_b": sb["agree_pct"],
                "tm_b": sb["tm_count"],
                "delta": delta,
            }
        )

    row_a_means: list[float] = []
    row_b_means: list[float] = []
    paired_a: list[float] = []
    paired_b: list[float] = []
    by_query: dict[str, list[tuple[dict, float | None, float | None]]] = defaultdict(list)
    reasons = []

    for r in rows:
        a_nums = [int(r[f"a_{k}"]) for k, _ in stmt_cols if r[f"a_{k}"].strip() in ("1", "2", "3", "4", "5")]
        b_nums = [int(r[f"b_{k}"]) for k, _ in stmt_cols if r[f"b_{k}"].strip() in ("1", "2", "3", "4", "5")]
        a_m = (sum(a_nums) / len(a_nums)) if a_nums else None
        b_m = (sum(b_nums) / len(b_nums)) if b_nums else None
        if a_m is not None:
            row_a_means.append(a_m)
        if b_m is not None:
            row_b_means.append(b_m)
        if a_m is not None and b_m is not None:
            paired_a.append(a_m)
            paired_b.append(b_m)
        by_query[r["query_id"].strip()].append((r, a_m, b_m))

        reason_txt = (r.get("reason") or "").strip()
        if reason_txt:
            reasons.append(
                {
                    "respondent_id": r["respondent_id"].strip(),
                    "query_id": r["query_id"].strip(),
                    "preference": r["preference"].strip(),
                    "reason": reason_txt,
                }
            )

    mean_a = round(sum(row_a_means) / len(row_a_means), 4) if row_a_means else None
    mean_b = round(sum(row_b_means) / len(row_b_means), 4) if row_b_means else None
    overall_delta = round(mean_b - mean_a, 4) if mean_a is not None and mean_b is not None else None

    wilcoxon_p = None
    if wilcoxon is not None and len(paired_a) >= 2 and any(abs(b - a) > 1e-12 for a, b in zip(paired_a, paired_b)):
        try:
            wilcoxon_p = round(float(wilcoxon(paired_b, paired_a).pvalue), 4)
        except ValueError:
            wilcoxon_p = None

    per_query = []
    for qid in sorted(by_query):
        items = by_query[qid]
        qtext = items[0][0]["query_text"].strip()
        qa = [am for _, am, _ in items if am is not None]
        qb = [bm for _, _, bm in items if bm is not None]
        prefs = Counter(r["preference"].strip() for r, _, _ in items)
        per_query.append(
            {
                "query_id": qid,
                "query_text": qtext,
                "n_responses": len(items),
                "mean_a": round(sum(qa) / len(qa), 4) if qa else None,
                "mean_b": round(sum(qb) / len(qb), 4) if qb else None,
                "pref_a": prefs["Daftar A"],
                "pref_b": prefs["Daftar B"],
                "pref_tie": prefs["Keduanya sama membantu"] + prefs["Keduanya kurang membantu"] + prefs["Tidak dapat menilai"],
            }
        )

    return {
        "n_responses": len(rows),
        "n_respondents": len(respondents),
        "meets_min_20": len(respondents) >= 20,
        "overall": {
            "mean_a": mean_a,
            "sd_a": round(statistics.stdev(row_a_means), 4) if len(row_a_means) >= 2 else 0.0,
            "mean_b": mean_b,
            "sd_b": round(statistics.stdev(row_b_means), 4) if len(row_b_means) >= 2 else 0.0,
            "delta": overall_delta,
            "wilcoxon_p": wilcoxon_p,
        },
        "statements": statements_summary,
        "preferences": _distribution([r["preference"].strip() for r in rows], PREFERENCE_OPTIONS),
        "profile": {
            "search_freq": _distribution([r["search_freq"].strip() for r in rows], SEARCH_FREQ_OPTIONS),
            "topic_familiarity": _distribution([r["topic_familiarity"].strip() for r in rows], FAMILIARITY_OPTIONS),
        },
        "per_query": per_query,
        "reasons": reasons,
    }


def _self_check() -> None:
    """Verify preprocessing, BM25F, TF-IDF baseline, tie-breaking, and A/B evaluation."""
    assert stem_token("networks") == "network"
    assert stem_token("learning") == "learn"
    assert stem_token("queries") == "query"
    assert stem_token("corpus") == "corpus"
    assert preprocess_field("authors", "Alice May") == ["alice", "may"]
    assert preprocess_field("categories", "cs.IR") == ["cs.ir", "cs", "ir"]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        csv_p = tmp_dir / "papers.csv"
        db_p = tmp_dir / "papers.sqlite"
        with csv_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["doc_id", "arxiv_id", "title", "authors", "year", "categories", "abstract", "url"],
            )
            w.writeheader()
            w.writerows(
                [
                    {
                        "doc_id": 1,
                        "arxiv_id": "2401.0001",
                        "title": "Neural Information Retrieval",
                        "authors": "Alice May; Bob Chen",
                        "year": "2024",
                        "categories": "cs.IR",
                        "abstract": "Dense passage retrieval improves ranking accuracy.",
                        "url": "https://arxiv.org/abs/2401.0001",
                    },
                    {
                        "doc_id": 2,
                        "arxiv_id": "2401.0002",
                        "title": "Graph Transformers",
                        "authors": "Carol Zhang",
                        "year": "2023",
                        "categories": "cs.LG",
                        "abstract": "Graph models learn node embeddings.",
                        "url": "https://arxiv.org/abs/2401.0002",
                    },
                    {
                        "doc_id": 3,
                        "arxiv_id": "2401.0003",
                        "title": "Graph Transformers",
                        "authors": "Carol Zhang",
                        "year": "2023",
                        "categories": "cs.LG",
                        "abstract": "Graph models learn node embeddings.",
                        "url": "https://arxiv.org/abs/2401.0003",
                    },
                ]
            )

        eng = PaperSearchEngine(csv_p, db_p, rebuild=True)
        assert eng.search("") == []
        assert eng.search("the and of") == []
        assert eng.search("zzzzoutofvocabzzzz") == []
        assert eng.search_tfidf_abstract("") == []
        assert eng.search("Alice May", field="authors")[0]["doc_id"] == 1
        assert eng.search("2024", field="year")[0]["doc_id"] == 1
        assert eng.search("cs.IR", field="categories")[0]["doc_id"] == 1
        assert eng.search("passage ranking", field="abstract")[0]["doc_id"] == 1
        assert eng.search_tfidf_abstract("passage ranking")[0]["doc_id"] == 1
        tied = eng.search("Graph Transformers", field="title")
        assert [r["doc_id"] for r in tied] == [2, 3]

        q_csv = tmp_dir / "q.csv"
        with q_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(QUESTIONNAIRE_CSV_HEADER)
            w.writerow(["R001", "A", "Q01", "test", "Sering", "Cukup familiar", "3", "3", "3", "3", "4", "TM", "5", "5", "4", "4", "5", "5", "Daftar B", "Lebih relevan", "2026-01-01"])
            w.writerow(["R002", "B", "Q01", "test", "Jarang", "Sedikit familiar", "2", "3", "2", "3", "4", "3", "4", "4", "4", "5", "4", "4", "Daftar B", "", "2026-01-01"])
        ev = evaluate_questionnaire(q_csv)
        assert ev["n_respondents"] == 2
        assert ev["meets_min_20"] is False
        assert ev["statements"][5]["tm_a"] == 1
        assert ev["overall"]["mean_b"] > ev["overall"]["mean_a"]
        assert len(ev["reasons"]) == 1

    print("All search_engine self-checks passed.")


if __name__ == "__main__":
    _self_check()
