"""Multi-field academic paper search engine (SQLite + BM25F) and evaluation suite."""

from __future__ import annotations

import csv
import math
import re
import sqlite3
import tempfile
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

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
    """Inverted-index multi-field BM25F search engine backed by SQLite."""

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
        """Build multi-field inverted index, vocabulary, BM25 IDF, and field lengths."""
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
            # Collect per-doc normalized pseudo-tf across active fields for this query concept.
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

        if not scores:
            return []

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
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

        results = []
        for rank, (doc_id, score) in enumerate(ranked, 1):
            meta = meta_rows[doc_id]
            ordered_fields = [f for f in ALL_FIELDS if f in matched_fields[doc_id]]
            results.append(
                {
                    "rank": rank,
                    "doc_id": doc_id,
                    "score": round(score, 4),
                    "matched_fields": ordered_fields,
                    **meta,
                }
            )
        return results


def _fleiss_kappa(item_ratings: list[list[int]], categories: tuple[int, ...] = (0, 1, 2)) -> float | None:
    """Compute Fleiss' Kappa over items sharing the modal rater count >= 2."""
    eligible = [r for r in item_ratings if len(r) >= 2]
    if not eligible:
        return None
    modal_n = Counter(len(r) for r in eligible).most_common(1)[0][0]
    items = [r for r in eligible if len(r) == modal_n]
    if not items or modal_n < 2:
        return None

    n_items = len(items)
    n_raters = modal_n
    cat_totals = Counter()
    p_i_sum = 0.0
    for ratings in items:
        counts = Counter(ratings)
        for cat in categories:
            cat_totals[cat] += counts[cat]
        p_i_sum += (sum(counts[c] ** 2 for c in categories) - n_raters) / (
            n_raters * (n_raters - 1)
        )

    p_bar = p_i_sum / n_items
    total_assign = n_items * n_raters
    p_e = sum((cat_totals[c] / total_assign) ** 2 for c in categories)
    if abs(1.0 - p_e) < 1e-12:
        return 1.0
    return (p_bar - p_e) / (1.0 - p_e)


def evaluate_judgements(csv_path: Path | str, k: int = 5) -> dict:
    """Compute P@k, Strict P@k, MAP@k, MRR, nDCG@k, and inter-annotator agreement."""
    path = Path(csv_path)
    empty = {
        "n_respondents": 0,
        "meets_min_20": False,
        "n_queries": 0,
        "n_ratings": 0,
        "macro": {
            f"precision@{k}": 0.0,
            f"strict_precision@{k}": 0.0,
            f"map@{k}": 0.0,
            "mrr": 0.0,
            f"ndcg@{k}": 0.0,
        },
        "agreement": {
            "exact_agreement_pct": None,
            "binary_agreement_pct": None,
            "fleiss_kappa": None,
        },
        "per_query": [],
    }
    if not path.exists():
        return empty

    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return empty

    respondents: set[str] = set()
    query_texts: dict[str, str] = {}
    grouped: dict[str, dict[tuple[int, int], list[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        rid = row["respondent_id"].strip()
        qid = row["query_id"].strip()
        rank = int(row["rank"])
        doc_id = int(row["doc_id"])
        rel = int(row["relevance"])
        if rel not in (0, 1, 2):
            raise ValueError(f"Invalid relevance score {rel}; expected 0, 1, or 2.")
        respondents.add(rid)
        query_texts[qid] = row["query_text"].strip()
        grouped[qid][(rank, doc_id)].append(rel)

    per_query = []
    all_item_ratings: list[list[int]] = []
    exact_pairs = exact_match = binary_match = 0

    for qid in sorted(grouped):
        items = []
        for (rank, doc_id), rels in sorted(grouped[qid].items()):
            all_item_ratings.append(rels)
            n = len(rels)
            if n >= 2:
                for i in range(n):
                    for j in range(i + 1, n):
                        exact_pairs += 1
                        if rels[i] == rels[j]:
                            exact_match += 1
                        if (rels[i] >= 1) == (rels[j] >= 1):
                            binary_match += 1

            mean_rel = sum(rels) / n
            majority_rel = 1 if (sum(1 for r in rels if r >= 1) / n) >= 0.5 else 0
            strict_rel = 1 if (sum(1 for r in rels if r == 2) / n) >= 0.5 else 0
            items.append(
                {
                    "rank": rank,
                    "doc_id": doc_id,
                    "mean_rel": mean_rel,
                    "majority_rel": majority_rel,
                    "strict_rel": strict_rel,
                }
            )

        top_k = items[:k]
        p_at_k = sum(d["majority_rel"] for d in top_k) / k
        strict_p_at_k = sum(d["strict_rel"] for d in top_k) / k

        rel_hits = 0
        ap_sum = 0.0
        rr = 0.0
        for idx, d in enumerate(top_k, 1):
            if d["majority_rel"]:
                if rr == 0.0:
                    rr = 1.0 / idx
                rel_hits += 1
                ap_sum += rel_hits / idx
        ap_at_k = (ap_sum / rel_hits) if rel_hits else 0.0

        dcg = sum(d["mean_rel"] / math.log2(idx + 1) for idx, d in enumerate(top_k, 1))
        ideal = sorted((d["mean_rel"] for d in items), reverse=True)[:k]
        idcg = sum(g / math.log2(idx + 1) for idx, g in enumerate(ideal, 1))
        ndcg = (dcg / idcg) if idcg > 0 else 0.0

        per_query.append(
            {
                "query_id": qid,
                "query_text": query_texts[qid],
                "n_docs": len(items),
                f"precision@{k}": round(p_at_k, 4),
                f"strict_precision@{k}": round(strict_p_at_k, 4),
                f"ap@{k}": round(ap_at_k, 4),
                "rr": round(rr, 4),
                f"ndcg@{k}": round(ndcg, 4),
            }
        )

    nq = len(per_query)
    kappa = _fleiss_kappa(all_item_ratings)
    return {
        "n_respondents": len(respondents),
        "meets_min_20": len(respondents) >= 20,
        "n_queries": nq,
        "n_ratings": len(rows),
        "macro": {
            f"precision@{k}": round(sum(q[f"precision@{k}"] for q in per_query) / nq, 4),
            f"strict_precision@{k}": round(
                sum(q[f"strict_precision@{k}"] for q in per_query) / nq, 4
            ),
            f"map@{k}": round(sum(q[f"ap@{k}"] for q in per_query) / nq, 4),
            "mrr": round(sum(q["rr"] for q in per_query) / nq, 4),
            f"ndcg@{k}": round(sum(q[f"ndcg@{k}"] for q in per_query) / nq, 4),
        },
        "agreement": {
            "exact_agreement_pct": round(100.0 * exact_match / exact_pairs, 2)
            if exact_pairs
            else None,
            "binary_agreement_pct": round(100.0 * binary_match / exact_pairs, 2)
            if exact_pairs
            else None,
            "fleiss_kappa": round(kappa, 4) if kappa is not None else None,
        },
        "per_query": per_query,
    }


def _self_check() -> None:
    """Verify preprocessing, multi-field BM25F search, tie-breaking, and evaluation."""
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
                fieldnames=[
                    "doc_id",
                    "arxiv_id",
                    "title",
                    "authors",
                    "year",
                    "categories",
                    "abstract",
                    "url",
                ],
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
        assert eng.search("Alice May", field="authors")[0]["doc_id"] == 1
        assert eng.search("2024", field="year")[0]["doc_id"] == 1
        assert eng.search("cs.IR", field="categories")[0]["doc_id"] == 1
        assert eng.search("passage ranking", field="abstract")[0]["doc_id"] == 1
        assert eng.search("neural retrieval")[0]["doc_id"] == 1
        tied = eng.search("Graph Transformers", field="title")
        assert [r["doc_id"] for r in tied] == [2, 3]

        eval_p = tmp_dir / "eval.csv"
        with eval_p.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "respondent_id",
                    "respondent_name",
                    "query_id",
                    "query_text",
                    "rank",
                    "doc_id",
                    "relevance",
                    "timestamp",
                ]
            )
            for rid in ("R1", "R2"):
                for rank, rel in [(1, 2), (2, 1), (3, 0), (4, 0), (5, 0)]:
                    w.writerow([rid, rid, "Q01", "neural", rank, rank, rel, "2026-01-01"])
        ev = evaluate_judgements(eval_p, k=5)
        assert ev["n_respondents"] == 2
        assert ev["meets_min_20"] is False
        assert ev["macro"]["precision@5"] == 0.4
        assert ev["macro"]["map@5"] == 1.0
        assert ev["macro"]["mrr"] == 1.0
        assert ev["macro"]["ndcg@5"] == 1.0
        assert ev["agreement"]["fleiss_kappa"] == 1.0

    print("All search_engine self-checks passed.")


if __name__ == "__main__":
    _self_check()
