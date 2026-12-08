"""Fetch real CS/AI academic papers from the arXiv Atom API into data/papers.csv."""

import csv
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ATOM_NS = "{http://www.w3.org/2005/Atom}"
CATEGORIES = ("cat:cs.IR", "cat:cs.CL", "cat:cs.LG", "cat:cs.CV")
OUT_PATH = Path(__file__).parent / "data" / "papers.csv"
HEADERS = {"User-Agent": "UAS-IR-PaperSearch/1.0"}


def fetch_category(search_query: str, max_results: int = 45) -> list[dict]:
    """Fetch and parse arXiv entries for a single category query."""
    params = urllib.parse.urlencode(
        {
            "search_query": search_query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    req = urllib.request.Request(
        f"https://export.arxiv.org/api/query?{params}", headers=HEADERS
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        root = ET.fromstring(resp.read())

    rows = []
    for entry in root.findall(f"{ATOM_NS}entry"):
        url = (entry.findtext(f"{ATOM_NS}id") or "").strip()
        arxiv_id = url.rstrip("/").split("/")[-1]
        title = " ".join((entry.findtext(f"{ATOM_NS}title") or "").split())
        authors = "; ".join(
            " ".join((a.findtext(f"{ATOM_NS}name") or "").split())
            for a in entry.findall(f"{ATOM_NS}author")
            if (a.findtext(f"{ATOM_NS}name") or "").strip()
        )
        year = (entry.findtext(f"{ATOM_NS}published") or "")[:4]
        categories = " ".join(
            c.attrib["term"]
            for c in entry.findall(f"{ATOM_NS}category")
            if c.attrib.get("term")
        )
        abstract = " ".join((entry.findtext(f"{ATOM_NS}summary") or "").split())
        if arxiv_id and title and authors and len(abstract.split()) >= 20:
            rows.append(
                {
                    "arxiv_id": arxiv_id,
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "categories": categories,
                    "abstract": abstract,
                    "url": url,
                }
            )
    return rows


def main() -> None:
    seen: set[str] = set()
    papers: list[dict] = []
    for i, cat in enumerate(CATEGORIES):
        if i:
            time.sleep(2.5)
        batch = fetch_category(cat)
        added = 0
        for row in batch:
            if row["arxiv_id"] not in seen:
                seen.add(row["arxiv_id"])
                papers.append(row)
                added += 1
        print(f"{cat}: fetched {len(batch)}, added {added} unique")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "doc_id",
        "arxiv_id",
        "title",
        "authors",
        "year",
        "categories",
        "abstract",
        "url",
    ]
    with OUT_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for doc_id, row in enumerate(papers, 1):
            writer.writerow({"doc_id": doc_id, **row})
    print(f"Saved {len(papers)} papers to {OUT_PATH}")


if __name__ == "__main__":
    main()
