#!/usr/bin/env python3
"""OpenAlex fetcher for the NORA lit-review skill.

Same call shape as the arxiv_fetch.py / semantic_scholar_fetch.py scripts that
lit-review expects:

    python3 tools/openalex_fetch.py search "QUERY" --max 10
    python3 tools/openalex_fetch.py search "QUERY" --max 20 --from-year 2019 --sort cited
    python3 tools/openalex_fetch.py search "QUERY" --md          # markdown table instead of JSON
    python3 tools/openalex_fetch.py search "QUERY" --cache output/paper-cache
    python3 tools/openalex_fetch.py get W2741809807             # one work by OpenAlex ID or DOI

No API key. Set OPENALEX_MAILTO=you@example.org to join the polite pool
(higher rate limit); it is only ever sent to api.openalex.org.
"""
import argparse
import json
import os
import re
import sys
import time

import requests

API = "https://api.openalex.org"
FIELDS = ",".join([
    "id", "doi", "title", "publication_year", "publication_date", "type",
    "cited_by_count", "primary_location", "open_access", "authorships",
    "abstract_inverted_index", "topics", "referenced_works_count",
])
SORTS = {"relevance": "relevance_score:desc", "cited": "cited_by_count:desc",
         "date": "publication_date:desc"}


def _params(extra):
    p = dict(extra)
    mailto = os.environ.get("OPENALEX_MAILTO")
    if mailto:
        p["mailto"] = mailto
    return p


def _get(path, params, retries=3):
    for attempt in range(retries):
        r = requests.get(f"{API}/{path}", params=_params(params), timeout=30)
        if r.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()


def _abstract(inv):
    if not inv:
        return ""
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def _slim(w):
    loc = w.get("primary_location") or {}
    src = loc.get("source") or {}
    oa = w.get("open_access") or {}
    return {
        "openalex_id": (w.get("id") or "").rsplit("/", 1)[-1],
        "doi": (w.get("doi") or "").replace("https://doi.org/", "") or None,
        "title": w.get("title"),
        "year": w.get("publication_year"),
        "date": w.get("publication_date"),
        "type": w.get("type"),
        "venue": src.get("display_name"),
        "authors": [a["author"]["display_name"] for a in w.get("authorships", [])
                    if a.get("author")],
        "cited_by_count": w.get("cited_by_count", 0),
        "is_oa": oa.get("is_oa", False),
        "oa_url": oa.get("oa_url"),
        "topics": [t["display_name"] for t in (w.get("topics") or [])[:3]],
        "abstract": _abstract(w.get("abstract_inverted_index")),
    }


def search(args):
    filters = ["type:article|review|preprint|book-chapter"]
    if args.from_year:
        filters.append(f"publication_year:>{args.from_year - 1}")
    if args.oa_only:
        filters.append("is_oa:true")
    if args.tight:
        # match the query against title+abstract only, not full text / fuzzy
        filters.append(f"title_and_abstract.search:{args.query}")
        params = {}
    else:
        params = {"search": args.query}
    params.update({
        "filter": ",".join(filters),
        "sort": SORTS[args.sort],
        "per-page": min(args.max, 200),
        "select": FIELDS,
    })
    data = _get("works", params)
    works = [_slim(w) for w in data.get("results", [])]
    out = {"query": args.query, "total_hits": data["meta"]["count"], "results": works}
    if args.cache:
        os.makedirs(args.cache, exist_ok=True)
        for w in works:
            with open(os.path.join(args.cache, f"openalex_{w['openalex_id']}.json"), "w") as f:
                json.dump(w, f, indent=2)
    if args.md:
        print(f"OpenAlex: {out['total_hits']} hits for '{args.query}' (showing {len(works)})\n")
        print("| # | Year | Title | Venue | Cites | OA | ID |")
        print("|---|------|-------|-------|-------|----|----|")
        for i, w in enumerate(works, 1):
            t = re.sub(r"\s+", " ", w["title"] or "")[:90]
            print(f"| {i} | {w['year']} | {t} | {w['venue'] or '-'} | {w['cited_by_count']} | "
                  f"{'Y' if w['is_oa'] else 'N'} | {w['doi'] or w['openalex_id']} |")
    else:
        json.dump(out, sys.stdout, indent=2)
        print()


def get(args):
    ident = args.id
    if ident.startswith("10."):
        ident = f"https://doi.org/{ident}"
    w = _get(f"works/{ident}", {"select": FIELDS})
    json.dump(_slim(w), sys.stdout, indent=2)
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--max", type=int, default=10)
    s.add_argument("--from-year", type=int, default=None)
    s.add_argument("--sort", choices=SORTS, default="relevance")
    s.add_argument("--oa-only", action="store_true")
    s.add_argument("--tight", action="store_true", help="title+abstract match only")
    s.add_argument("--md", action="store_true", help="markdown table output")
    s.add_argument("--cache", default=None, help="dir to write one JSON per work")
    s.set_defaults(fn=search)
    g = sub.add_parser("get")
    g.add_argument("id", help="OpenAlex ID (W…) or DOI")
    g.set_defaults(fn=get)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
