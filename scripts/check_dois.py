"""check_dois.py - check every reference of the paper that carries a DOI or an arXiv link.

For each \\bibitem of paper/main.tex and paper/supp.tex:
  * a DOI (doi.org link) is resolved through doi.org with content negotiation
    (Accept: application/vnd.citationstyles.csl+json), which serves Crossref and DataCite DOIs alike
    (DataCite: arXiv 10.48550, Zenodo 10.5281, CRAN 10.32614);
  * an arXiv link without a DOI is checked against the arXiv API.
The registered title must appear in the reference text (allowing for LaTeX markup, case and punctuation), and the
year of the \\bibitem label must be one of the registered years (issued, print, online; arXiv: first or last version).

Usage:
  python scripts/check_dois.py [--files paper/main.tex paper/supp.tex] [--threshold 0.85] [--keys k1 k2 ...]
Exit status 1 if any reference fails.
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = "doi-title-check/1.1 (bibliography audit script)"
DOI_RE = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:)(10\.\d{4,9}/[^\s}{\\]+)", re.I)
ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
CSL = "application/vnd.citationstyles.csl+json"
ATOM = "{http://www.w3.org/2005/Atom}"
SPECIAL = ["hornung2026", "hong2026", "mackinnon2026", "obuchowski1995", "hillis2007"]

LATEX_ACCENTS = {r"\"a": "a", r"\"o": "o", r"\"u": "u", r"\'e": "e", r"\'a": "a", r"\v{s}": "s", r"\O": "o", r"\l": "l"}


def bib_entries(tex: str) -> list[tuple[str, str, str | None]]:
    """Return (key, text, year of the label) for every \\bibitem in the thebibliography environment."""
    m = re.search(r"\\begin\{thebibliography\}.*?\n(.*)\\end\{thebibliography\}", tex, re.S)
    if not m:
        return []
    parts = re.split(r"\\bibitem(\[[^\]]*\])?\{([^}]*)\}", m.group(1))
    out = []
    for i in range(1, len(parts) - 2, 3):
        label, key, text = parts[i] or "", parts[i + 1], parts[i + 2]
        y = re.search(r"\((\d{4})[a-z]?\)\]$", label)
        out.append((key, text, y.group(1) if y else None))
    return out


def normalize(s: str) -> str:
    for k, v in LATEX_ACCENTS.items():
        s = s.replace(k, v)
    s = re.sub(r"\\(textit|emph|textbf|texttt|mathrm|text)\{([^}]*)\}", r"\2", s)
    s = re.sub(r"<[^>]+>", " ", s)  # JATS tags in registered titles
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"\$[^$]*\$", " ", s)
    s = re.sub(r"\\[a-zA-Z]+", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def fetch(url: str, accept: str) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 406):
                return None
            if e.code == 429 or e.code >= 500:
                time.sleep(3 + 4 * attempt)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(3 + 4 * attempt)
    return None


def csl_years(rec: dict) -> set[str]:
    ys = set()
    for f in ("issued", "published-print", "published-online", "published", "created"):
        dp = (rec.get(f) or {}).get("date-parts") or []
        if dp and dp[0] and dp[0][0]:
            ys.add(str(dp[0][0]))
    return ys


def by_doi(doi: str) -> tuple[str | None, set[str], str]:
    raw = fetch("https://doi.org/" + urllib.parse.quote(doi, safe="/"), CSL)
    if not raw:
        return None, set(), "-"
    rec = json.loads(raw)
    title = rec.get("title")
    if isinstance(title, list):
        title = title[0] if title else None
    src = "datacite" if doi.lower().startswith(("10.48550", "10.5281", "10.32614")) else "doi.org"
    years = csl_years(rec)
    if "created" in rec and src != "datacite":  # Crossref 'created' is the deposit date, not a publication year
        years = csl_years({k: v for k, v in rec.items() if k != "created"}) or years
    return title, years, src


def by_arxiv(aid: str) -> tuple[str | None, set[str], str]:
    raw = fetch(f"https://export.arxiv.org/api/query?id_list={aid}", "application/atom+xml")
    if not raw:
        return None, set(), "-"
    entry = ET.fromstring(raw).find(f"{ATOM}entry")
    if entry is None or entry.find(f"{ATOM}title") is None:
        return None, set(), "-"
    years = {e.text[:4] for e in (entry.find(f"{ATOM}published"), entry.find(f"{ATOM}updated")) if e is not None}
    return " ".join(entry.find(f"{ATOM}title").text.split()), years, "arxiv"


def title_score(title: str, entry: str) -> float:
    """Best match of the registered title against any window of the reference text of the same length."""
    t, e = normalize(title), normalize(entry)
    if not t:
        return 0.0
    if t in e:
        return 1.0
    n, ew = len(t.split()), e.split()
    return max(
        difflib.SequenceMatcher(None, t, " ".join(ew[i:i + n])).ratio() for i in range(max(1, len(ew) - n + 1))
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", default=["paper/main.tex", "paper/supp.tex"])
    ap.add_argument("--threshold", type=float, default=0.85)
    ap.add_argument("--keys", nargs="*", default=None, help="check only these bibitem keys")
    a = ap.parse_args()
    failures, special, checked = [], {}, 0
    for f in a.files:
        tex = (ROOT / f).read_text(encoding="utf-8")
        for key, text, year in bib_entries(tex):
            if a.keys and key not in a.keys:
                continue
            ids = [("doi", d.rstrip(".,;")) for d in sorted(set(DOI_RE.findall(text)))]
            if not ids:
                ids = [("arxiv", x) for x in sorted(set(ARXIV_RE.findall(text)))]
            for kind, ident in ids:
                checked += 1
                title, years, src = by_doi(ident) if kind == "doi" else by_arxiv(ident)
                if title is None:
                    msg = "does not resolve"
                    ok_t = ok_y = False
                    s = 0.0
                else:
                    s = title_score(title, text)
                    ok_t = s >= a.threshold
                    ok_y = year is None or year in years
                    msg = "; ".join(
                        m for m, bad in (
                            (f"title differs (score {s:.2f})", not ok_t),
                            (f"year {year} not in registered {sorted(years)}", not ok_y),
                        ) if bad
                    )
                ok = ok_t and ok_y
                line = f"{'ok  ' if ok else 'FAIL'}  {f}:{key}  {kind}:{ident}  [{src}] title {s:.2f} year {year}/{sorted(years)}"
                print(line, flush=True)
                if key in SPECIAL:
                    special[key] = (line, title)
                if not ok:
                    failures.append((f, key, f"{kind}:{ident}", msg, title))
                time.sleep(0.3 if kind == "doi" else 3.0)  # arXiv asks for 3 s between calls
    print(f"\n{checked} references checked, {len(failures)} failed")
    for f, key, ident, why, title in failures:
        print(f"- {f}:{key}  {ident}: {why}" + (f"\n    registered title: {title}" if title else ""))
    if special:
        print("\nReferences checked in particular:")
        for key in SPECIAL:
            if key in special:
                line, title = special[key]
                print(f"  {line}\n      registered title: {title}")
            else:
                print(f"  {key}: not found in the bibliographies")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
