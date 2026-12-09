#!/usr/bin/env python
"""
Data pipeline for the Baltics Monitor: load -> filter -> fetch -> analyse.

This is the number-crunching half (no HTML here — that's render.py):

  load_data()      read + dedupe the three source CSVs (repairs lrt_lt mojibake)
  filter_themes()  keep only headlines that hit the defence KEYWORDS
  compute_shares() per-country "how much of the news is defence?" for act 1
  fetch_all()      download each matched article's body (8 in parallel)
  analyse()        act-3 headline word-frequency tally (for the lollipop chart)
  build_payload()  pack everything the front-end needs into one JSON-able dict

No theme tagging here any more: semantic topic DISCOVERY (embeddings -> UMAP ->
HDBSCAN) lives in embeddings_analysis.py. This half only filters to the defence
KEYWORDS, fetches bodies, computes per-country shares and the headline word counts.
"""
import re
import os
import json
import datetime
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
from bs4 import BeautifulSoup
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from config import (
    FILES, SRC_CODE, SRC_LABEL, SRC_HOME, KEYWORDS, HEADERS, BOILERPLATE,
    EXTRA_STOP, FREQ_STOP, canon, BALTIC_MAP, OUT_DIR,
)

# Persisted article-body cache, keyed by URL (committed, like emb_cache). Bodies are
# downloaded ONCE; later runs only fetch URLs not already cached. Failed fetches are
# NOT stored, so they retry next run; the cache is pruned to the current matched set
# each run so the file stays bounded.
BODY_CACHE = f"{OUT_DIR}/body_cache.json"


try:
    import ftfy as _ftfy
except Exception:                                     # optional; falls back to the heuristic below
    _ftfy = None


def fix_mojibake(s):
    """Repair mis-decoded / double-encoded text in scraped headlines.

    Prefers ftfy (fixes the full range — 'NausÄda' -> 'Nausėda', 'chiefâ€™s' -> 'chief's');
    falls back to a cp1252->utf-8 heuristic when ftfy isn't installed."""
    if not isinstance(s, str):
        return ""
    if _ftfy is not None:
        try:
            return _ftfy.fix_text(s)
        except Exception:
            pass
    if any(m in s for m in ["Ã", "â€", "Å", "Â", " Â"]):
        try:
            return s.encode("cp1252", "ignore").decode("utf-8", "ignore")
        except Exception:
            return s
    return s


def _canon_url(u):
    """Canonical article key for dedup. Each source carries a stable numeric id that
    survives slug/date edits (ERR news.err.ee/<id>/…, LRT lrt.lt/…/19/<id>/…,
    LSM eng.lsm.lv/…/<date>-slug.a<id>/); a story re-slugged in place keeps that id but
    gets a new URL string. Key on host + id so those collapse to one row. Falls back to
    the path-normalised URL when no id is found, so nothing merges by accident."""
    if not isinstance(u, str):
        return u
    u = u.split("?")[0].split("#")[0].strip().rstrip("/")
    m = re.match(r"https?://([^/]+)(/.*)?$", u)
    host = (m.group(1).lower().replace("www.", "") if m else u)
    path = (m.group(2) or "") if m else ""
    lsm = re.search(r"\.a(\d+)", path)              # LSM: trailing .a<id>
    if lsm:
        idv = "a" + lsm.group(1)
    else:
        nums = re.findall(r"\d{6,}", path)          # ERR/LRT: the long numeric id
        idv = max(nums, key=len) if nums else None
    return host + "/" + idv if idv else (host + path)


def load_data():
    frames = []
    for src, path in FILES.items():
        d = pd.read_csv(path, encoding="utf-8")
        d["source"] = src
        d["headline"] = d["headline"].map(fix_mojibake).str.replace("�", " ", regex=False).str.strip()
        frames.append(d[["url", "headline", "scrape_date", "source"]])
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["url", "headline"])
    # Dedupe on a canonical article id, not the raw URL: ERR (and the others) sometimes
    # re-slug a story in place (e.g. "2-years" → "two-years"), giving the same article two
    # URL strings. Keying on the stable numeric id collapses those to one row, keeping the
    # first-seen copy. (We used to keep them apart for the revised-headlines view, since
    # removed.)
    df = df.loc[~df["url"].map(_canon_url).duplicated()].reset_index(drop=True)
    return df


def _now_ams():
    """(short, full) Amsterdam-time stamps for the SAME instant (DST-aware).
      short: 'YYYY-MM-DD HH:MM Amsterdam'  (for the header tile)
      full : 'YYYY-MM-DD HH:MM:SS CEST (UTC+02:00) · Europe/Amsterdam'  (for the tooltip)
    Falls back to UTC if zoneinfo is unavailable."""
    now = datetime.datetime.now(datetime.timezone.utc)
    try:
        from zoneinfo import ZoneInfo
        a = now.astimezone(ZoneInfo("Europe/Amsterdam"))
        off = a.strftime("%z")                                # +0200
        off = off[:3] + ":" + off[3:] if len(off) == 5 else off
        short = a.strftime("%Y-%m-%d %H:%M Amsterdam")
        full = f"{a.strftime('%Y-%m-%d %H:%M:%S')} {a.strftime('%Z')} (UTC{off}) · Europe/Amsterdam"
        return short, full
    except Exception:
        s = now.strftime("%Y-%m-%d %H:%M UTC")
        return s, now.strftime("%Y-%m-%d %H:%M:%S UTC")


def filter_themes(df):
    mask = df["headline"].str.contains(KEYWORDS, case=False, na=False, regex=True)
    out = df[mask].reset_index(drop=True)
    print(f"[filter] {mask.sum()} / {len(df)} articles match the defence/geopolitics themes")
    return out


def compute_shares(df_all, df_matched):
    """Per-country share of headlines that touch defence/geopolitics."""
    tot = df_all.groupby("source").size()
    mat = df_matched.groupby("source").size()
    rows = []
    for src in FILES:
        t = int(tot.get(src, 0))
        m = int(mat.get(src, 0))
        dates = df_all.loc[df_all["source"] == src, "scrape_date"].dropna().astype(str)
        rows.append({
            "code": SRC_CODE[src], "country": SRC_LABEL[src], "matched": m, "total": t,
            "pct": round(m / t * 100, 1) if t else 0.0,
            "d0": dates.min() if len(dates) else "",   # earliest scrape date seen
            "d1": dates.max() if len(dates) else "",   # latest scrape date seen
        })
    rows.sort(key=lambda r: r["pct"], reverse=True)
    for r in rows:
        print(f"[share] {r['country']}: {r['matched']}/{r['total']} = {r['pct']}% "
              f"defence  ({r['d0']} → {r['d1']})")
    return rows


def fetch_body(url):
    """Best-effort article-body extraction: join the meaningful <p> tags."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=12)
        if r.status_code != 200:
            return ""
        soup = BeautifulSoup(r.content, "html.parser")   # bytes -> BS detects charset (avoids mojibake)
        for tag in soup(["script", "style", "nav", "footer", "aside", "form"]):
            tag.decompose()
        root = soup.find("article") or soup.find("main") or soup
        ps = [p.get_text(" ", strip=True) for p in root.find_all("p")]
        ps = [p for p in ps if len(p) > 40 and not BOILERPLATE.search(p)]
        return " ".join(ps)[:6000]
    except Exception:
        return ""


def _load_body_cache():
    try:
        with open(BODY_CACHE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_body_cache(cache):
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        with open(BODY_CACHE, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False)
    except Exception as e:
        print(f"[fetch] could not write body cache ({type(e).__name__})")


def fetch_all(urls):
    """Return each URL's article body, downloading ONLY the ones not already cached.

    Bodies are persisted by URL in BODY_CACHE, so the first run downloads everything and
    later runs fetch just the new articles ('download once, then update'). Empty results
    (fetch failures) are not cached, so they retry next time; the saved cache is pruned to
    the current URL set so it never grows without bound."""
    cache = _load_body_cache()
    missing = [u for u in urls if not cache.get(u)]        # empty/absent -> (re)fetch
    have = len(urls) - len(missing)
    print(f"[fetch] {have}/{len(urls)} bodies from cache; downloading {len(missing)} new ...")
    if missing:
        with ThreadPoolExecutor(max_workers=8) as ex:
            fetched = list(ex.map(fetch_body, missing))
        got = 0
        for u, b in zip(missing, fetched):
            if b:                                          # don't cache failures -> they retry
                cache[u] = b
                got += 1
        print(f"[fetch] got body text for {got}/{len(missing)} new articles")
    bodies = [cache.get(u, "") for u in urls]
    pruned = {u: cache[u] for u in urls if u in cache}     # keep only the current matched set
    _save_body_cache(pruned)
    ok = sum(1 for b in bodies if b)
    print(f"[fetch] body text available for {ok}/{len(urls)} articles ({len(pruned)} cached)")
    return bodies


def analyse(df):
    # Keyword DOCUMENT-FREQUENCY tally for act 3 (the lollipop chart). There is no
    # theme tagging here any more — semantic topic DISCOVERY lives in
    # embeddings_analysis.py. We keep sklearn's English stopword set only for the tally.
    stop = list(ENGLISH_STOP_WORDS | EXTRA_STOP)

    # Global keyword frequency (act 3): in how many article HEADLINES each merged term
    # appears (titles only, not body), and which articles — so each term lists its stories.
    tok = re.compile(r"[a-zA-Z][a-zA-Z]+")
    stopset = set(stop) | FREQ_STOP
    docs_by_term = {}
    for i, text in enumerate(df["headline"].fillna("").astype(str).tolist()):
        seen = set()
        for w in tok.findall(text.lower()):
            if w in stopset or len(w) < 3:
                continue
            c = canon(w)
            if c in stopset or len(c) < 3:
                continue
            seen.add(c)
        for c in seen:
            docs_by_term.setdefault(c, []).append(i)
    ranked = sorted(docs_by_term.items(), key=lambda kv: len(kv[1]), reverse=True)[:16]
    keywords = [{"term": term, "n": len(idxs), "arts": idxs} for term, idxs in ranked]
    print("[keywords] " + ", ".join(f"{k['term']}({k['n']})" for k in keywords[:10]))
    return df, keywords


def build_payload(df, keywords, shares):
    points = [{
        "h": r.headline, "s": SRC_LABEL[r.source], "d": str(r.scrape_date), "u": r.url,
    } for r in df.itertuples()]
    d0 = [s["d0"] for s in shares if s["d0"]]
    d1 = [s["d1"] for s in shares if s["d1"]]
    coverage = {"from": min(d0) if d0 else "", "to": max(d1) if d1 else ""}
    gen_short, gen_full = _now_ams()
    # named entities (people/orgs/places) via spaCy — degrades to {} if spaCy is absent.
    # Enriched with per-entity weekly trend, coverage tone, country split + co-occurrence.
    import ner
    body = df["body"].fillna("") if "body" in df.columns else ""
    ent_texts = (df["headline"].fillna("") + ". " + body).tolist()
    ent_dates = [str(x)[:10] for x in df["scrape_date"]]
    ent_countries = [SRC_CODE.get(s, "") for s in df["source"]]
    ent_tones = df["tone"].tolist() if "tone" in df.columns else None
    entities = ner.extract_entities(ent_texts, dates=ent_dates, sources=ent_countries,
                                    tones=ent_tones)
    return {
        "generated": gen_short,
        "generatedFull": gen_full,
        "sources": len(df["source"].unique()),
        "points": points, "keywords": keywords,
        "shares": shares, "map": BALTIC_MAP, "coverage": coverage,
        "homes": {SRC_CODE[s]: SRC_HOME[s] for s in SRC_HOME},
        "entities": entities,
    }
