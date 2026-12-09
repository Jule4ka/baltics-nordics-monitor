#!/usr/bin/env python
"""
Baltics Monitor — command-line entrypoint.

This file is deliberately thin: it just wires the pieces together. The actual
work lives in focused modules so each part is easy to find and edit:

  config.py      sources, the defence KEYWORDS filter
  pipeline.py    load -> filter -> fetch -> analyse (headline word frequency)
  assets/        report.css / report.html / report.js  (the whole front-end)
  assets.py      loads those three files
  render.py      assembles the self-contained page (embeddings folded into it)
  embeddings_analysis.py   the semantic-embeddings sections (fastembed -> UMAP -> HDBSCAN)

Run:
  venv/Scripts/python.exe topic_analysis.py                 # full page (with embeddings)
  venv/Scripts/python.exe topic_analysis.py --no-embed      # fast: TF-IDF sections only
  venv/Scripts/python.exe topic_analysis.py --embed-model BAAI/bge-large-en-v1.5

Output (analysis/): baltics-monitor.html  (published to
jule4ka.github.io/content/baltics_monitor/) + -artifact.html + -data.json + -articles.csv
"""
import sys
import warnings
import argparse

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from config import OUT_DIR
from pipeline import load_data, filter_themes, compute_shares, fetch_all, analyse
from render import render


def main():
    ap = argparse.ArgumentParser(description="Baltics Monitor report generator")
    ap.add_argument("--no-embed", dest="embed", action="store_false",
                    help="skip the semantic-embeddings sections (faster; needs no "
                         "fastembed/umap). Default: embeddings ARE built into the page.")
    ap.add_argument("--embed-model", default=None,
                    help="embedding model id (default: bge-large via fastembed; "
                         "pass e.g. BAAI/bge-base-en-v1.5 for a lighter run)")
    ap.add_argument("--filter", choices=["regex", "hybrid"], default="hybrid",
                    help="matched-set filter. 'regex': headline KEYWORDS only (the original). "
                         "'hybrid' (default): KEYWORDS regex UNION embedding similarity to the "
                         "defence anchors in config.DEFENCE_ANCHORS — catches defence stories "
                         "the regex misses. Falls back to regex if the embed stack is absent or "
                         "--no-embed is set.")
    args = ap.parse_args()

    df_all = load_data()
    # Hybrid filter needs the embedding stack; with --no-embed (fast build) stay on regex.
    if args.filter == "hybrid" and args.embed:
        try:
            import embeddings_analysis as emb
            df = emb.hybrid_filter(df_all, args.embed_model or emb.DEFAULT_MODEL)
        except Exception as e:
            print(f"[filter] hybrid unavailable ({type(e).__name__}: {e}); regex only")
            df = filter_themes(df_all)
    else:
        df = filter_themes(df_all)
    shares = compute_shares(df_all, df)
    df["body"] = fetch_all(df["url"].tolist())
    df, keywords = analyse(df)
    # per-article escalation tone (for entity coverage-tone); reuses cached embeddings
    if args.embed:
        try:
            import embeddings_analysis as emb
            df["tone"] = emb.article_tone(df, args.embed_model or emb.DEFAULT_MODEL)
        except Exception as e:
            print(f"[tone] skipped ({type(e).__name__})")
    render(df, keywords, shares, embed=args.embed, embed_model=args.embed_model)

    out = df[["url", "headline", "source", "scrape_date"]].copy()
    out.to_csv(f"{OUT_DIR}/baltics-monitor-articles.csv", index=False, encoding="utf-8")
    print(f"[done] {OUT_DIR}/ baltics-monitor.html + artifact + data json + articles csv")


if __name__ == "__main__":
    main()
