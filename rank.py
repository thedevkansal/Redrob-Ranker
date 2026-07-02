#!/usr/bin/env python3
"""Redrob Hackathon ranker — produces the top-100 submission CSV.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv

Runs single-pass over the JSONL (gzip-aware), scores every candidate with the
rule-based multi-factor scorer plus a TF-IDF text-similarity component against
the JD, applies the behavioral-signal multiplier, filters honeypots, and
writes exactly 100 rows with deterministic tie-breaking.

CPU-only, no network, well under the 5-minute / 16 GB budget: candidates are
scored in a streaming loop; only lightweight facts for the shortlist survive
in memory.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import heapq
import json
import sys
import time
from datetime import date, datetime
from pathlib import Path

from honeypot import honeypot_flags
from reasoning import build_reasoning
from scorer import base_score
from signals import signal_multiplier

# Condensed JD text used for the TF-IDF similarity component. Taken verbatim
# from job_description themes so vocabulary overlap is meaningful.
JD_TEXT = """
Senior AI Engineer founding team. Own the intelligence layer: ranking,
retrieval, and matching systems. Production experience with embeddings-based
retrieval systems sentence-transformers BGE E5 deployed to real users,
embedding drift, index refresh, retrieval quality regression. Vector databases
hybrid search Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch FAISS.
Strong Python code quality. Evaluation frameworks for ranking systems NDCG MRR
MAP offline online correlation A/B test interpretation. LLM fine-tuning LoRA
QLoRA PEFT. Learning to rank XGBoost neural. Recommendation systems search
semantic hybrid dense retrieval BM25 re-ranking. Shipped end-to-end ranking
search recommendation system to real users at scale product company. NLP
information retrieval transformers.
"""


def open_maybe_gzip(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def candidate_text(c: dict) -> str:
    """Text used for TF-IDF similarity: headline, summary, skills, job blurbs."""
    p = c.get("profile", {})
    parts = [
        p.get("headline", ""),
        p.get("summary", ""),
        p.get("current_title", ""),
        " ".join(s.get("name", "") for s in c.get("skills", [])),
        " ".join(j.get("title", "") + " " + j.get("description", "") for j in c.get("career_history", [])),
    ]
    return " ".join(parts)


def dataset_reference_date(candidates_path: Path, sample_lines: int = 2000) -> date:
    """Infer 'today' from the dataset itself (max last_active_date in a sample)
    so recency scoring is stable no matter when the ranker is executed."""
    best = date(2000, 1, 1)
    with open_maybe_gzip(candidates_path) as f:
        for i, line in enumerate(f):
            if i >= sample_lines:
                break
            try:
                d = json.loads(line)["redrob_signals"]["last_active_date"]
                parsed = datetime.strptime(d, "%Y-%m-%d").date()
                best = max(best, parsed)
            except (KeyError, ValueError, json.JSONDecodeError):
                continue
    return best


def rank_candidates(candidates_path: Path, top_k: int = 100, keep_pool: int = 400):
    """Two-pass ranking.

    Pass 1: stream + score with the rule-based scorer, keep the best
    `keep_pool` candidates (full profiles) in a bounded heap.
    Pass 2: refine the shortlist with a TF-IDF similarity component fitted on
    the shortlist texts + JD, then re-score, filter honeypots, sort, cut to
    `top_k`.
    """
    ref_date = dataset_reference_date(candidates_path)

    # ---- Pass 1: streaming rule-based scoring -----------------------------
    heap: list[tuple[float, str, dict]] = []  # (score, candidate_id, candidate)
    n = 0
    with open_maybe_gzip(candidates_path) as f:
        for line in f:
            if not line.strip():
                continue
            n += 1
            c = json.loads(line)
            score, _ = base_score(c)
            mult, _ = signal_multiplier(c, ref_date)
            final = score * mult
            cid = c["candidate_id"]
            if len(heap) < keep_pool:
                heapq.heappush(heap, (final, cid, c))
            elif final > heap[0][0]:
                heapq.heapreplace(heap, (final, cid, c))

    shortlist = [c for _, _, c in heap]

    # ---- Pass 2: TF-IDF text similarity on the shortlist -------------------
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    texts = [candidate_text(c) for c in shortlist]
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_features=50000)
        matrix = vec.fit_transform(texts + [JD_TEXT])
        sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
        if sims.max() > 0:
            sims = sims / sims.max()  # normalize to [0, 1] within the shortlist
    except ValueError:  # tiny samples can prune the whole vocabulary
        sims = [0.0] * len(shortlist)

    scored = []
    honeypots_seen = 0
    for c, sim in zip(shortlist, sims):
        flags = honeypot_flags(c, ref_date)
        if flags:
            honeypots_seen += 1
            continue
        score, facts = base_score(c, text_sim=float(sim))
        mult, sig_facts = signal_multiplier(c, ref_date)
        facts["signal_facts"] = sig_facts
        scored.append((score * mult, c["candidate_id"], facts))

    # Normalize scores into (0, 1] — the signal multiplier can push raw scores
    # above 1.0; a constant divisor preserves ordering and ties.
    max_score = max(s for s, _, _ in scored) if scored else 1.0
    if max_score > 0:
        scored = [(s / max_score, cid, facts) for s, cid, facts in scored]

    # Deterministic ordering on the score as it will appear in the CSV
    # (4 decimals): score desc, then candidate_id asc — the spec's tie-break
    # must hold for the *written* values, so we sort on the rounded score.
    scored = [(round(s, 4), cid, facts) for s, cid, facts in scored]
    scored.sort(key=lambda x: (-x[0], x[1]))
    top = scored[:top_k]
    return top, {"total": n, "honeypots_filtered": honeypots_seen, "reference_date": ref_date}


def write_submission(top: list, out_path: Path) -> None:
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        for i, (score, cid, facts) in enumerate(top, start=1):
            writer.writerow([cid, i, f"{score:.4f}", build_reasoning(i, facts)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Redrob candidate ranker")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl(.gz)")
    parser.add_argument("--out", required=True, help="Path to output submission CSV")
    parser.add_argument("--top-k", type=int, default=100)
    args = parser.parse_args()

    t0 = time.time()
    top, stats = rank_candidates(Path(args.candidates), top_k=args.top_k)

    if len(top) < args.top_k:
        print(f"ERROR: only {len(top)} candidates survived scoring; need {args.top_k}.", file=sys.stderr)
        sys.exit(1)

    write_submission(top, Path(args.out))
    elapsed = time.time() - t0
    print(
        f"Ranked {stats['total']} candidates in {elapsed:.1f}s "
        f"(reference date {stats['reference_date']}, "
        f"{stats['honeypots_filtered']} honeypots filtered from shortlist).\n"
        f"Top {args.top_k} written to {args.out}"
    )


if __name__ == "__main__":
    main()
