"""Streamlit sandbox for the Redrob candidate ranker.

Deployable on Streamlit Cloud / HuggingFace Spaces (free tier). Accepts a small
candidate sample (JSONL or JSON array, <=100 candidates) via upload or uses the
bundled demo sample, runs the exact same ranking pipeline as rank.py, and
offers the ranked CSV for download. CPU-only, no network calls.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import io
import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from rank import rank_candidates
from reasoning import build_reasoning

st.set_page_config(page_title="Redrob Candidate Ranker", page_icon=None, layout="wide")

st.title("Redrob Candidate Ranker — Sandbox")
st.markdown(
    "Rule-based multi-factor ranker for the **Senior AI Engineer** JD. "
    "Upload a candidate sample (JSONL or JSON array, up to a few hundred rows) "
    "or use the bundled demo sample. The same pipeline as `rank.py` runs here: "
    "skills / title-career / experience / location / education scoring, TF-IDF "
    "JD similarity, behavioral-signal multiplier, and honeypot filtering."
)

uploaded = st.file_uploader("Candidate sample (.jsonl or .json)", type=["jsonl", "json"])

def parse_candidates(raw: bytes) -> list[dict]:
    text = raw.decode("utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        return json.loads(stripped)
    return [json.loads(line) for line in text.splitlines() if line.strip()]

candidates: list[dict] | None = None
if uploaded is not None:
    try:
        candidates = parse_candidates(uploaded.read())
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        st.error(f"Could not parse the file: {e}")
elif Path("sample_candidates.jsonl").exists():
    if st.button("Use bundled demo sample"):
        with open("sample_candidates.jsonl", encoding="utf-8") as f:
            candidates = [json.loads(line) for line in f if line.strip()]

if candidates:
    st.success(f"Loaded {len(candidates)} candidates.")
    top_k = st.slider("How many to rank", min_value=1, max_value=min(100, len(candidates)), value=min(10, len(candidates)))

    if st.button("Rank candidates", type="primary"):
        # rank_candidates streams from a file path, so round-trip via tempfile.
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tmp:
            for c in candidates:
                tmp.write(json.dumps(c) + "\n")
            tmp_path = Path(tmp.name)

        with st.spinner("Scoring..."):
            top, stats = rank_candidates(tmp_path, top_k=top_k, keep_pool=max(200, len(candidates)))
        tmp_path.unlink(missing_ok=True)

        st.caption(
            f"Scored {stats['total']} candidates "
            f"(reference date {stats['reference_date']}, "
            f"{stats['honeypots_filtered']} honeypots filtered)."
        )

        rows = [
            {"rank": i, "candidate_id": cid, "score": f"{score:.4f}",
             "reasoning": build_reasoning(i, facts)}
            for i, (score, cid, facts) in enumerate(top, start=1)
        ]
        df = pd.DataFrame(rows)
        st.dataframe(df, width="stretch", hide_index=True)

        buf = io.StringIO()
        df.to_csv(buf, index=False)
        st.download_button("Download ranked CSV", buf.getvalue(), file_name="ranked_sample.csv", mime="text/csv")
else:
    st.info("Upload a candidate file to begin.")
