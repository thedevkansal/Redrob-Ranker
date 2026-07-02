---
title: Redrob Ranker
emoji: 🎯
colorFrom: blue
colorTo: indigo
sdk: streamlit
sdk_version: "1.35.0"
app_file: app.py
pinned: false
---

# Redrob Candidate Ranker

**Team:** Rookies &nbsp;|&nbsp; **GitHub:** [thedevkansal/Redrob-Ranker](https://github.com/thedevkansal/Redrob-Ranker) &nbsp;|&nbsp; **Sandbox:** [HuggingFace Space](https://huggingface.co/spaces/thedevkansal/redrob-ranker)

Rule-based, CPU-only ranking pipeline for the Redrob Hackathon (Intelligent
Candidate Discovery & Ranking Challenge). Ranks 100K candidate profiles against
the Senior AI Engineer JD and produces the top-100 submission CSV.

## Reproduce the submission

```bash
pip install -r requirements.txt
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

- Accepts both `candidates.jsonl` and `candidates.jsonl.gz`.
- Runs in ~70 seconds on a laptop CPU with well under 16 GB RAM.
- No network access, no GPU, no pre-computation step required.

Validate the output with the official validator:

```bash
python validate_submission.py submission.csv
```

## How it works

Two-pass pipeline (see `rank.py`):

1. **Streaming pass** over all 100K candidates with a rule-based multi-factor
   scorer (`scorer.py`) times a behavioral-signal multiplier (`signals.py`).
   Only the best 400 candidates (a bounded heap) are kept in memory.
2. **Refinement pass** on the shortlist: TF-IDF cosine similarity between each
   candidate's full profile text and the JD text is added as a component,
   honeypots are filtered (`honeypot.py`), and the final top 100 is written
   with per-candidate reasoning (`reasoning.py`).

### Scoring components

| Component | Weight | Summary |
|---|---|---|
| Skills | 0.35 | Coverage of 4 must-have JD skill groups (embeddings/retrieval, vector infra, Python ML, ranking eval), each gated by a trust factor from endorsements + actual usage duration |
| Title & career | 0.25 | Title relevance rules + plain-language production-evidence scan of career descriptions (rescues candidates who built real retrieval systems without buzzword skills) |
| Experience | 0.15 | Peak at the JD's 5–9 year band |
| Location | 0.13 | Pune/Noida > Tier-1 India > India > abroad, adjusted by willingness to relocate |
| Education | 0.05 | Institution tier + field relevance |
| JD text similarity | 0.07 | TF-IDF cosine similarity on the shortlist |

The weighted sum is then multiplied by:

- a **behavioral-signal multiplier** (~0.55–1.30) from activity recency,
  recruiter response rate, open-to-work, notice period, GitHub activity,
  interview completion, and verification signals;
- **red-flag multipliers** from the JD's explicit "do not want" list
  (consulting-only careers, title-chasers, CV/speech-only expertise, research
  without production evidence);
- a **keyword-stuffing penalty** for profiles whose claimed per-skill usage
  durations exceed what their entire career could hold.

### Trap handling

- **Keyword stuffers:** skills are discounted up to 65% when the career shows
  no corroborating title or production evidence; inflated skill durations are
  capped in trust computation and penalized.
- **Plain-language Tier 5s:** career descriptions are scanned for production
  retrieval/ranking evidence ("built a recommendation system", "search
  relevance", NDCG/MRR, A/B tests), which can substitute for a weak title.
- **Behavioral twins:** the signal multiplier separates on-paper equals by
  reachability (activity, response rate, notice period).
- **Honeypots:** profiles with hard internal contradictions (expert skills
  with 0 months of use, claimed experience impossible given career dates,
  jobs ending before they start, stated durations contradicting dates) are
  excluded entirely.

## Sandbox

Live demo: [huggingface.co/spaces/thedevkansal/redrob-ranker](https://huggingface.co/spaces/thedevkansal/redrob-ranker)

`app.py` is a Streamlit app that runs the same pipeline on a small candidate
sample (upload or bundled demo) and offers the ranked CSV for download:

```bash
streamlit run app.py
```

## Repo layout

| File | Purpose |
|---|---|
| `rank.py` | Entry point: streaming two-pass ranking, CSV writer |
| `scorer.py` | Multi-factor static-profile scoring + red flags |
| `signals.py` | Behavioral-signal multiplier (23 redrob_signals) |
| `honeypot.py` | Impossible-profile detection + stuffing penalty |
| `reasoning.py` | Fact-grounded per-candidate reasoning strings |
| `app.py` | Streamlit sandbox |
| `sample_candidates.jsonl` | Small demo sample for the sandbox |
| `submission_metadata.yaml` | Portal metadata (mirrors upload form) |
