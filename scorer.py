"""Multi-factor candidate scoring against the Senior AI Engineer JD.

Every component returns (score in [0, 1], facts dict). The facts are consumed
by reasoning.py so that generated reasoning only ever references things that
are actually present in the profile (no hallucination).

Design notes (mirrors the JD, not generic keyword match):
- The title/career component is the decisive gate against keyword stuffers: a
  "Marketing Manager" with a perfect AI skill list must not outrank a real ML
  engineer, so skills are dampened when there is no career evidence at all.
- Skills carry a trust multiplier from endorsements + duration_months, which
  catches lazy stuffing (skills listed but never used or endorsed).
- Career descriptions are scanned for production retrieval/ranking evidence so
  plain-language "Tier 5" candidates (no buzzwords, real systems) still rank.
"""

from __future__ import annotations

import re

from honeypot import stuffing_penalty

# --------------------------------------------------------------------------
# JD-derived vocabulary
# --------------------------------------------------------------------------

# Must-have skill groups. Coverage across groups matters more than raw counts.
CORE_SKILL_GROUPS: dict[str, set[str]] = {
    "embeddings_retrieval": {
        "embeddings", "sentence transformers", "semantic search", "vector search",
        "information retrieval", "bm25", "rag", "recommendation systems",
        "search", "haystack",
    },
    "vector_infra": {
        "faiss", "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
        "elasticsearch", "pgvector",
    },
    "python_ml": {
        "python", "pytorch", "tensorflow", "scikit-learn", "machine learning",
        "deep learning", "hugging face transformers", "nlp",
    },
    "ranking_eval": {
        "learning to rank", "ndcg", "ltr", "ranking", "information retrieval",
    },
}

NICE_TO_HAVE_SKILLS: set[str] = {
    "lora", "qlora", "peft", "fine-tuning llms", "llms", "mlops", "mlflow",
    "distributed systems", "spark", "kubernetes", "docker",
}

# CV/speech/robotics-only expertise is an explicit JD negative when NLP/IR is absent.
OFF_FOCUS_SKILLS: set[str] = {
    "computer vision", "opencv", "yolo", "object detection", "image classification",
    "speech recognition", "asr", "tts", "gans", "diffusion models", "cnn",
}

# "Framework enthusiast" markers; only count against when core groups are absent.
FRAMEWORK_ONLY_SKILLS: set[str] = {"langchain", "llamaindex", "prompt engineering"}

# Production retrieval/ranking evidence in career descriptions (plain language,
# catches Tier-5 candidates who never list buzzword skills).
PRODUCTION_EVIDENCE_PATTERNS = [
    (re.compile(r"recommendation (system|engine|pipeline)", re.I), "built a recommendation system"),
    (re.compile(r"(search|retrieval) (system|infra|pipeline|platform|quality|relevance)", re.I), "worked on search/retrieval systems"),
    (re.compile(r"\brank(ing|er)\b", re.I), "hands-on ranking work"),
    (re.compile(r"\bembeddings?\b", re.I), "production embedding work"),
    (re.compile(r"vector (database|db|index|search|store)", re.I), "vector search infrastructure"),
    (re.compile(r"\b(bm25|faiss|elasticsearch|opensearch|pinecone|weaviate|qdrant|milvus|pgvector)\b", re.I), "hands-on vector/hybrid search infra"),
    (re.compile(r"\b(ndcg|mrr|mean average precision|map@|recall@|precision@)\b", re.I), "rigorous ranking evaluation (NDCG/MRR)"),
    (re.compile(r"a/b test", re.I), "online A/B testing experience"),
    (re.compile(r"(fine-?tun|lora|peft)", re.I), "LLM fine-tuning exposure"),
    (re.compile(r"(deployed|shipped|in production|to production|serving|real users)", re.I), "shipped to production"),
]

RESEARCH_ONLY_PATTERN = re.compile(r"(research (scientist|intern|fellow)|academic|ph\.?d|publication)", re.I)

# Title relevance for the target role: first matching rule wins.
TITLE_RULES: list[tuple[re.Pattern, float, str]] = [
    (re.compile(r"\bjunior\b.*\b(ml|ai|machine learning|nlp)\b", re.I), 0.60, "junior ML title"),
    (re.compile(r"\b(senior|staff|lead)\b.*\b(ai|ml|machine learning|nlp)\b|\b(ai|ml|machine learning|nlp)\b.*\b(senior|staff|lead)\b", re.I), 1.00, "senior AI/ML title"),
    (re.compile(r"\b(machine learning|ml|ai|nlp) (engineer|specialist)\b", re.I), 0.95, "AI/ML engineering title"),
    (re.compile(r"\b(search|recommendation systems?) engineer\b", re.I), 0.95, "search/recsys engineering title"),
    (re.compile(r"\bapplied (ml engineer|scientist)\b", re.I), 0.95, "applied ML title"),
    (re.compile(r"\bcomputer vision engineer\b", re.I), 0.55, "computer vision title (off-focus per JD)"),
    (re.compile(r"\bai research engineer\b", re.I), 0.70, "AI research title"),
    (re.compile(r"\bdata scientist\b", re.I), 0.80, "data science title"),
    (re.compile(r"\bsoftware engineer \(ml\)", re.I), 0.90, "software engineering (ML) title"),
    (re.compile(r"\b(backend|software|full stack|data|analytics) engineer\b|\bdeveloper\b", re.I), 0.35, "adjacent software/data engineering title"),
    (re.compile(r"\b(data analyst|cloud engineer|devops|qa engineer|frontend)\b", re.I), 0.25, "adjacent technical title"),
]

CONSULTING_FIRMS = {
    "tcs", "tata consultancy", "infosys", "wipro", "accenture", "cognizant",
    "capgemini", "hcl", "tech mahindra", "mindtree", "ltimindtree", "mphasis",
}

TIER1_PREFERRED = {"pune", "noida"}
TIER1_CITIES = {
    "mumbai", "delhi", "new delhi", "gurgaon", "gurugram", "ghaziabad",
    "hyderabad", "bangalore", "bengaluru", "chennai", "kolkata",
}


def _norm(s: str) -> str:
    return s.strip().lower()


# --------------------------------------------------------------------------
# Component 1: Skill match (weight ~0.35)
# --------------------------------------------------------------------------

def skill_score(candidate: dict) -> tuple[float, dict]:
    skills = candidate.get("skills", [])
    assessments = {
        _norm(k): v
        for k, v in candidate.get("redrob_signals", {}).get("skill_assessment_scores", {}).items()
    }

    # Claimed skill durations can't exceed what the career actually spans;
    # inflated claims are capped so stuffers gain no trust from them.
    career_months = sum(j.get("duration_months", 0) for j in candidate.get("career_history", []))
    yoe = candidate.get("profile", {}).get("years_of_experience")
    if yoe is not None:
        career_months = max(career_months, int(yoe * 12))

    def trust(s: dict) -> float:
        """0.2..1.0 — endorsements and actual usage duration make a skill credible."""
        claimed = s.get("duration_months", 0)
        if career_months > 0:
            claimed = min(claimed, career_months)
        dur = min(claimed / 24.0, 1.0)
        end = min(s.get("endorsements", 0) / 10.0, 1.0)
        return 0.2 + 0.4 * dur + 0.4 * end

    group_hits: dict[str, float] = {g: 0.0 for g in CORE_SKILL_GROUPS}
    matched_names: list[str] = []
    nice_hits: list[str] = []
    off_focus_count = 0
    core_count = 0

    for s in skills:
        name = _norm(s.get("name", ""))
        t = trust(s)
        # Verified assessment on the platform boosts trust in that skill.
        if assessments.get(name, 0) >= 70:
            t = min(1.0, t + 0.2)
        for group, vocab in CORE_SKILL_GROUPS.items():
            if name in vocab:
                group_hits[group] = max(group_hits[group], t)
                if s.get("name") not in matched_names:
                    matched_names.append(s.get("name"))
                core_count += 1
        if name in NICE_TO_HAVE_SKILLS:
            nice_hits.append(s.get("name"))
        if name in OFF_FOCUS_SKILLS:
            off_focus_count += 1

    # Coverage across the four must-have groups is the backbone of the score.
    coverage = sum(group_hits.values()) / len(CORE_SKILL_GROUPS)
    nice_bonus = min(len(nice_hits) * 0.03, 0.12)
    score = min(1.0, coverage + nice_bonus)

    facts = {
        "matched_core_skills": matched_names[:6],
        "nice_to_have": nice_hits[:3],
        "core_group_coverage": {g: round(v, 2) for g, v in group_hits.items()},
        "off_focus_count": off_focus_count,
        "core_skill_count": core_count,
    }
    return score, facts


# --------------------------------------------------------------------------
# Component 2: Career & title (weight ~0.25)
# --------------------------------------------------------------------------

def title_career_score(candidate: dict) -> tuple[float, dict]:
    profile = candidate.get("profile", {})
    history = candidate.get("career_history", [])

    def title_relevance(title: str) -> tuple[float, str]:
        for pattern, val, label in TITLE_RULES:
            if pattern.search(title):
                return val, label
        return 0.0, "non-technical title"

    current_rel, current_label = title_relevance(profile.get("current_title", ""))

    # Recency-weighted relevance across career history.
    hist_rel = 0.0
    for i, job in enumerate(history):
        rel, _ = title_relevance(job.get("title", ""))
        weight = 1.0 if job.get("is_current") else max(0.4, 1.0 - 0.15 * i)
        hist_rel = max(hist_rel, rel * weight)

    # Plain-language production evidence in descriptions (Tier-5 rescue).
    evidence: list[str] = []
    all_desc = " ".join(j.get("description", "") for j in history)
    for pattern, label in PRODUCTION_EVIDENCE_PATTERNS:
        if pattern.search(all_desc) and label not in evidence:
            evidence.append(label)
    evidence_score = min(len(evidence) / 5.0, 1.0)

    # Strong description evidence can substitute for a weak title, capped so a
    # keyword-stuffed description alone cannot reach AI-engineer-title levels.
    score = max(current_rel, hist_rel, min(evidence_score, 0.75))
    if current_rel >= 0.8 and evidence_score >= 0.4:
        score = min(1.0, score + 0.1)  # title AND proof beats title alone

    facts = {
        "current_title": profile.get("current_title", ""),
        "title_label": current_label,
        "title_relevance": round(current_rel, 2),
        "production_evidence": evidence[:4],
    }
    return score, facts


# --------------------------------------------------------------------------
# Component 3: Experience years (weight ~0.15)
# --------------------------------------------------------------------------

def experience_score(candidate: dict) -> tuple[float, dict]:
    yoe = candidate.get("profile", {}).get("years_of_experience", 0.0)
    if 5.0 <= yoe <= 9.0:
        score = 1.0
    elif 4.0 <= yoe < 5.0:
        score = 0.85
    elif 9.0 < yoe <= 12.0:
        score = 0.75
    elif 3.0 <= yoe < 4.0:
        score = 0.6
    elif yoe > 12.0:
        score = 0.45
    else:
        score = max(0.1, yoe / 6.0)
    return score, {"years_of_experience": yoe, "in_target_band": 5.0 <= yoe <= 9.0}


# --------------------------------------------------------------------------
# Component 4: Location (weight ~0.10)
# --------------------------------------------------------------------------

def location_score(candidate: dict) -> tuple[float, dict]:
    profile = candidate.get("profile", {})
    signals = candidate.get("redrob_signals", {})
    location = _norm(profile.get("location", ""))
    country = _norm(profile.get("country", ""))
    relocate = bool(signals.get("willing_to_relocate", False))
    remote_ok = signals.get("preferred_work_mode") in ("remote", "flexible")

    if country == "india":
        if any(c in location for c in TIER1_PREFERRED):
            score, label = 1.0, "based in Pune/Noida"
        elif any(c in location for c in TIER1_CITIES):
            score, label = (0.9, "Tier-1 Indian city") if (relocate or remote_ok) else (0.8, "Tier-1 Indian city, prefers staying put")
        else:
            score, label = (0.75, "India, willing to relocate") if relocate else (0.55, "India, outside Tier-1, not relocating")
    else:
        # JD: outside India is case-by-case, no visa sponsorship.
        score, label = (0.3, "outside India but willing to relocate") if relocate else (0.05, "outside India, not relocating")

    return score, {"location": profile.get("location", ""), "country": profile.get("country", ""),
                   "willing_to_relocate": relocate, "location_label": label}


# --------------------------------------------------------------------------
# Component 5: Education (weight ~0.05)
# --------------------------------------------------------------------------

TIER_VALUES = {"tier_1": 1.0, "tier_2": 0.8, "tier_3": 0.5, "tier_4": 0.3, "unknown": 0.3}
RELEVANT_FIELDS = re.compile(r"(computer|software|data|artificial|machine|electronics|electrical|statistic|math|information)", re.I)


def education_score(candidate: dict) -> tuple[float, dict]:
    education = candidate.get("education", [])
    if not education:
        return 0.3, {"education": None}
    best = 0.0
    best_label = ""
    for e in education:
        base = TIER_VALUES.get(e.get("tier", "unknown"), 0.3)
        if RELEVANT_FIELDS.search(e.get("field_of_study", "") or ""):
            base = min(1.0, base + 0.15)
        if base > best:
            best = base
            best_label = f"{e.get('degree', '')} {e.get('field_of_study', '')} ({e.get('tier', 'unknown')})".strip()
    return best, {"education": best_label}


# --------------------------------------------------------------------------
# Red flags from the JD's "things we do NOT want" (applied as a multiplier)
# --------------------------------------------------------------------------

def red_flag_multiplier(candidate: dict, skill_facts: dict, career_facts: dict) -> tuple[float, list[str]]:
    history = candidate.get("career_history", [])
    flags: list[str] = []
    mult = 1.0

    # Consulting-firm-only career.
    if history:
        consulting = [j for j in history if any(f in _norm(j.get("company", "")) for f in CONSULTING_FIRMS)]
        if len(consulting) == len(history) and len(history) >= 2:
            mult *= 0.6
            flags.append("consulting-services-only career")

    # Title-chaser: 3+ jobs averaging under ~20 months.
    finished = [j for j in history if j.get("duration_months") is not None]
    if len(finished) >= 3:
        avg_tenure = sum(j["duration_months"] for j in finished) / len(finished)
        if avg_tenure < 20:
            mult *= 0.8
            flags.append(f"short average tenure ({avg_tenure:.0f} months/role)")

    # CV/speech-heavy without retrieval/NLP exposure.
    cov = skill_facts.get("core_group_coverage", {})
    if skill_facts.get("off_focus_count", 0) >= 4 and (cov.get("embeddings_retrieval", 0) < 0.3):
        mult *= 0.7
        flags.append("primarily CV/speech expertise without NLP/IR depth")

    # Pure research background with no production evidence.
    all_titles = " ".join(j.get("title", "") for j in history)
    if RESEARCH_ONLY_PATTERN.search(all_titles) and not career_facts.get("production_evidence"):
        mult *= 0.6
        flags.append("research background without production deployment")

    return mult, flags


# --------------------------------------------------------------------------
# Combination
# --------------------------------------------------------------------------

WEIGHTS = {
    "skill": 0.35,
    "title_career": 0.25,
    "experience": 0.15,
    "location": 0.13,
    "education": 0.05,
    "text_sim": 0.07,
}


def base_score(candidate: dict, text_sim: float = 0.0) -> tuple[float, dict]:
    """Weighted base score (before the behavioral-signal multiplier)."""
    s_skill, f_skill = skill_score(candidate)
    s_career, f_career = title_career_score(candidate)
    s_exp, f_exp = experience_score(candidate)
    s_loc, f_loc = location_score(candidate)
    s_edu, f_edu = education_score(candidate)

    # Anti-keyword-stuffer gate: skills without any career corroboration
    # (relevant title or production evidence) are heavily discounted.
    career_evidence = max(s_career, 0.0)
    if career_evidence < 0.45:
        s_skill *= 0.35
    elif career_evidence < 0.7:
        s_skill *= 0.75

    score = (
        WEIGHTS["skill"] * s_skill
        + WEIGHTS["title_career"] * s_career
        + WEIGHTS["experience"] * s_exp
        + WEIGHTS["location"] * s_loc
        + WEIGHTS["education"] * s_edu
        + WEIGHTS["text_sim"] * text_sim
    )

    mult, flags = red_flag_multiplier(candidate, f_skill, f_career)
    score *= mult

    # Inflated skill-duration claims: keyword-stuffing suspicion penalty.
    stuff = stuffing_penalty(candidate)
    if stuff < 1.0:
        score *= stuff
        flags.append("skill durations exceed total career length (inflated claims)")

    facts = {
        **f_skill, **f_career, **f_exp, **f_loc, **f_edu,
        "red_flags": flags,
        "components": {
            "skill": round(s_skill, 3),
            "title_career": round(s_career, 3),
            "experience": round(s_exp, 3),
            "location": round(s_loc, 3),
            "education": round(s_edu, 3),
            "text_sim": round(text_sim, 3),
        },
    }
    return score, facts
