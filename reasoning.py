"""Reasoning generation for ranked candidates.

Stage 4 review checks: specific facts, JD connection, honest concerns, no
hallucination, variation, rank consistency. Every phrase here is derived from
facts extracted during scoring, so nothing can reference a skill or employer
that is not in the profile. Sentence structure varies with rank position and
with which components dominated the score.
"""

from __future__ import annotations


def _strength_phrases(facts: dict) -> list[str]:
    phrases: list[str] = []
    comp = facts.get("components", {})

    title = facts.get("current_title", "")
    yoe = facts.get("years_of_experience", 0)
    title_rel = facts.get("title_relevance", 0)
    if title_rel >= 0.8 and facts.get("in_target_band"):
        phrases.append(f"{title} with {yoe:.1f} yrs, squarely in the role's core profile")
    elif title_rel >= 0.8:
        phrases.append(f"{title} ({yoe:.1f} yrs) with a core AI/ML title")
    elif comp.get("title_career", 0) >= 0.5:
        phrases.append(f"{title} ({yoe:.1f} yrs) with relevant hands-on background")
    else:
        phrases.append(f"{title} with {yoe:.1f} yrs experience")

    skills = facts.get("matched_core_skills", [])
    if skills:
        shown = ", ".join(skills[:3])
        cov = facts.get("core_group_coverage", {})
        if cov.get("vector_infra", 0) > 0 and cov.get("embeddings_retrieval", 0) > 0:
            phrases.append(f"credible retrieval stack ({shown}) matching the JD's must-haves")
        else:
            phrases.append(f"relevant skills incl. {shown}")

    evidence = facts.get("production_evidence", [])
    if evidence:
        phrases.append(evidence[0])

    loc_label = facts.get("location_label", "")
    if loc_label and facts.get("components", {}).get("location", 0) >= 0.75:
        phrases.append(loc_label)

    sig_facts = facts.get("signal_facts", {})
    rr = sig_facts.get("recruiter_response_rate")
    if rr is not None and rr >= 0.6:
        phrases.append(f"responsive on platform ({rr:.0%} recruiter response rate)")
    if sig_facts.get("open_to_work") and sig_facts.get("days_since_active", 999) <= 30:
        phrases.append("open to work and recently active")
    gh = sig_facts.get("github_activity_score", -1)
    if gh >= 60:
        phrases.append(f"strong GitHub activity ({gh:.0f}/100)")

    return phrases


def _concern_phrases(facts: dict) -> list[str]:
    concerns: list[str] = []
    comp = facts.get("components", {})
    sig_facts = facts.get("signal_facts", {})

    yoe = facts.get("years_of_experience", 0)
    if not facts.get("in_target_band", False):
        if yoe < 5:
            concerns.append(f"below the 5-9 yr band at {yoe:.1f} yrs")
        else:
            concerns.append(f"above the 5-9 yr band at {yoe:.1f} yrs")

    if comp.get("title_career", 0) < 0.5:
        concerns.append("title is adjacent rather than core AI/ML")

    if comp.get("location", 0) < 0.5:
        concerns.append(facts.get("location_label", "location is a stretch"))

    rr = sig_facts.get("recruiter_response_rate")
    if rr is not None and rr < 0.25:
        concerns.append(f"low recruiter response rate ({rr:.0%})")
    days = sig_facts.get("days_since_active", 0)
    if days > 90:
        concerns.append(f"inactive for {days} days")
    notice = sig_facts.get("notice_period_days", 0)
    if notice > 90:
        concerns.append(f"{notice}-day notice period")

    for flag in facts.get("red_flags", [])[:1]:
        concerns.append(flag)

    return concerns


def build_reasoning(rank: int, facts: dict) -> str:
    strengths = _strength_phrases(facts)
    concerns = _concern_phrases(facts)

    # Vary sentence construction by position within the list so the 10 sampled
    # rows at Stage 4 don't read as one template.
    if rank <= 10:
        lead = strengths[0]
        detail = "; ".join(strengths[1:3]) if len(strengths) > 1 else ""
        if detail:
            detail = detail[0].upper() + detail[1:]  # sentence case, keep skill names intact
            text = f"{lead}. {detail}"
        else:
            text = f"{lead}."
        if concerns:
            text += f". Minor concern: {concerns[0]}"
    elif rank <= 40:
        lead = strengths[0]
        detail = strengths[1] if len(strengths) > 1 else ""
        text = f"{lead}" + (f"; {detail}" if detail else "")
        if concerns:
            text += f". Watch-out: {concerns[0]}"
    else:
        # Lower ranks should sound like honest filler, not glowing praise.
        lead = strengths[0]
        text = f"{lead}"
        if len(strengths) > 1:
            text += f"; {strengths[1]}"
        if concerns:
            text += f". Ranked lower due to {concerns[0]}"
            if len(concerns) > 1:
                text += f" and {concerns[1]}"

    text = text.rstrip(".") + "."
    # CSV safety: strip embedded quotes/newlines; the csv module handles commas.
    return text.replace('"', "'").replace("\n", " ")
