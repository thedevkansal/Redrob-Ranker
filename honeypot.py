"""Honeypot detection: flag candidates with internally impossible profiles.

The dataset contains ~80 honeypots (per redrob_signals_doc) whose profiles are
subtly contradictory, e.g. "expert" proficiency in skills used for 0 months, or
claimed years_of_experience that career history dates cannot support. Ranking a
honeypot in the top 100 is heavily penalized, so we detect and zero-score them
before ranking.
"""

from __future__ import annotations

from datetime import date, datetime

# Discrepancy tolerances are deliberately loose: real profiles have gaps,
# overlapping jobs and rounding; only truly impossible combinations get flagged.
YOE_MISMATCH_YEARS = 4.0
EXPERT_ZERO_DURATION_MIN = 2
DURATION_DATE_MISMATCH_MONTHS = 6


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


def honeypot_flags(candidate: dict, reference_date: date) -> list[str]:
    """Return a list of hard inconsistency flags. Non-empty => honeypot."""
    flags: list[str] = []
    profile = candidate.get("profile", {})
    history = candidate.get("career_history", [])
    skills = candidate.get("skills", [])

    # 1. "Expert" proficiency in skills never actually used.
    expert_zero = sum(
        1
        for s in skills
        if s.get("proficiency") == "expert" and s.get("duration_months", 0) == 0
    )
    if expert_zero >= EXPERT_ZERO_DURATION_MIN:
        flags.append(f"{expert_zero} 'expert' skills with 0 months of use")

    # 2. Claimed years_of_experience impossible given career history span.
    yoe = profile.get("years_of_experience")
    starts = [_parse_date(j.get("start_date")) for j in history]
    starts = [d for d in starts if d]
    if yoe is not None and starts:
        earliest = min(starts)
        max_possible_years = (reference_date - earliest).days / 365.25
        if yoe - max_possible_years > YOE_MISMATCH_YEARS:
            flags.append(
                f"claims {yoe:.1f} yrs experience but earliest job started "
                f"{earliest.isoformat()} (max {max_possible_years:.1f} yrs)"
            )

    for job in history:
        start = _parse_date(job.get("start_date"))
        end = _parse_date(job.get("end_date"))

        # 3. Job that ends before it starts, or starts in the future.
        if start and end and end < start:
            flags.append(f"job at {job.get('company')} ends before it starts")
        if start and start > reference_date:
            flags.append(f"job at {job.get('company')} starts in the future")

        # 4. Stated duration_months contradicts the start/end dates.
        dur = job.get("duration_months")
        if start and dur is not None:
            effective_end = end or reference_date
            actual_months = (effective_end - start).days / 30.44
            if abs(actual_months - dur) > DURATION_DATE_MISMATCH_MONTHS:
                flags.append(
                    f"job at {job.get('company')}: duration_months={dur} but dates "
                    f"span {actual_months:.0f} months"
                )

    return flags


def is_honeypot(candidate: dict, reference_date: date) -> bool:
    return bool(honeypot_flags(candidate, reference_date))


def inflated_skill_count(candidate: dict) -> int:
    """Skills claiming more usage months than the whole career could hold.

    This pattern appears in ~9% of the dataset — far too common to be the
    ~80 honeypots — so it is treated as a keyword-stuffing suspicion signal
    (score penalty) rather than a disqualifier. Career length is the more
    generous of summed job durations and claimed years_of_experience, so a
    truncated career history cannot cause a false positive.
    """
    history = candidate.get("career_history", [])
    yoe = candidate.get("profile", {}).get("years_of_experience")
    total_months = sum(j.get("duration_months", 0) for j in history)
    if yoe is not None:
        total_months = max(total_months, int(yoe * 12))
    if total_months <= 0:
        return 0
    return sum(
        1
        for s in candidate.get("skills", [])
        if s.get("duration_months", 0) > total_months + 12
    )


def stuffing_penalty(candidate: dict) -> float:
    """Multiplier in (0, 1] penalizing profiles with inflated skill durations."""
    n = inflated_skill_count(candidate)
    if n == 0:
        return 1.0
    if n == 1:
        return 0.60
    if n == 2:
        return 0.45
    return 0.30
