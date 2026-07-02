"""Behavioral-signal multiplier from the 23 redrob_signals fields.

Per the JD: "a perfect-on-paper candidate who hasn't logged in for 6 months and
has a 5% recruiter response rate is, for hiring purposes, not actually
available. Down-weight them appropriately."

The multiplier lands in roughly [0.55, 1.30] and is applied on top of the
static-profile base score.
"""

from __future__ import annotations

from datetime import date, datetime


def _parse_date(s: str | None) -> date | None:
    if not s:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None


def signal_multiplier(candidate: dict, reference_date: date) -> tuple[float, dict]:
    sig = candidate.get("redrob_signals", {})
    facts: dict = {}
    mult = 1.0

    # --- Reachability: activity recency + response rate (the big two) -----
    last_active = _parse_date(sig.get("last_active_date"))
    days_inactive = (reference_date - last_active).days if last_active else 999
    facts["days_since_active"] = days_inactive
    if days_inactive <= 14:
        mult *= 1.05
    elif days_inactive <= 45:
        pass  # neutral
    elif days_inactive <= 90:
        mult *= 0.90
    elif days_inactive <= 180:
        mult *= 0.78
    else:
        mult *= 0.62  # effectively dormant on the platform

    rr = float(sig.get("recruiter_response_rate", 0.0))
    facts["recruiter_response_rate"] = rr
    # 0.0 -> 0.80, 0.5 -> 0.95, 1.0 -> 1.10
    mult *= 0.80 + 0.30 * rr

    # --- Availability -----------------------------------------------------
    if sig.get("open_to_work_flag"):
        mult *= 1.08
        facts["open_to_work"] = True
    else:
        facts["open_to_work"] = False

    notice = int(sig.get("notice_period_days", 90))
    facts["notice_period_days"] = notice
    if notice <= 30:
        mult *= 1.05  # JD: sub-30-day notice preferred, buy-out possible
    elif notice > 90:
        mult *= 0.93  # still in scope, "the bar gets higher"

    # --- Credibility / engagement (small nudges) --------------------------
    gh = float(sig.get("github_activity_score", -1))
    facts["github_activity_score"] = gh
    if gh >= 60:
        mult *= 1.06  # JD wants external validation / open-source signal
    elif gh >= 20:
        mult *= 1.03

    icr = float(sig.get("interview_completion_rate", 1.0))
    facts["interview_completion_rate"] = icr
    if icr < 0.5:
        mult *= 0.90  # ghosts interviews

    oar = float(sig.get("offer_acceptance_rate", -1))
    if 0 <= oar < 0.3:
        mult *= 0.95  # collects offers, rarely accepts

    verified = sum(
        bool(sig.get(k)) for k in ("verified_email", "verified_phone", "linkedin_connected")
    )
    if verified == 3:
        mult *= 1.02
    elif verified == 0:
        mult *= 0.95

    completeness = float(sig.get("profile_completeness_score", 0))
    if completeness < 40:
        mult *= 0.95

    # Recruiter demand corroboration (others found this profile credible).
    if int(sig.get("saved_by_recruiters_30d", 0)) >= 5:
        mult *= 1.02

    facts["signal_multiplier"] = round(mult, 3)
    return mult, facts
