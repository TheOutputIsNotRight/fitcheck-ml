"""Rule-based extraction of experience, education and seniority.

These feed the "gap" features of the fit model (decision D13):
- experience gap = years the job asks for - years the CV shows
- education gap  = level the job asks for - level the CV shows
- seniority gap  = job seniority - CV seniority

All rules are simple regular expressions, so each number can be traced
back to the exact words that produced it.
"""
from __future__ import annotations

import re

from .text import clean_text

# ---------------------------------------------------------------- education
# Ordinal scale: 0 unknown, 1 high school, 2 associate/certificate,
# 3 bachelor's, 4 master's, 5 doctorate.
EDUCATION_LEVELS = {0: "Unknown", 1: "High school", 2: "Associate / certificate",
                    3: "Bachelor's", 4: "Master's", 5: "Doctorate"}

_EDU_PATTERNS = [
    (5, r"\b(?:ph\.?\s?d|doctorate|doctoral|doctor of|m\.?d\.|j\.?d\.|pharm\.?d)\b"),
    # "MS"/"BS" alone are NOT degrees ("MS Office"), so the short forms need
    # dots (M.S.) or a degree word after them ("MS in", "MS degree").
    (4, r"\b(?:master'?s?|m\.s\.?|m\.sc\.?|msc|m\.a\.|mba|m\.eng|meng|ms\s+(?:in|degree)|post-?graduate)(?!\w)"),
    (3, r"\b(?:bachelor'?s?|b\.s\.?|b\.sc\.?|bsc|b\.a\.|b\.eng|beng|bs\s+(?:in|degree)|ba\s+(?:in|degree)|undergraduate degree|4-year degree|four-year degree|college degree|university degree)(?!\w)"),
    (2, r"\b(?:associate'?s?(?: degree)?|a\.a\.s?\.?|a\.s\.|(?<!school )diploma|certificate program|vocational|technical school|some college)(?!\w)"),
    (1, r"\b(?:high school|ged|secondary school)\b"),
]
_EDU_RE = [(lvl, re.compile(p, re.I)) for lvl, p in _EDU_PATTERNS]


def education_levels(text: str) -> list[int]:
    t = clean_text(text)
    return [lvl for lvl, rx in _EDU_RE if rx.search(t)]


def cv_education(text: str) -> int:
    """Highest education level mentioned in a CV (0 if none)."""
    levels = education_levels(text)
    return max(levels) if levels else 0


def job_education(text: str) -> int:
    """Education a job asks for: the LOWEST level mentioned, because job posts
    usually state the minimum first ('Bachelor's required, Master's preferred')."""
    levels = education_levels(text)
    return min(levels) if levels else 0


# --------------------------------------------------------------- experience
_YEAR = r"(?:19[7-9]\d|20[0-2]\d)"
_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_DATE = rf"(?:(?:\d{{1,2}}/)?{_YEAR}|{_MONTH}\s+{_YEAR})"
_RANGE = re.compile(
    rf"({_DATE})\s*(?:-|–|—|to|until)\s*({_DATE}|current|present|now|today)", re.I)
_YEARS_PHRASE = re.compile(
    r"(\d{1,2})\s*(?:\+|plus)?\s*(?:-\s*\d{1,2}\s*)?(?:years?|yrs?)\b(?:\s+of)?(?:\s+\w+){0,4}?\s+experience", re.I)


def _year_of(date: str) -> int | None:
    m = re.search(_YEAR, date)
    return int(m.group(0)) if m else None


def cv_experience_years(text: str, current_year: int | None = None) -> float:
    """Career span in years from the date ranges in a CV.

    Uses earliest start -> latest end. "Present" means ``current_year`` for a
    live CV; for dataset CVs (written at an unknown date) it means the latest
    year that appears anywhere in the CV.
    Falls back to an explicit "N years of experience" phrase.
    """
    t = clean_text(text)
    all_years = [int(y) for y in re.findall(_YEAR, t)] + ([current_year] if current_year else [])
    now = max(all_years) if all_years else None
    starts, ends = [], []
    for a, b in _RANGE.findall(t):
        s = _year_of(a)
        e = now if b.lower() in ("current", "present", "now", "today") else _year_of(b)
        if s and e and 0 <= e - s <= 45:
            starts.append(s)
            ends.append(e)
    if starts:
        return float(min(max(ends) - min(starts), 40))
    m = _YEARS_PHRASE.findall(t)
    return float(min(int(m[0]), 40)) if m else 0.0


def job_experience_years(text: str) -> float:
    """Minimum years of experience a job asks for (0 if not stated)."""
    nums = [int(n) for n in _YEARS_PHRASE.findall(clean_text(text))]
    nums = [n for n in nums if n <= 20]
    return float(min(nums)) if nums else 0.0


# ---------------------------------------------------------------- seniority
# 0 intern, 1 entry/junior, 2 mid, 3 senior/lead, 4 manager/director/executive
SENIORITY_LEVELS = {0: "Intern", 1: "Entry / junior", 2: "Mid", 3: "Senior / lead", 4: "Manager / director"}

_TITLE_RULES = [
    (0, r"\b(?:intern|internship|co-?op|trainee|apprentice)\b"),
    (4, r"\b(?:director|vp|vice president|head of|chief|cto|cfo|ceo|coo|president|executive)\b"),
    (3, r"\b(?:senior|sr\.?|lead|principal|staff|architect|manager|supervisor)\b"),
    (1, r"\b(?:junior|jr\.?|entry[- ]level|associate|assistant|graduate|new grad)\b"),
]
_TITLE_RE = [(lvl, re.compile(p, re.I)) for lvl, p in _TITLE_RULES]

# LinkedIn's own experience-level field -> our scale.
LINKEDIN_LEVELS = {"Internship": 0, "Entry level": 1, "Associate": 1, "Mid-Senior level": 2,
                   "Director": 4, "Executive": 4}


def seniority_from_title(title: str) -> int | None:
    """Seniority from a job title, or None if the title gives no signal."""
    for lvl, rx in _TITLE_RE:
        if rx.search(title or ""):
            return lvl
    return None


def seniority_from_years(years: float) -> int:
    """Map years of experience to the seniority scale (used for CVs).

    "Intern" (0) is never inferred from years: it only comes from words
    like "intern" in a title. Zero years therefore means entry level.
    """
    if years < 3:
        return 1
    if years < 7:
        return 2
    if years < 12:
        return 3
    return 4


def job_seniority(title: str, text: str, linkedin_level: str | None = None) -> int:
    """Seniority of a job: title keywords first, then LinkedIn's field, then years asked."""
    lvl = seniority_from_title(title)
    if lvl is not None:
        return lvl
    if linkedin_level in LINKEDIN_LEVELS:
        return LINKEDIN_LEVELS[linkedin_level]
    years = job_experience_years(text)
    # Nothing stated at all -> mid level (2), the neutral middle of the scale,
    # rather than pretending the job is for interns.
    return seniority_from_years(years) if years > 0 else 2
