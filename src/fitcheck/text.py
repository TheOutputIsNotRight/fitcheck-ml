"""Text cleaning shared by CVs and job posts.

The same functions run at training time and in the live app, so a CV is
cleaned exactly the same way in both places (no train/serve mismatch).
"""
from __future__ import annotations

import re
import unicodedata

# Section headers that the fit-pair CVs glue onto the next word,
# e.g. "SummaryHighly motivated..." or "ExperienceAccountant,08/2014".
_SECTION_WORDS = (
    "Summary", "Professional Summary", "Experience", "Work Experience", "Education",
    "Education and Training", "Skills", "Highlights", "Accomplishments", "Certifications",
    "Interests", "Additional Information", "Languages", "Projects", "Qualifications",
    "Professional Experience", "Activities and Honors", "Affiliations", "Presentations",
    "Publications", "Awards", "Core Qualifications", "Career Overview", "Objective",
)
_SECTION_GLUE = re.compile(r"\b(" + "|".join(sorted(map(re.escape, _SECTION_WORDS), key=len, reverse=True)) + r")(?=[A-Z])")
_WS = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """Normalise unicode, drop broken characters and fix glued section headers."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("�", " ")          # the "�" replacement character
    text = _SECTION_GLUE.sub(r"\1 ", text)       # "SummaryHighly" -> "Summary Highly"
    text = re.sub(r"[•●▪‣⁃]", " ", text)  # bullet symbols
    return _WS.sub(" ", text).strip()


# Tokens keep the characters that matter in tech names: c++, c#, .net, node.js, ci/cd.
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#.]*[a-z0-9+#]|[a-z0-9]|\.[a-z]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens, keeping '+', '#' and inner dots (c++, c#, node.js)."""
    return _TOKEN.findall(text.lower())
