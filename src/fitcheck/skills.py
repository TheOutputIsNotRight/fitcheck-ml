"""Dictionary-based skill extraction (decision D12).

How it works, step by step:
1. ``build_vocabulary`` turns the curated list (skill_vocabulary.py) plus
   O*NET's hot / in-demand technologies into a table of
   alias -> canonical skill.
2. Every alias is tokenised the same way as the input text, giving a tuple
   of tokens, e.g. "scikit-learn" -> ("scikit", "learn").
3. ``SkillMatcher.extract`` slides over the text's tokens and, at each
   position, tries the LONGEST alias first ("apache spark" before "spark").
   A match consumes its tokens, so "microsoft sql server" is one skill, not
   two.
4. Case-sensitive rules catch names that are ordinary words (R, Go, Excel)
   only in a technical context.

Everything is deterministic and explainable: for any skill found we can
show the exact alias that triggered it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import paths
from .skill_vocabulary import CASE_SENSITIVE_SKILLS, SOFT_CATEGORIES, VOCABULARY
from .text import clean_text, tokenize

# Vendor prefixes stripped from O*NET names to get the name people write
# ("Oracle Java" -> "Java", "The MathWorks MATLAB" -> "MATLAB").
_VENDORS = (
    "the mathworks", "microsoft", "oracle", "adobe", "ibm", "google", "amazon", "apache",
    "autodesk", "atlassian", "intuit", "esri", "sap", "salesforce", "apple", "red hat",
    "national instruments", "dassault systemes", "bentley", "cisco", "vmware", "meta",
)
# Words that must never become an alias on their own after stripping a vendor
# ("Microsoft Teams" -> "teams" would match "cross-functional teams").
_STOP_ALIASES = {
    "teams", "word", "access", "project", "office", "dynamics", "publisher", "notes", "docs",
    "drive", "forms", "sheets", "slides", "outlook", "excel", "sites", "keep", "meet", "chat",
    "calendar", "classroom", "analytics", "cloud", "software", "server", "database", "windows",
    "visual studio", "edge", "store", "pages", "numbers", "maps", "search", "ads", "data",
    "studio", "flow", "planner", "lists", "bookings", "stream", "sway", "loop", "power",
    "spring", "express", "go", "r", "c", "spark", "unity", "chef", "puppet", "sketch", "react",
    "swift", "rust", "dart", "julia", "ruby", "node", "rest", "lean", "epic", "illustrator",
    "premiere", "shell", "script", "ios", "android", "linux", "hadoop", "kafka",
    "google", "facebook", "youtube", "linkedin", "twitter", "instagram", "tiktok", "chatbot",
}

_LIST_BEFORE = r"(?:(?<=, )|(?<=,)|(?<=/)|(?<=\()|(?<=\( )|(?<=: )|(?<=; )|(?<=and )|(?<=or )|(?<=\| ))"
_LIST_AFTER = r"(?=\s*(?:[,/);|]|\.(?:\s|$)|$|\s+and\b|\s+or\b))"


@dataclass(frozen=True)
class Skill:
    name: str
    category: str
    soft: bool = False


@dataclass
class Vocabulary:
    skills: dict[str, Skill] = field(default_factory=dict)          # canonical -> Skill
    aliases: dict[tuple[str, ...], str] = field(default_factory=dict)  # token tuple -> canonical
    alias_text: dict[tuple[str, ...], str] = field(default_factory=dict)  # token tuple -> original alias

    def add(self, canonical: str, category: str, alias: str, soft: bool = False) -> None:
        self.skills.setdefault(canonical, Skill(canonical, category, soft))
        toks = tuple(tokenize(alias))
        if not toks:
            return
        # The first definition wins, so curated aliases beat automatic ones.
        self.aliases.setdefault(toks, canonical)
        self.alias_text.setdefault(toks, alias)


def _parse_curated(vocab: Vocabulary) -> None:
    category = "Other"
    for raw in VOCABULARY.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            category = line[1:-1]
            continue
        names = [p.strip() for p in line.split("|") if p.strip()]
        canonical = names[0]
        soft = category in SOFT_CATEGORIES
        # A canonical name like "Chef (configuration management)" is matched
        # only through its explicit aliases, never through its bare word.
        base = re.sub(r"\s*\(.*\)$", "", canonical)
        if base == canonical:
            vocab.add(canonical, category, canonical, soft)
        else:
            vocab.skills.setdefault(canonical, Skill(canonical, category, soft))
        for alias in names[1:]:
            vocab.add(canonical, category, alias, soft)
    for canonical in CASE_SENSITIVE_SKILLS:
        if canonical not in vocab.skills:
            vocab.skills[canonical] = Skill(canonical, "Programming languages")


def _strip_vendor(name: str) -> str:
    low = name.lower()
    for v in _VENDORS:
        if low.startswith(v + " "):
            name = name[len(v) + 1:]
            break
    return re.sub(r"\s+software$", "", name, flags=re.I).strip()


def _add_onet_hot_technologies(vocab: Vocabulary, matcher_for_check: "SkillMatcher") -> int:
    """Add O*NET hot / in-demand software that the curated list does not cover."""
    added = 0
    for name in onet_hot_technology_names():
        if matcher_for_check.extract(name):       # already covered by a curated alias
            continue
        # Skip generic category names ("Reporting software", "Software
        # development tools"): after the first letter they contain no capital
        # letters or digits, so they describe a kind of tool, not a product.
        if not re.search(r"[A-Z0-9]", name[1:]):
            continue
        short = _strip_vendor(name)
        if len(short) < 3 or short.lower() in _STOP_ALIASES:
            continue
        vocab.add(short, "Other software (O*NET)", name)
        # A one-word short name is only a safe alias if it looks like a product
        # name (two capitals or a digit: "LabVIEW", "DB2", "CATIA"). Otherwise
        # ordinary words like "Inventor", "Hive" or "Maya" would match everywhere,
        # so only the full vendor-qualified name is used.
        one_word = len(tokenize(short)) == 1
        looks_like_product = len(re.findall(r"[A-Z]", short)) >= 2 or bool(re.search(r"\d", short))
        if not one_word or looks_like_product:
            vocab.add(short, "Other software (O*NET)", short)
        added += 1
    return added


class SkillMatcher:
    """Find canonical skills in free text."""

    def __init__(self, vocab: Vocabulary):
        self.vocab = vocab
        self.max_len = max((len(k) for k in vocab.aliases), default=1)
        self._case_rules: list[tuple[str, re.Pattern]] = []
        for canonical, (word, mode, extra) in CASE_SENSITIVE_SKILLS.items():
            pats = list(extra)
            w = re.escape(word)
            if mode == "anywhere":
                pats.append(rf"(?<![\w.#+-]){w}(?![\w#+-]|\.\w)")
            else:
                pats.append(rf"{_LIST_BEFORE}{w}{_LIST_AFTER}")
            self._case_rules.append((canonical, re.compile("|".join(f"(?:{p})" for p in pats))))

    def extract(self, text: str, with_evidence: bool = False):
        """Return the set of canonical skills in ``text``.

        With ``with_evidence=True`` returns {skill: matched alias} instead,
        which the app shows as "Matched 'JS' -> JavaScript".
        """
        text = clean_text(text)
        toks = tokenize(text)
        found: dict[str, str] = {}
        i, n = 0, len(toks)
        while i < n:
            for length in range(min(self.max_len, n - i), 0, -1):
                key = tuple(toks[i:i + length])
                canonical = self.vocab.aliases.get(key)
                if canonical is not None:
                    found.setdefault(canonical, self.vocab.alias_text[key])
                    i += length
                    break
            else:
                i += 1
        for canonical, pattern in self._case_rules:
            m = pattern.search(text)
            if m and canonical not in found:
                found[canonical] = m.group(0).strip()
        return found if with_evidence else set(found)

    def is_soft(self, skill: str) -> bool:
        s = self.vocab.skills.get(skill)
        return bool(s and s.soft)

    def category(self, skill: str) -> str:
        s = self.vocab.skills.get(skill)
        return s.category if s else "Other"


HOT_TECH_FILE = Path(__file__).parent / "resources" / "onet_hot_technologies.txt"


def onet_hot_technology_names() -> list[str]:
    """O*NET hot / in-demand software names.

    Read from a small file shipped inside the package, so the deployed app
    builds exactly the same vocabulary as training without the raw O*NET data.
    ``write_hot_technology_file`` regenerates it from the raw data.
    """
    lines = HOT_TECH_FILE.read_text(encoding="utf-8").splitlines()
    return [l for l in lines if l and not l.startswith("#")]


def write_hot_technology_file() -> int:
    sw = pd.read_parquet(paths.ONET / "software_skills.parquet")
    names = sorted(sw[(sw["Hot Technology"] == "Y") | (sw["In Demand"] == "Y")]["Workplace Example"].unique())
    header = HOT_TECH_FILE.read_text(encoding="utf-8").splitlines()[:3]
    HOT_TECH_FILE.write_text("\n".join(header + names) + "\n", encoding="utf-8")
    return len(names)


def build_vocabulary(include_onet: bool = True) -> Vocabulary:
    vocab = Vocabulary()
    _parse_curated(vocab)
    if include_onet:
        _add_onet_hot_technologies(vocab, SkillMatcher(vocab))
    return vocab


@lru_cache(maxsize=1)
def get_matcher() -> SkillMatcher:
    """The shared matcher used everywhere (built once, then cached)."""
    return SkillMatcher(build_vocabulary())
