"""Tests for dictionary skill extraction, especially the tricky cases."""
import pytest

from fitcheck.skills import get_matcher
from fitcheck.text import clean_text, tokenize


@pytest.fixture(scope="module")
def m():
    return get_matcher()


def test_tokenize_keeps_tech_symbols():
    assert tokenize("C++, C#, .NET and Node.js.") == ["c++", "c#", ".net", "and", "node.js"]


def test_clean_text_splits_glued_section_headers():
    assert clean_text("SummaryHighly motivated� person") == "Summary Highly motivated person"


def test_aliases_map_to_canonical(m):
    found = m.extract("Skilled in JS, Postgres, k8s and sklearn.")
    assert {"JavaScript", "PostgreSQL", "Kubernetes", "scikit-learn"} <= found


def test_longest_alias_wins(m):
    found = m.extract("Built ETL jobs on Microsoft SQL Server.")
    assert "Microsoft SQL Server" in found
    assert "SQL" not in found  # consumed by the longer alias


def test_single_letter_languages_only_in_lists(m):
    assert {"R", "C", "Python"} <= m.extract("Languages: Python, R, C, SQL")
    assert "R" not in m.extract("John R. Smith managed the team")
    assert "C" not in m.extract("Earned a grade C in chemistry")


def test_ordinary_words_are_not_skills(m):
    found = m.extract("I excel in fast-paced teams and spent the rest of spring as a chef.")
    assert not {"Microsoft Excel", "REST APIs", "Spring Framework", "Chef (configuration management)"} & found


def test_capitalised_tool_names_still_match(m):
    found = m.extract("Advanced Excel (pivot tables), React, REST services")
    assert {"Microsoft Excel", "React.js", "REST APIs"} <= found


def test_golang_and_go_in_list(m):
    assert "Go" in m.extract("Backend in Golang")
    assert "Go" in m.extract("Java, Go, Rust")
    assert "Go" not in m.extract("Ready to go above and beyond")


def test_evidence_shows_the_alias(m):
    ev = m.extract("Strong JS skills", with_evidence=True)
    assert ev["JavaScript"].lower() == "js"


def test_soft_skills_flagged(m):
    assert m.is_soft("Communication")
    assert not m.is_soft("Python")


def test_generic_onet_categories_are_not_skills(m):
    found = m.extract("Responsible for reporting, productivity and the Google account; Maya is our inventor.")
    assert not {"Reporting", "Productivity", "Google", "Maya", "Inventor"} & found


def test_onet_hot_technology_added(m):
    assert "DB2" in m.extract("Experience with IBM DB2 and mainframes")
