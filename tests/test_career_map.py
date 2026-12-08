"""Behaviour tests for the trained career map (skipped if it is not trained yet)."""
import joblib
import numpy as np
import pytest

from fitcheck import paths

MODEL = paths.MODELS / "career_map.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run scripts/train_career_map.py first")


@pytest.fixture(scope="module")
def cm():
    return joblib.load(MODEL)


def test_probabilities_sum_to_one(cm):
    r = cm.place_user({"Python", "SQL"})
    assert np.isclose(r["family_probs"].sum(), 1.0)


def test_frontend_developer_lands_in_software(cm):
    r = cm.place_user({"JavaScript", "React.js", "HTML", "CSS", "TypeScript", "Git"})
    assert r["family_probs"].index[0] == "Software, IT & Cybersecurity"


def test_quiz_answers_move_the_user(cm):
    skills = {"Python", "SQL", "Machine learning", "Statistics"}
    base = cm.place_user(skills)["family_probs"]
    quiz = {item: 1 for item in cm.quiz_items} | {"S: Programming": 5, "S: Mathematics": 5}
    moved = cm.place_user(skills, quiz)["family_probs"]
    assert moved["Software, IT & Cybersecurity"] > base["Software, IT & Cybersecurity"]


def test_unknown_skills_fall_back_to_average(cm):
    r = cm.place_user({"definitely-not-a-skill"})
    assert np.isclose(r["family_probs"].sum(), 1.0)
    assert r["evidence_occupations"].empty


def test_quiz_has_twelve_distinct_items(cm):
    assert len(cm.quiz_items) == len(set(cm.quiz_items)) == 12
