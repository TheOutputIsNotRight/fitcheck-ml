"""End-to-end behaviour of the trained models (skipped until all are trained)."""
import numpy as np
import pytest

from fitcheck import paths

NEEDED = ["career_map.joblib", "job_classifier.joblib", "fit_model.joblib", "fit_tfidf.joblib"]
pytestmark = pytest.mark.skipif(not all((paths.MODELS / f).exists() for f in NEEDED),
                                reason="train all models first")

CV = """Computer Science student. B.Sc. in Computer Science, expected 2027.
Software Engineering Intern (June 2025 - September 2025): Python, FastAPI, PostgreSQL, Docker, Git.
Skills: Python, Java, SQL, JavaScript, React, TypeScript, Linux, pandas, scikit-learn."""

SWE = ("Junior Software Engineer", "Build web services in Python and TypeScript with React, "
       "PostgreSQL and Docker. Bachelor's degree in Computer Science. Kubernetes is a plus.")
NURSE = ("Registered Nurse", "Provide patient care in a hospital ward. Administer medication, "
         "monitor vital signs and maintain electronic health records. BLS certification required.")
SENIOR = ("Senior Software Engineer", "Requires 8+ years of experience building distributed "
          "systems in Python and Java. Lead architecture reviews and mentor engineers.")


@pytest.fixture(scope="module")
def fc():
    from fitcheck.matcher import FitCheck
    return FitCheck.load()


@pytest.fixture(scope="module")
def cv(fc):
    return fc.parse_cv(CV)


def test_cv_parsing(cv):
    assert {"Python", "Docker", "React.js"} <= cv.skills
    assert cv.edu_level >= 3


def test_software_job_beats_nursing_job(fc, cv):
    jobs = [fc.parse_job(*NURSE, job_id="n"), fc.parse_job(*SWE, job_id="s")]
    ranked = fc.score(cv, jobs)
    assert list(ranked["job_id"]) == ["s", "n"]


def test_junior_job_beats_senior_job_for_a_student(fc, cv):
    ranked = fc.score(cv, [fc.parse_job(*SENIOR, job_id="sr"), fc.parse_job(*SWE, job_id="jr")])
    assert ranked["job_id"].iloc[0] == "jr"


def test_contributions_add_up_to_probability(fc, cv):
    from fitcheck.logreg_scratch import sigmoid
    e = fc.explain(cv, fc.parse_job(*SWE))
    logit = e["intercept"] + sum(c["contribution"] for c in e["contributions"])
    assert np.isclose(sigmoid(np.array([logit]))[0], e["probability"])


def test_learning_a_missing_skill_does_not_lower_fit(fc, cv):
    job = fc.parse_job(*SWE)
    r = fc.what_if(cv, job, add_skills=["Kubernetes"])
    assert r["after"] >= r["before"]


def test_skill_chips_edit_the_skill_set(fc):
    cv = fc.parse_cv(CV, extra_skills={"Rust"}, removed_skills={"Java"})
    assert "Rust" in cv.skills and "Java" not in cv.skills
