"""End-to-end inference: everything the app needs from the three models.

    fc = FitCheck.load()
    cv = fc.parse_cv(cv_text)
    placement = fc.place(cv, quiz)                  # GMM career map
    ranked = fc.score(cv, [fc.parse_job(t, d) ...])  # SVM + logistic regression
    fc.explain(cv, job)                             # per-feature "why" breakdown
    fc.what_if(cv, job, add_skills=["Docker"])      # what-if panel
    fc.learning_plan(cv, jobs)                      # which missing skills help most

Nothing here stores the CV (D19): every function takes it as an argument.

How the "why" breakdown works: the logistic regression's log-odds is
    intercept + sum_j coef_j * z_j,   z_j = (x_j - mean_j) / sd_j
so each feature's contribution coef_j * z_j says how much it pushed THIS pair
above (+) or below (-) an average pair, and the contributions plus the
intercept add up exactly to the model's score.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date

import joblib
import numpy as np
import pandas as pd

from . import paths
from . import profile as prof
from .fit_features import PairFeaturizer, missing_skills, skill_coverage
from .logreg_scratch import sigmoid
from .skills import get_matcher
from .text import clean_text

FEATURE_LABELS = {
    "text_similarity": "Wording overlap between CV and post",
    "experience_shortfall": "Years of experience missing",
    "experience_surplus": "Overqualified by experience",
    "education_shortfall": "Education level missing",
    "education_surplus": "Overqualified by education",
    "seniority_gap": "Seniority asked vs yours",
    "same_job_family": "Same job family",
    "career_family_overlap": "Career-map overlap",
    "skill_coverage": "Required skills you have",
}


@dataclass
class CVProfile:
    text: str
    skills: set[str]
    exp_years: float
    edu_level: int
    seniority: int


@dataclass
class JobProfile:
    job_id: str
    title: str
    text: str
    skills: set[str]
    exp_years: float
    edu_level: int
    seniority: int
    meta: dict = field(default_factory=dict)   # company, location, url, ...


@dataclass
class FitCheck:
    career_map: object
    job_classifier: object
    fit_model: dict
    featurizer: PairFeaturizer

    @classmethod
    def load(cls, models_dir=paths.MODELS) -> "FitCheck":
        cm = joblib.load(models_dir / "career_map.joblib")
        svm = joblib.load(models_dir / "job_classifier.joblib")
        fit = joblib.load(models_dir / "fit_model.joblib")
        featurizer = PairFeaturizer(svm, cm, tfidf=joblib.load(models_dir / "fit_tfidf.joblib"))
        return cls(cm, svm, fit, featurizer)

    # ---------------------------------------------------------- parsing
    @staticmethod
    def parse_cv(text: str, extra_skills: set[str] | None = None,
                 removed_skills: set[str] | None = None) -> CVProfile:
        """``extra_skills``/``removed_skills`` come from the editable skill chips (D26)."""
        text = clean_text(text)
        skills = (set(get_matcher().extract(text)) | set(extra_skills or ())) - set(removed_skills or ())
        years = prof.cv_experience_years(text, current_year=date.today().year)
        return CVProfile(text, skills, years, prof.cv_education(text), prof.seniority_from_years(years))

    @staticmethod
    def parse_job(title: str, description: str, job_id: str = "", level: str | None = None,
                  meta: dict | None = None) -> JobProfile:
        text = clean_text(f"{title}. {description}")
        return JobProfile(str(job_id), title, text, set(get_matcher().extract(text)),
                          prof.job_experience_years(text), prof.job_education(text),
                          prof.job_seniority(title, text, level), meta or {})

    # ------------------------------------------------------- career map
    def place(self, cv: CVProfile, quiz: dict[str, float] | None = None) -> dict:
        return self.career_map.place_user(cv.skills, quiz)

    def job_family(self, text: str) -> str:
        return str(self.job_classifier.predict([text])[0])

    # ---------------------------------------------------------- scoring
    def features(self, cv: CVProfile, jobs: list[JobProfile]) -> pd.DataFrame:
        pairs = pd.DataFrame({
            "cv_id": 0, "job_id": [j.job_id or str(i) for i, j in enumerate(jobs)],
            "cv_text": cv.text, "job_text": [j.text for j in jobs],
            "cv_skills": [cv.skills] * len(jobs), "job_skills": [j.skills for j in jobs],
            "cv_exp_years": cv.exp_years, "cv_edu_level": cv.edu_level, "cv_seniority": cv.seniority,
            "job_exp_years": [j.exp_years for j in jobs], "job_edu_level": [j.edu_level for j in jobs],
            "job_seniority": [j.seniority for j in jobs],
        })
        # job_ids must be unique for the per-document caches in transform().
        pairs["job_id"] = [f"{k}#{i}" for i, k in enumerate(pairs["job_id"])]
        return self.featurizer.transform(pairs).reset_index(drop=True)

    def _logit_parts(self, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
        model = self.fit_model["model"]
        scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
        cols = self.fit_model["features"]
        # Clip to the 1st-99th percentile of the training pairs: a logistic
        # regression extrapolates linearly, so e.g. a very short CV (whose
        # wording overlap with a post can be 5+ standard deviations above a
        # typical pair) would otherwise dominate the score.
        lo, hi = self.fit_model.get("feature_min"), self.fit_model.get("feature_max")
        Xc = X[cols].clip(lower=pd.Series(lo), upper=pd.Series(hi), axis=1) if lo else X[cols]
        z = scaler.transform(Xc)
        return pd.DataFrame(z * lr.coef_[0], columns=cols, index=X.index), float(lr.intercept_[0])

    def score(self, cv: CVProfile, jobs: list[JobProfile]) -> pd.DataFrame:
        """One row per job, best first: probability, label, matched/missing skills."""
        if not jobs:
            return pd.DataFrame()
        X = self.features(cv, jobs)
        parts, intercept = self._logit_parts(X)
        p = sigmoid(parts.sum(axis=1).to_numpy() + intercept)
        out = pd.DataFrame({
            "job_id": [j.job_id for j in jobs], "title": [j.title for j in jobs],
            "probability": p,
            "label": np.where(p >= self.fit_model["threshold"], "Good Fit", "Stretch"),
            "skill_coverage": X["skill_coverage"],
            "matched_skills": [sorted(cv.skills & j.skills) for j in jobs],
            "missing_skills": [missing_skills(cv.skills, j.skills) for j in jobs],
            "meta": [j.meta for j in jobs],
        })
        return pd.concat([out, X.drop(columns="skill_coverage")], axis=1).sort_values(
            "probability", ascending=False).reset_index(drop=True)

    def explain(self, cv: CVProfile, job: JobProfile) -> dict:
        X = self.features(cv, [job])
        parts, intercept = self._logit_parts(X)
        contrib = parts.iloc[0].sort_values(key=np.abs, ascending=False)
        return {
            "probability": float(sigmoid(np.array([contrib.sum() + intercept]))[0]),
            "intercept": intercept,
            "contributions": [{"feature": f, "label": FEATURE_LABELS[f], "value": float(X.iloc[0][f]),
                               "contribution": float(c)} for f, c in contrib.items()],
            "skill_coverage": float(skill_coverage(cv.skills, job.skills)),
            "matched_skills": sorted(cv.skills & job.skills),
            "missing_skills": missing_skills(cv.skills, job.skills),
            "job_family": self.job_family(job.text), "cv_family": self.job_family(cv.text),
        }

    # ---------------------------------------------------------- what-if
    @staticmethod
    def with_changes(cv: CVProfile, add_skills=(), add_years: float = 0.0,
                     edu_level: int | None = None) -> CVProfile:
        """A copy of the CV as if it listed extra skills / years / a degree.
        Added skills are also appended to the text, as they would be on a real CV."""
        add = set(add_skills) - cv.skills
        years = cv.exp_years + add_years
        return replace(cv, text=cv.text + ("\nSkills: " + ", ".join(sorted(add)) if add else ""),
                       skills=cv.skills | add, exp_years=years,
                       edu_level=cv.edu_level if edu_level is None else edu_level,
                       seniority=prof.seniority_from_years(years))

    def what_if(self, cv: CVProfile, job: JobProfile, **changes) -> dict:
        before = float(self.score(cv, [job])["probability"].iloc[0])
        after = float(self.score(self.with_changes(cv, **changes), [job])["probability"].iloc[0])
        return {"before": before, "after": after, "change": after - before}

    def learning_plan(self, cv: CVProfile, jobs: list[JobProfile], top_n: int = 8) -> pd.DataFrame:
        """Missing skills ranked by how much learning each one raises the average
        fit probability over ``jobs`` (and how many of those jobs ask for it)."""
        base = self.score(cv, jobs)["probability"].mean()
        counts = pd.Series([s for j in jobs for s in missing_skills(cv.skills, j.skills)]).value_counts()
        rows = []
        for skill in counts.head(25).index:
            p = self.score(self.with_changes(cv, add_skills=[skill]), jobs)["probability"].mean()
            rows.append({"skill": skill, "jobs_asking": int(counts[skill]), "avg_gain": float(p - base),
                         "category": get_matcher().category(skill)})
        return pd.DataFrame(rows).sort_values(["avg_gain", "jobs_asking"], ascending=False).head(top_n)
