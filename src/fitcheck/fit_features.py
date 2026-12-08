"""Candidate CV-job pair features of the fit model (decision D13).

| feature                 | meaning                                                    |
|-------------------------|------------------------------------------------------------|
| skill_coverage          | share of the job's hard skills found in the CV (0-1)       |
| text_similarity         | TF-IDF cosine similarity of CV text and job text (0-1)     |
| experience_shortfall    | years the job asks for beyond what the CV shows (>= 0)     |
| experience_surplus      | years the CV shows beyond what the job asks for (>= 0)     |
| education_shortfall     | education levels asked beyond those held (>= 0)            |
| education_surplus       | education levels held beyond those asked (>= 0)            |
| seniority_gap           | job seniority minus CV seniority (scale 0-4)               |
| same_job_family         | 1 if the SVM puts CV and job in the same job family        |
| career_family_overlap   | overlap of the GMM family mixes of CV and job (0-1):       |
|                         | sum over families of min(p_cv, p_job)                      |

Gaps are split into a shortfall part and a surplus part (hinge features)
because their effects differ: in the labelled pairs, being OVERqualified
lowers the Good-Fit rate a lot (18% for 6+ surplus years vs ~28%), while a
small shortfall barely matters. A single signed gap forces one slope for both
sides, so it ended up rewarding underqualified CVs.

The last two link the three models together: the SVM (supervised) and the
GMM (unsupervised) become inputs to the logistic regression. Using cluster
membership as a feature is the "cluster-based feature engineering" the
assignment rubric names as a sound reason to use clustering.

The same ``PairFeaturizer`` runs in training and in the live app.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .skills import get_matcher

FEATURES = ["skill_coverage", "text_similarity", "experience_shortfall", "experience_surplus",
            "education_shortfall", "education_surplus", "seniority_gap", "same_job_family",
            "career_family_overlap"]

# Features the logistic regression actually uses, after pruning (D13).
# education_shortfall was dropped: it adds nothing on grouped folds and its
# coefficient came out slightly positive (asking for MORE education than you
# have "helps"), which the app could not honestly explain.
# skill_coverage was dropped: removing it did not lower PR-AUC or ROC-AUC on
# CV-grouped or job-grouped folds, and with the other features present its
# coefficient turned slightly NEGATIVE (it overlaps text_similarity and
# career_family_overlap, r ~ 0.47). A negative weight would make the app say
# "adding a missing skill lowers your fit", so it is shown to the user as
# information (coverage % and missing skills) but not fed to the model.
MODEL_FEATURES = [f for f in FEATURES if f not in ("skill_coverage", "education_shortfall")]


def skill_coverage(cv_skills: set[str], job_skills: set[str]) -> float:
    """Share of the job's HARD skills present in the CV.

    Soft skills ("Communication") are ignored unless the job lists nothing
    else, because almost every post and CV mentions them.
    """
    m = get_matcher()
    hard = {s for s in job_skills if not m.is_soft(s)} or set(job_skills)
    if not hard:
        return 0.0
    return len(hard & set(cv_skills)) / len(hard)


def missing_skills(cv_skills: set[str], job_skills: set[str]) -> list[str]:
    m = get_matcher()
    hard = {s for s in job_skills if not m.is_soft(s)} or set(job_skills)
    return sorted(hard - set(cv_skills))


@dataclass
class PairFeaturizer:
    job_classifier: object          # fitted sklearn Pipeline (TF-IDF + LinearSVC)
    career_map: object              # fitted CareerMap
    tfidf: TfidfVectorizer = field(default=None)

    def fit_text(self, texts: list[str]) -> "PairFeaturizer":
        """Fit the TF-IDF used for text_similarity (on TRAINING texts only)."""
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.8,
                                     sublinear_tf=True, stop_words="english").fit(texts)
        return self

    # Per-document parts, computed once per unique CV or job --------------
    # Results are cached in memory: in the app the same live job posts are
    # scored for every visitor, so their family and family mix are computed
    # once. (Only derived numbers are cached, keyed by a hash; CV text is not kept.)
    _family_cache: dict = field(default_factory=dict, repr=False)
    _mix_cache: dict = field(default_factory=dict, repr=False)
    CACHE_LIMIT = 20_000

    def job_family(self, texts: list[str]) -> np.ndarray:
        keys = [hash(t) for t in texts]
        todo = [i for i, k in enumerate(keys) if k not in self._family_cache]
        if todo:
            preds = self.job_classifier.predict([texts[i] for i in todo])
            if len(self._family_cache) > self.CACHE_LIMIT:
                self._family_cache.clear()
            self._family_cache.update({keys[i]: p for i, p in zip(todo, preds)})
        return np.array([self._family_cache[k] for k in keys])

    def family_mix(self, skills: set[str]) -> np.ndarray:
        key = frozenset(skills)
        if key not in self._mix_cache:
            if len(self._mix_cache) > self.CACHE_LIMIT:
                self._mix_cache.clear()
            self._mix_cache[key] = self.career_map.family_mix_from_skills(set(skills))
        return self._mix_cache[key]

    # Pair features ----------------------------------------------------------
    def transform(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """``pairs`` needs columns: cv_id, job_id, cv_text, job_text, cv_skills,
        job_skills, cv_exp_years, cv_edu_level, cv_seniority, job_exp_years,
        job_edu_level, job_seniority."""
        cvs = pairs.drop_duplicates("cv_id").set_index("cv_id")
        jobs = pairs.drop_duplicates("job_id").set_index("job_id")

        cv_vec = self.tfidf.transform(cvs["cv_text"])
        job_vec = self.tfidf.transform(jobs["job_text"])
        cv_row = {k: i for i, k in enumerate(cvs.index)}
        job_row = {k: i for i, k in enumerate(jobs.index)}
        a = cv_vec[[cv_row[c] for c in pairs["cv_id"]]]
        b = job_vec[[job_row[j] for j in pairs["job_id"]]]
        # Rows are L2-normalised by TfidfVectorizer, so the dot product is the cosine.
        cosine = np.asarray(a.multiply(b).sum(axis=1)).ravel()

        cv_fam = dict(zip(cvs.index, self.job_family(cvs["cv_text"].tolist())))
        job_fam = dict(zip(jobs.index, self.job_family(jobs["job_text"].tolist())))
        cv_mix = {k: self.family_mix(s) for k, s in zip(cvs.index, cvs["cv_skills"])}
        job_mix = {k: self.family_mix(s) for k, s in zip(jobs.index, jobs["job_skills"])}

        both_edu = (pairs["cv_edu_level"] > 0) & (pairs["job_edu_level"] > 0)
        exp_gap = np.clip(pairs["job_exp_years"] - pairs["cv_exp_years"], -10, 10)
        edu_gap = np.where(both_edu, pairs["job_edu_level"] - pairs["cv_edu_level"], 0)
        out = pd.DataFrame({
            "skill_coverage": [skill_coverage(set(c), set(j)) for c, j in zip(pairs["cv_skills"], pairs["job_skills"])],
            "text_similarity": cosine,
            "experience_shortfall": np.clip(exp_gap, 0, None),
            "experience_surplus": np.clip(-exp_gap, 0, None),
            "education_shortfall": np.clip(edu_gap, 0, None),
            "education_surplus": np.clip(-edu_gap, 0, None),
            "seniority_gap": pairs["job_seniority"] - pairs["cv_seniority"],
            "same_job_family": [int(cv_fam[c] == job_fam[j]) for c, j in zip(pairs["cv_id"], pairs["job_id"])],
            "career_family_overlap": [float(np.minimum(cv_mix[c], job_mix[j]).sum())
                                      for c, j in zip(pairs["cv_id"], pairs["job_id"])],
        }, index=pairs.index)
        return out[FEATURES].astype(float)
