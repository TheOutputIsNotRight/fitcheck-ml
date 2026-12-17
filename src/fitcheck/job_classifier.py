"""Job-post classifier: linear SVM on TF-IDF text features (decisions D9, D10).

Task: given a job post's text, predict which of the 25 job families it
belongs to.

Why a linear SVM:
- TF-IDF turns each post into up to 200k sparse word/word-pair features. In such
  high-dimensional sparse spaces the classes are usually close to linearly
  separable, and a linear SVM (maximum-margin hyperplane) is the standard
  strong baseline for text classification.
- It is fast: training on ~40k posts takes seconds.

Labels (D10): posts whose CORE title exactly matches an O*NET job title get
that title's family. To stop the model from simply re-learning the title
rule, the post's own title is REMOVED from its text before training and
prediction (``remove_title``).
"""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

# LinkedIn job function -> the families that are CONSISTENT with it.
# Used only for the independent check (D10): a prediction counts as
# consistent if its family appears in the set for any of the post's
# LinkedIn functions. "Other", "General Business" and "Management" are too
# broad to check and are ignored.
LINKEDIN_TO_FAMILIES = {
    "Information Technology": {"Software & Web Development", "Data, Databases & Analytics",
                               "IT Infrastructure & Support", "Cybersecurity"},
    "Engineering": {"Architecture & Engineering", "Software & Web Development",
                    "Data, Databases & Analytics", "IT Infrastructure & Support", "Cybersecurity",
                    "Installation, Maintenance & Repair"},
    "Analyst": {"Data, Databases & Analytics", "Business & Financial Operations",
                "Life, Physical & Social Science", "Cybersecurity"},
    "Research": {"Life, Physical & Social Science", "Data, Databases & Analytics",
                 "Healthcare Practitioners"},
    "Science": {"Life, Physical & Social Science", "Healthcare Practitioners",
                "Data, Databases & Analytics"},
    "Health Care Provider": {"Healthcare Practitioners", "Healthcare Support",
                             "Community & Social Service", "Personal Care & Service"},
    "Sales": {"Sales"},
    "Business Development": {"Sales", "Management"},
    "Marketing": {"Arts, Design, Media & Sports", "Sales", "Management",
                  "Business & Financial Operations"},
    "Advertising": {"Arts, Design, Media & Sports", "Sales"},
    "Public Relations": {"Arts, Design, Media & Sports"},
    "Writing/Editing": {"Arts, Design, Media & Sports", "Office & Administrative Support"},
    "Art/Creative": {"Arts, Design, Media & Sports"},
    "Design": {"Arts, Design, Media & Sports", "Architecture & Engineering",
               "Software & Web Development"},
    "Finance": {"Business & Financial Operations", "Management", "Office & Administrative Support"},
    "Accounting/Auditing": {"Business & Financial Operations", "Office & Administrative Support"},
    "Legal": {"Legal", "Office & Administrative Support"},
    "Human Resources": {"Business & Financial Operations", "Management",
                        "Office & Administrative Support"},
    "Administrative": {"Office & Administrative Support"},
    "Customer Service": {"Office & Administrative Support", "Sales", "Personal Care & Service",
                         "Food Preparation & Serving"},
    "Education": {"Education & Library"},
    "Training": {"Education & Library", "Business & Financial Operations"},
    "Manufacturing": {"Production", "Architecture & Engineering",
                      "Installation, Maintenance & Repair"},
    "Production": {"Production", "Food Preparation & Serving"},
    "Quality Assurance": {"Production", "Architecture & Engineering", "Software & Web Development"},
    "Supply Chain": {"Transportation & Material Moving", "Business & Financial Operations",
                     "Management"},
    "Distribution": {"Transportation & Material Moving"},
    "Purchasing": {"Business & Financial Operations"},
    "Project Management": {"Management", "Business & Financial Operations",
                           "IT Infrastructure & Support"},
    "Product Management": {"Management", "Software & Web Development"},
    "Strategy/Planning": {"Management", "Business & Financial Operations"},
    "Consulting": {"Business & Financial Operations", "Management"},
}


def remove_title(text: str, title: str, core: str | None = None) -> str:
    """Delete the post's own title (and its core form) from its text."""
    for t in {title, core} - {None, ""}:
        if len(t) > 2:
            text = re.sub(re.escape(t), " ", text, flags=re.I)
    return text


def make_pipeline(C: float = 0.5) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.5, sublinear_tf=True,
                                  max_features=200_000, stop_words="english",
                                  token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9+#.]*[a-zA-Z0-9+#]\b")),
        ("svm", LinearSVC(C=C, class_weight="balanced", random_state=0)),
    ])


def consistent_with_linkedin(pred: str, functions: list[str]) -> bool | None:
    """True/False if the post has a checkable LinkedIn function, else None."""
    sets = [LINKEDIN_TO_FAMILIES[f] for f in functions if f in LINKEDIN_TO_FAMILIES]
    if not sets:
        return None
    return any(pred in s for s in sets)


def decision_margin(pipe: Pipeline, texts: list[str]) -> np.ndarray:
    """Signed distance to each family's hyperplane (higher = more confident)."""
    return pipe.decision_function(texts)
