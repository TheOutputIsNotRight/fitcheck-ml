"""Follow-up check: is C = 1.0 really the best value for the job-family SVM?

The tuning grid in train_job_classifier.py is (0.1, 0.3, 1.0) and its best
value is the largest one, so a still larger C could have been better. This
script scores larger values on the same title-grouped folds. It does not
change the saved model.

Run:  .venv/Scripts/python scripts/check_svm_c.py      (about 7 minutes per value)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold

from fitcheck import paths
from fitcheck.job_classifier import remove_title
from train_job_classifier import grouped_cv

C_VALUES = (1.0, 2.0, 3.0)


def main() -> None:
    p = pd.read_parquet(paths.PROCESSED / "postings.parquet", columns=["title", "title_norm", "text", "family"])
    p = p[p["family"].notna()].reset_index(drop=True)
    texts = [remove_title(t, title, core) for t, title, core in zip(p["text"], p["title"], p["title_norm"])]
    y, groups = p["family"].to_numpy(), p["title_norm"].to_numpy()
    test_folds = [te for _, te in GroupKFold(5).split(texts, y, groups)]

    rows = []
    for C in C_VALUES:
        pred = grouped_cv(texts, y, groups, C)
        per_fold = [f1_score(y[te], pred[te], average="macro") for te in test_folds]
        rows.append({"C": C, "macro_f1": round(f1_score(y, pred, average="macro"), 4),
                     "accuracy": round(accuracy_score(y, pred), 4),
                     "fold_macro_f1_sd": round(float(np.std(per_fold, ddof=1)), 4)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(paths.REPORTS / "job_classifier_c_check.csv", index=False)


if __name__ == "__main__":
    main()
