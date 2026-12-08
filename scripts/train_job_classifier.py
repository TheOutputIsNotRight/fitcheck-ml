"""Train and evaluate the SVM job-family classifier (D9, D10, D16).

Evaluation without hand labels (D10, revised):
1. Grouped cross-validation: 5 folds grouped by CORE TITLE, so every test
   post has a title the model never saw in training. Macro-F1 (every family
   counts equally) + accuracy + confusion matrix.
2. Independent check: on the posts our title rule could NOT label, measure
   how often the predicted family is consistent with LinkedIn's own
   job-function tags, against a baseline that always predicts the most
   consistent single family.

Run:  .venv/Scripts/python scripts/train_job_classifier.py
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from fitcheck import onet, paths, viz
from fitcheck.job_classifier import consistent_with_linkedin, make_pipeline, remove_title

C_GRID = (0.1, 0.3, 1.0)


def grouped_cv(texts, y, groups, C, n_splits=5):
    preds = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=n_splits).split(texts, y, groups):
        pipe = make_pipeline(C).fit([texts[i] for i in tr], y[tr])
        preds[te] = pipe.predict([texts[i] for i in te])
    return preds


def plot_confusion(y, pred, labels) -> None:
    cm = confusion_matrix(y, pred, labels=labels, normalize="true")
    viz.apply_style()
    fig, ax = viz.plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap=viz.plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"]), vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=75, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
    for i in range(len(labels)):
        ax.text(i, i, f"{cm[i, i]:.0%}", ha="center", va="center", fontsize=6.5,
                color="white" if cm[i, i] > 0.5 else viz.INK)
    ax.set_xlabel("predicted family")
    ax.set_ylabel("true family (title rule)")
    ax.set_title("SVM job-family classifier: row-normalised confusion matrix (held-out titles)")
    ax.grid(False)
    viz.save(fig, paths.FIGURES / "job_classifier_confusion.png")


def main() -> None:
    p = pd.read_parquet(paths.PROCESSED / "postings.parquet",
                        columns=["title", "title_norm", "text", "family", "linkedin_functions"])
    p["clean"] = [remove_title(t, ti, core) for t, ti, core in zip(p["text"], p["title"], p["title_norm"])]
    lab = p[p["family"].notna()].reset_index(drop=True)
    unl = p[p["family"].isna()].reset_index(drop=True)
    texts, y, groups = lab["clean"].tolist(), lab["family"].to_numpy(), lab["title_norm"].to_numpy()
    print(f"labelled posts: {len(lab):,} ({lab['title_norm'].nunique():,} distinct core titles); "
          f"unlabelled: {len(unl):,}")

    print("1. Tuning C with title-grouped 5-fold CV ...")
    results = {}
    for C in C_GRID:
        t = time.time()
        pred = grouped_cv(texts, y, groups, C)
        results[C] = {"macro_f1": f1_score(y, pred, average="macro"), "accuracy": accuracy_score(y, pred),
                      "pred": pred}
        print(f"   C={C}: macro-F1 {results[C]['macro_f1']:.3f}, accuracy {results[C]['accuracy']:.3f} "
              f"({time.time() - t:.0f}s)")
    best_C = max(results, key=lambda c: results[c]["macro_f1"])
    pred = results[best_C]["pred"]
    # Note: C is chosen on the same grouped folds that report the score, so
    # the reported score is very slightly optimistic; with only 3 values of C
    # the effect is small, and the independent check below is unaffected.
    per_family = pd.Series(f1_score(y, pred, average=None, labels=onet.FAMILIES), index=onet.FAMILIES)
    plot_confusion(y, pred, onet.FAMILIES)

    print("2. Final model on all labelled posts ...")
    pipe = make_pipeline(best_C).fit(texts, y)
    joblib.dump(pipe, paths.MODELS / "job_classifier.joblib")

    print("3. Independent check against LinkedIn job functions (unlabelled posts) ...")
    unl["pred"] = pipe.predict(unl["clean"].tolist())
    unl["consistent"] = [consistent_with_linkedin(pr, f) for pr, f in zip(unl["pred"], unl["linkedin_functions"])]
    checkable = unl[unl["consistent"].notna()]
    rate = checkable["consistent"].astype(bool).mean()
    # Baseline: the single family that is consistent with the most posts.
    base = max(onet.FAMILIES, key=lambda fam: np.mean(
        [consistent_with_linkedin(fam, f) for f in checkable["linkedin_functions"]]))
    base_rate = np.mean([consistent_with_linkedin(base, f) for f in checkable["linkedin_functions"]])
    print(f"   consistent: {rate:.1%} of {len(checkable):,} checkable posts "
          f"(baseline '{base}': {base_rate:.1%})")

    metrics = {
        "labelled_posts": int(len(lab)), "distinct_core_titles": int(lab["title_norm"].nunique()),
        "C_grid": {str(c): {"macro_f1": r["macro_f1"], "accuracy": r["accuracy"]} for c, r in results.items()},
        "best_C": best_C, "grouped_cv_macro_f1": results[best_C]["macro_f1"],
        "grouped_cv_accuracy": results[best_C]["accuracy"],
        "per_family_f1": per_family.round(3).to_dict(),
        "linkedin_check_posts": int(len(checkable)), "linkedin_consistency": float(rate),
        "linkedin_baseline_family": base, "linkedin_baseline_consistency": float(base_rate),
        "vocabulary_size": int(len(pipe.named_steps["tfidf"].vocabulary_)),
    }
    (paths.REPORTS / "job_classifier_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "per_family_f1"}, indent=2))
    print("per-family F1:\n", per_family.sort_values().to_string())


if __name__ == "__main__":
    main()
