"""Train and evaluate the CV-job fit model: logistic regression (D11, D13, D15, D16).

Target (D11): Good Fit (1) vs Potential/No Fit (0). Extra: all 3 classes.

Validation (D16), three grouped schemes:
- "cv-grouped": 5-fold GroupKFold by CV. Test CVs are never seen in training.
- "job-grouped": 5-fold GroupKFold by job. Test jobs are never seen in training.
- "cv+job disjoint": CVs AND jobs are each split into 5 folds; fold k tests
  on pairs whose CV and job are BOTH in fold k and trains only on pairs whose
  CV and job are BOTH outside it. This is the "new person, new job" case.
The TF-IDF used for text_similarity is re-fitted on training texts in every fold.

Metrics: PR-AUC (average precision; the positive class is 25% of pairs, so
this is more honest than accuracy), ROC-AUC, F1 at the threshold chosen on
the training fold, Brier score, calibration curve.
Baseline: rank pairs by skill_coverage alone.
Shortcut check: in this dataset the job alone explains ~40% of the label
variance (some jobs are labelled Good Fit far more often). A model that
memorises the job (job-text TF-IDF) looks strong on cv-grouped folds but
collapses on job-grouped folds, which is why the report quotes the grouped
schemes and keeps the 7 interpretable features.
Feature pruning (D13): drop-one-feature ablation on PR-AUC over all 9
candidates; skill_coverage and education_shortfall were pruned (see
fit_features.MODEL_FEATURES).
From-scratch check (D15): the NumPy logistic regression must give the same
coefficients and predictions as scikit-learn.

Run:  .venv/Scripts/python scripts/train_fit_model.py
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fitcheck import paths, viz
from fitcheck.fit_features import FEATURES as ALL_FEATURES, MODEL_FEATURES as FEATURES, PairFeaturizer
from fitcheck.logreg_scratch import ScratchLogisticRegression

N_FOLDS = 5
C_GRID = (0.01, 0.1, 1.0, 10.0)


def folds(pairs: pd.DataFrame, scheme: str):
    if scheme in ("cv-grouped", "job-grouped"):
        yield from GroupKFold(N_FOLDS).split(pairs, groups=pairs[scheme.split("-")[0] + "_id"])
        return
    rng = np.random.default_rng(0)
    cv_f = dict(zip(pairs["cv_id"].unique(), rng.integers(0, N_FOLDS, pairs["cv_id"].nunique())))
    job_f = dict(zip(pairs["job_id"].unique(), rng.integers(0, N_FOLDS, pairs["job_id"].nunique())))
    a, b = pairs["cv_id"].map(cv_f).to_numpy(), pairs["job_id"].map(job_f).to_numpy()
    for k in range(N_FOLDS):
        yield np.where((a != k) & (b != k))[0], np.where((a == k) & (b == k))[0]


def text_similarity(featurizer: PairFeaturizer, pairs: pd.DataFrame, tr, te) -> np.ndarray:
    """Re-fit TF-IDF on the training fold's texts, then score the test pairs."""
    train = pairs.iloc[tr]
    featurizer.fit_text(pd.concat([train.drop_duplicates("cv_id")["cv_text"],
                                   train.drop_duplicates("job_id")["job_text"]]).tolist())
    te_pairs = pairs.iloc[te]
    a = featurizer.tfidf.transform(te_pairs["cv_text"])
    b = featurizer.tfidf.transform(te_pairs["job_text"])
    return np.asarray(a.multiply(b).sum(axis=1)).ravel()


def model(C: float):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def best_threshold(y, p) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.argmax(f1[:-1])])


def cross_validate(X: pd.DataFrame, y: np.ndarray, pairs, featurizer, scheme, C, cols=FEATURES):
    """Out-of-fold probabilities and hard predictions for one scheme."""
    oof_p = np.full(len(y), np.nan)
    oof_pred = np.full(len(y), -1)
    for tr, te in folds(pairs, scheme):
        Xf = X.copy()
        # text_similarity for TRAIN rows uses the train-fitted TF-IDF too.
        Xf.iloc[te, Xf.columns.get_loc("text_similarity")] = text_similarity(featurizer, pairs, tr, te)
        Xf.iloc[tr, Xf.columns.get_loc("text_similarity")] = text_similarity(featurizer, pairs, tr, tr)
        m = model(C).fit(Xf.iloc[tr][cols], y[tr])
        thr = best_threshold(y[tr], m.predict_proba(Xf.iloc[tr][cols])[:, 1])
        oof_p[te] = m.predict_proba(Xf.iloc[te][cols])[:, 1]
        oof_pred[te] = (oof_p[te] >= thr).astype(int)
    mask = ~np.isnan(oof_p)
    return oof_p, oof_pred, mask


def scores(y, p, pred) -> dict:
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "f1": float(f1_score(y, pred)), "brier": float(brier_score_loss(y, p)),
            "positive_rate": float(y.mean()), "n": int(len(y))}


def plot_calibration(y, p, path) -> None:
    frac, mean_p = calibration_curve(y, p, n_bins=10, strategy="quantile")
    viz.apply_style()
    fig, ax = viz.plt.subplots(figsize=(4.8, 4.6))
    ax.plot([0, 1], [0, 1], color=viz.AXIS, lw=1, ls="--")
    ax.annotate("perfect calibration", (0.62, 0.55), color=viz.INK_2, fontsize=8, rotation=40)
    ax.plot(mean_p, frac, color=viz.SERIES[0], marker="o", markersize=5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("predicted P(Good Fit)")
    ax.set_ylabel("actual share of Good Fit")
    ax.set_title("Fit model calibration (out-of-fold)")
    viz.save(fig, path)


def plot_pr(y, p_model, p_base, path) -> None:
    viz.apply_style()
    fig, ax = viz.plt.subplots(figsize=(5.6, 4.6))
    for i, (name, p) in enumerate([("logistic regression", p_model), ("skill coverage only", p_base)]):
        prec, rec, _ = precision_recall_curve(y, p)
        ax.plot(rec, prec, color=viz.SERIES[i], label=f"{name} (AP {average_precision_score(y, p):.2f})")
    ax.axhline(y.mean(), color=viz.AXIS, lw=1, ls="--")
    ax.annotate(f"random ({y.mean():.0%})", (0.02, y.mean() + 0.02), color=viz.INK_2, fontsize=8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall"); ax.set_ylabel("precision")
    ax.set_title("Precision-recall, CV-grouped folds")
    ax.legend(loc="upper right")
    viz.save(fig, path)


def plot_coefficients(coef: pd.Series, path) -> None:
    viz.apply_style()
    c = coef.sort_values()
    fig, ax = viz.plt.subplots(figsize=(6.4, 3.6))
    ax.barh(c.index, c.values, color=[viz.SERIES[0] if v > 0 else viz.SERIES[1] for v in c.values], height=0.6)
    ax.axvline(0, color=viz.INK_2, lw=0.8)
    for i, v in enumerate(c.values):
        ax.annotate(f"{v:+.2f}", (v, i), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                    ha="left" if v >= 0 else "right", va="center", fontsize=8, color=viz.INK)
    ax.set_xlabel("coefficient on standardised feature (log-odds per 1 SD)")
    ax.set_title("What drives P(Good Fit)")
    ax.grid(axis="y", visible=False)
    viz.save(fig, path)


def main() -> None:
    pairs = pd.read_parquet(paths.PROCESSED / "fit_pairs.parquet").reset_index(drop=True)
    featurizer = PairFeaturizer(joblib.load(paths.MODELS / "job_classifier.joblib"),
                                joblib.load(paths.MODELS / "career_map.joblib"))
    featurizer.fit_text(pd.concat([pairs.drop_duplicates("cv_id")["cv_text"],
                                   pairs.drop_duplicates("job_id")["job_text"]]).tolist())
    print("Computing pair features ...")
    X = featurizer.transform(pairs)
    y = pairs["label_binary"].to_numpy()
    print(X.groupby(y).mean().T.round(3))

    print("1. Tuning C (cv-grouped) ...")
    tuning = {}
    for C in C_GRID:
        p, pred, m = cross_validate(X, y, pairs, featurizer, "cv-grouped", C)
        tuning[C] = average_precision_score(y[m], p[m])
        print(f"   C={C}: PR-AUC {tuning[C]:.3f}")
    C = max(tuning, key=tuning.get)

    print("2. Evaluation ...")
    results, oof = {}, {}
    for scheme in ("cv-grouped", "job-grouped", "cv+job disjoint"):
        p, pred, m = cross_validate(X, y, pairs, featurizer, scheme, C)
        oof[scheme] = (p, m)
        results[scheme] = scores(y[m], p[m], pred[m])
        base_p = X["skill_coverage"].to_numpy()[m]
        results[scheme]["baseline_skill_coverage_pr_auc"] = float(average_precision_score(y[m], base_p))
        results[scheme]["baseline_skill_coverage_roc_auc"] = float(roc_auc_score(y[m], base_p))
        print(f"   {scheme}: {results[scheme]}")

    print("2b. Shortcut check: job text alone ...")
    job_tfidf = TfidfVectorizer(min_df=3, sublinear_tf=True).fit_transform(pairs["job_text"])
    jm = pairs.groupby("job_id")["label_binary"].transform("mean")
    shortcut = {"label_variance_explained_by_job_id": float(1 - (y - jm).var() / y.var())}
    for scheme in ("cv-grouped", "job-grouped"):
        g = pairs[scheme.split("-")[0] + "_id"]
        pj = cross_val_predict(LogisticRegression(max_iter=3000), job_tfidf, y, groups=g,
                               cv=GroupKFold(N_FOLDS), method="predict_proba")[:, 1]
        shortcut[f"job_text_only_roc_auc_{scheme}"] = float(roc_auc_score(y, pj))
    print("  ", shortcut)

    print("3. Drop-one-feature ablation (cv-grouped PR-AUC) ...")
    # Run on ALL 9 candidate features, to show the evidence for pruning.
    p_all, _, m_all = cross_validate(X, y, pairs, featurizer, "cv-grouped", C, ALL_FEATURES)
    full = average_precision_score(y[m_all], p_all[m_all])
    ablation = {}
    for f in ALL_FEATURES:
        cols = [c for c in ALL_FEATURES if c != f]
        p, _, m = cross_validate(X, y, pairs, featurizer, "cv-grouped", C, cols)
        ablation[f] = float(full - average_precision_score(y[m], p[m]))
        print(f"   without {f}: PR-AUC drops by {ablation[f]:+.4f}")

    print("4. Final model + from-scratch check ...")
    final = model(C).fit(X[FEATURES], y)
    Xs = final.named_steps["standardscaler"].transform(X[FEATURES])
    scratch = ScratchLogisticRegression(C=C).fit(Xs, y)
    sk = final.named_steps["logisticregression"]
    scratch_check = {
        "max_coef_difference": float(np.abs(scratch.coef_ - sk.coef_[0]).max()),
        "intercept_difference": float(abs(scratch.intercept_ - sk.intercept_[0])),
        "max_probability_difference": float(np.abs(scratch.predict_proba(Xs)[:, 1] - final.predict_proba(X[FEATURES])[:, 1]).max()),
        "iterations": int(scratch.n_iter_),
    }
    print("  ", scratch_check)
    threshold = best_threshold(y, final.predict_proba(X[FEATURES])[:, 1])
    coef = pd.Series(sk.coef_[0], index=FEATURES)

    print("5. Extra: 3-class (No / Potential / Good) ...")
    y3 = pairs["label"].map({"No Fit": 0, "Potential Fit": 1, "Good Fit": 2}).to_numpy()
    pred3 = np.empty(len(y3), dtype=int)
    for tr, te in folds(pairs, "cv-grouped"):
        Xf = X.copy()
        Xf.iloc[te, Xf.columns.get_loc("text_similarity")] = text_similarity(featurizer, pairs, tr, te)
        Xf.iloc[tr, Xf.columns.get_loc("text_similarity")] = text_similarity(featurizer, pairs, tr, tr)
        m3 = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(Xf.iloc[tr][FEATURES], y3[tr])
        pred3[te] = m3.predict(Xf.iloc[te][FEATURES])
    three_class = {"macro_f1": float(f1_score(y3, pred3, average="macro")),
                   "accuracy": float((pred3 == y3).mean()), "majority_baseline_accuracy": float((y3 == 0).mean())}
    print("  ", three_class)

    # Save. The featurizer's TF-IDF is fitted on all fit-pair texts for the app.
    bundle = {"model": final, "features": FEATURES, "threshold": threshold, "C": C,
              # 1st-99th percentile of the training pairs: the app clips to this range.
              "feature_min": X[FEATURES].quantile(0.01).to_dict(),
              "feature_max": X[FEATURES].quantile(0.99).to_dict()}
    joblib.dump(bundle, paths.MODELS / "fit_model.joblib")
    joblib.dump(featurizer.tfidf, paths.MODELS / "fit_tfidf.joblib")
    X.assign(label_binary=y, label=pairs["label"], cv_id=pairs["cv_id"], job_id=pairs["job_id"]).to_parquet(
        paths.PROCESSED / "fit_features.parquet", index=False)

    p, m = oof["cv-grouped"]
    plot_calibration(y[m], p[m], paths.FIGURES / "fit_model_calibration.png")
    plot_pr(y[m], p[m], X["skill_coverage"].to_numpy()[m], paths.FIGURES / "fit_model_pr_curve.png")
    plot_coefficients(coef, paths.FIGURES / "fit_model_coefficients.png")

    metrics = {"C_grid_pr_auc": {str(k): v for k, v in tuning.items()}, "C": C, "threshold": threshold,
               "evaluation": results, "shortcut_check": shortcut, "ablation_pr_auc_drop": ablation,
               "coefficients": coef.round(4).to_dict(), "intercept": float(sk.intercept_[0]),
               "scratch_vs_sklearn": scratch_check, "three_class": three_class}
    (paths.REPORTS / "fit_model_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
