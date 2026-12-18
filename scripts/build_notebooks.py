"""Generate and execute the explainer notebooks (D28).

The notebooks are written here as cell lists so they stay in sync with the
code: rerun this script after changing a model and every notebook is rebuilt
and re-executed against the current saved models and reports. They never
retrain the slow models; they load what the training scripts saved.

Run:  .venv/Scripts/python scripts/build_notebooks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

SETUP = """\
import json, warnings
import numpy as np, pandas as pd, joblib
import matplotlib.pyplot as plt
from IPython.display import Image, display
from fitcheck import paths, viz
%matplotlib inline
import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")
viz.apply_style()
pd.set_option("display.max_colwidth", 80)
def metrics(name): return json.loads((paths.REPORTS / f"{name}_metrics.json").read_text())"""

NOTEBOOKS: dict[str, list[tuple[str, str]]] = {}

# --------------------------------------------------------------------------
NOTEBOOKS["01_data_and_skills"] = [
    ("md", """# 1. Data, skill extraction and profile rules

FitCheck uses three public datasets:

| dataset | what it gives us | size |
|---|---|---|
| **O\\*NET 31.0** (US Dept. of Labor, CC BY 4.0) | importance ratings (1-5) of 35 skills and 33 knowledge areas for every occupation, plus job titles and software skills | 910 occupations |
| **LinkedIn job postings 2023-24** (Kaggle) | real job ads with text, title and LinkedIn's own job-function tags | 123,849 posts (110,989 after de-duplication) |
| **Resume-job fit pairs** (Hugging Face) | CV + job description pairs labelled No / Potential / Good Fit | 8,000 pairs, 643 CVs, 351 jobs |

`scripts/download_data.py` downloads them and `scripts/build_dataset.py` turns them into the
tables in `data/processed/`. This notebook shows the main building blocks."""),
    ("code", SETUP),
    ("code", """occ = pd.read_parquet(paths.PROCESSED / "occupations.parquet")
posts = pd.read_parquet(paths.PROCESSED / "postings.parquet", columns=["title", "title_norm", "family", "skills", "seniority"])
pairs = pd.read_parquet(paths.PROCESSED / "fit_pairs.parquet")
print(f"occupations {occ.shape}, postings {posts.shape}, fit pairs {pairs.shape}")
occ[["code", "title", "family", "S: Programming", "K: Computers and Electronics", "K: Medicine and Dentistry"]].sample(6, random_state=3)"""),
    ("md", """## 1.1 Skill extraction (dictionary matching)

A CV or job post is free text. We turn it into a **set of canonical skills** with a curated
dictionary (`skill_vocabulary.py`, ~264 skills with aliases) extended with O\\*NET "hot technologies"
(370 skills in total).

How it works (`skills.SkillMatcher.extract`):
1. Clean and tokenise the text (`text.tokenize`): lower-case, keep symbols such as `c++`, `c#`, `node.js`.
2. Slide over the tokens and try the **longest alias first** (so "machine learning engineer" matches
   "Machine learning", not just "learning").
3. Map each alias to its canonical name ("ML", "machine-learning" -> "Machine learning").
4. Ambiguous words (R, C, Go, Swift, Excel, Spring...) only count when written the way the skill is
   written, e.g. `Go` with a capital G next to other languages, never the verb "go".

Why a dictionary and not a learned model: it is transparent (every match can be shown as evidence),
needs no labelled data, and its errors are easy to fix by editing a list."""),
    ("code", """from fitcheck.skills import get_matcher
m = get_matcher()
text = "Built REST APIs in Python (FastAPI) and Go; deployed with Docker on AWS. Strong communication. Let's go!"
print(sorted(m.extract(text)))
for skill, alias in m.extract(text, with_evidence=True).items():
    print(f"  {skill:22s} <- matched text: {alias!r}   soft skill: {m.is_soft(skill)}")"""),
    ("code", """print(m.extract("Let's go to the office."), m.extract("Languages: Python, Go, Rust"))"""),
    ("md", """`Go` counts in a list of technologies but the verb "go" is ignored.


## 1.2 Profile rules: experience, education, seniority

Simple, testable rules (`profile.py`) read the facts the fit model compares:

* **CV experience** = span of the date ranges in the CV ("2019 - present"), falling back to "N years".
* **Job experience** = the smallest "N+ years ... experience" requirement (the minimum asked).
* **Education** on a 0-5 scale (0 unknown, 1 high school, 2 associate/certificate,
  3 bachelor's, 4 master's, 5 doctorate).
  CVs take the highest level mentioned; jobs take the lowest acceptable level.
* **Seniority** 0-4 (intern, entry/junior, mid, senior/lead, manager/director) from the title, else from years."""),
    ("code", """from fitcheck import profile as prof
cv = "Data Analyst, Acme (Jan 2019 - present). Intern, Beta (2018). M.Sc. in Statistics; B.Sc. in Mathematics."
job = "Senior Data Scientist. 5+ years of experience required (3+ years with a PhD). Bachelor's degree or higher."
print("CV  years:", prof.cv_experience_years(cv, current_year=2026), "| education:", prof.cv_education(cv))
print("Job years:", prof.job_experience_years(job), "| education:", prof.job_education(job),
      "| seniority:", prof.job_seniority("Senior Data Scientist", job))"""),
    ("md", """## 1.3 Labelling job posts with job families (no hand labels)

To train the job-family classifier we need posts with a known family. Instead of labelling by hand,
a post gets a label only when its **core title** (title without seniority words or "- Remote" style
suffixes) exactly matches an O\\*NET job title, and at least 2/3 of the occupations with that title
belong to one family. This labels 37% of posts; the rest are used for the independent LinkedIn check
in notebook 3."""),
    ("code", """print(f"labelled posts: {posts['family'].notna().mean():.1%}")
posts.loc[posts.family.notna(), ["title", "title_norm", "family"]].sample(8, random_state=0)"""),
    ("code", """fam = posts["family"].value_counts()
fig, ax = plt.subplots(figsize=(7, 6))
ax.barh(fam.index[::-1], fam.values[::-1], color=viz.SERIES[0], height=0.65)
ax.set_xlabel("labelled posts"); ax.set_title("Labelled LinkedIn posts per job family")
ax.grid(axis="y", visible=False); plt.show()"""),
    ("md", """The classes are imbalanced (Healthcare and Software have thousands of posts, Farming very few), so
the classifier uses `class_weight="balanced"` and is scored with **macro-F1**, which counts every family equally.

## 1.4 The fit pairs"""),
    ("code", """print(pairs["label"].value_counts(normalize=True).round(3))
print("pairs per CV:", pairs.groupby("cv_id").size().median(), "| pairs per job:", pairs.groupby("job_id").size().median())
pairs[["cv_skills", "job_skills", "cv_exp_years", "job_exp_years", "cv_edu_level", "job_edu_level", "label"]].head(4)"""),
    ("md", """Each CV and each job appears in many pairs, so a random train/test split would put the same CV (or
job) on both sides and overstate accuracy. Notebook 4 therefore uses **grouped** splits."""),
]

# --------------------------------------------------------------------------
NOTEBOOKS["02_career_map"] = [
    ("md", """# 2. Career map: Gaussian Mixture Model (unsupervised) with a K-means baseline

**Question:** which groups of occupations need similar skills, and where does a user sit among them?

**Why unsupervised:** there is no "correct" grouping of careers to learn from. O\\*NET's official
families are an administrative classification by *type of work performed* (the first two digits of the
occupation code). They are not built from the skill ratings, so jobs in one family can need quite
different skills and jobs in different families can need similar ones. We want groups that come from
the skill ratings themselves, so we cluster. The official families are only used afterwards, as an
outside reference to compare with (ARI in 2.3), never for training.

**Data:** 910 occupations x 68 ratings (35 skills + 33 knowledge areas, importance 1-5)."""),
    ("code", SETUP),
    ("code", """cm = joblib.load(paths.MODELS / "career_map.joblib")
occ = pd.read_parquet(paths.PROCESSED / "occupations.parquet")
X = occ[cm.features].to_numpy()
print(X.shape); print(cm.features[:5], "...")"""),
    ("md", """## 2.1 Pipeline: standardise -> PCA -> GMM

1. **StandardScaler**: every rating gets mean 0 and standard deviation 1, so no rating dominates
   because of its scale.
2. **PCA to 16 dimensions**: the 68 ratings are strongly correlated (e.g. *Repairing* and *Equipment
   Maintenance*). PCA rotates the data onto uncorrelated directions ordered by variance; the first 16
   keep ~86% of the information. A full-covariance GMM in 68-D would need 68x69/2 = 2,346 numbers per
   covariance matrix, far too many for 910 points.
3. **GaussianMixture**: assumes the data come from K Gaussian "blobs". EM alternates
   *E-step* (for each occupation, the probability it belongs to each blob) and *M-step* (re-estimate each
   blob's mean, covariance and weight from those probabilities) until the likelihood stops improving."""),
    ("code", """ratio = np.cumsum(cm.pca.explained_variance_ratio_)
from sklearn.decomposition import PCA
full = np.cumsum(PCA().fit(cm.scaler.transform(X)).explained_variance_ratio_)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(range(1, 69), full, color=viz.SERIES[0])
ax.axvline(16, color=viz.AXIS, ls="--", lw=1); ax.annotate(f"16 components keep {full[15]:.0%}", (16, full[15]), xytext=(6, -14), textcoords="offset points", color=viz.INK_2)
ax.set_xlabel("number of PCA components"); ax.set_ylabel("variance kept"); ax.set_title("PCA: cumulative variance"); plt.show()"""),
    ("md", """## 2.2 Choosing K and the covariance type with BIC

**BIC = -2 log-likelihood + (number of parameters) x log(n)**. Lower is better. The first term rewards
fitting the data; the second penalises extra parameters, so BIC stops K from growing forever.

We tried 4 covariance types x K = 2..40 x 3 random seeds:
* `full`: every cluster has its own full covariance (most flexible, most parameters)
* `tied`: all clusters share one full covariance (same shape, different centres)
* `diag` / `spherical`: axis-aligned / round clusters

**Rule for K:** the smallest K whose mean BIC is within one seed standard deviation of the minimum.
Differences smaller than the seed-to-seed noise are not real evidence for more clusters."""),
    ("code", """display(Image(paths.FIGURES / "career_map_bic.png"))
bic = pd.read_csv(paths.REPORTS / "career_map_bic.csv")
bic[bic["cov"] == "tied"].nsmallest(5, "bic_mean").round(3)"""),
    ("md", """`tied` wins clearly: one shared covariance is enough because careers differ mainly in *where* they
sit (their centre), not in the shape of their spread. `full` overfits fast as K grows (its BIC rises).
The chosen model is **tied, K = 21**, with seed stability (ARI between seeds) shown above.

## 2.3 GMM vs K-means

K-means is the special case of a GMM with *spherical, equal* clusters and *hard* assignments.
We fit both with K = 21 and compare:"""),
    ("code", """m = metrics("career_map")
pd.DataFrame({
    "GMM (tied)": [m["gmm_ari_vs_official_families"], m["gmm_silhouette"]],
    "K-means": [m["kmeans_ari_vs_official_families"], m["kmeans_silhouette"]],
}, index=["ARI vs official O*NET families", "silhouette (16-D)"]).round(3)"""),
    ("md", """* **ARI** (adjusted Rand index) measures agreement between two groupings: 0 = chance, 1 = identical.
  The GMM agrees more with the official families (0.39 vs 0.28) while still being a *different*,
  skill-based grouping (we do not want 1.0, or we could just use the official families).
* **Silhouette** is low for both (0.10 and 0.14; for K-means it never exceeds 0.25 at any K, see below): careers do not form
  well-separated islands; they blend into each other. That is exactly why a **soft** model is the right
  choice: a GMM gives each occupation (and each user) a *probability* for every family instead of
  forcing a single hard label."""),
    ("code", "display(Image(paths.FIGURES / \"career_map_kmeans_silhouette.png\"))"),
    ("code", """print(f"mean top-family probability: {m['mean_max_membership_prob']:.2f}; "
      f"occupations with < 80% membership: {m['share_occupations_below_80pct_membership']:.1%}")
mixed = cm.occupations.nsmallest(8, "cluster_prob")[["title", "cluster", "cluster_prob"]]
mixed["family"] = mixed["cluster"].map(cm.family_names); mixed.round(2)"""),
    ("md", """These "between two families" occupations are where soft membership matters: the app can say
*"you are 55% Software, 45% Quantitative Analysis"* instead of picking one.

## 2.4 Naming the families

Families were named by a person **after** reading each one's most typical occupations and highest
ratings (`reports/career_map_families.txt`, names in `career_map_names.py`)."""),
    ("code", """summary = (cm.occupations.groupby("cluster")
           .apply(lambda g: pd.Series({"name": cm.family_names[g.name], "size": len(g),
                                        "typical occupations": ", ".join(g.nlargest(3, "cluster_prob")["title"].str[:30])})))
summary"""),
    ("code", "display(Image(paths.FIGURES / \"career_map.png\"))"),
    ("md", """The map is drawn with **t-SNE**, which keeps occupations with similar profiles close together.
It is only for drawing: the GMM itself works in the 16-D PCA space. (Linear 2-D projections overlapped
the 21 families too much to read.)

## 2.5 Placing a user (CV + quiz, D7)

1. **From the CV:** every O\\*NET occupation lists the software/skills it uses. Each CV skill votes for
   the occupations that use it, weighted by how rare the skill is (`log(910 / #occupations using it)`,
   like IDF). The user's 68-rating profile is the weighted average of those occupations' profiles.
2. **From the quiz:** 12 questions ask the user to rate themselves 1-5 on the ratings that best separate
   the families (highest ANOVA F-statistic, skipping items correlated > 0.6 with one already chosen).
   Their answers overwrite the CV estimate for those 12 ratings.
3. The profile goes through the same scaler -> PCA -> GMM to get family probabilities."""),
    ("code", """print("quiz items:", cm.quiz_items)
skills = {"Python", "SQL", "Machine learning", "pandas", "Statistics"}
cv_only = cm.place_user(skills)["family_probs"].head(3)
quiz = {item: 1 for item in cm.quiz_items} | {"S: Programming": 5, "S: Mathematics": 5}
with_quiz = cm.place_user(skills, quiz)["family_probs"].head(3)
pd.concat([cv_only.rename("CV only"), with_quiz.rename("CV + quiz")], axis=1).fillna(0).round(2)"""),
    ("md", """## 2.6 Experiment: adding the 52 abilities (D6)

Adding O\\*NET's 52 *abilities* (e.g. "Finger Dexterity", "Night Vision") gives 120 features:"""),
    ("code", """print(f"ARI vs official families: skills+knowledge {m['gmm_ari_vs_official_families']:.3f}, "
      f"+ abilities {m['abilities_experiment_ari_vs_official']:.3f}")"""),
    ("md", """Abilities raise agreement with the official families a little, but they are **not used** in the final
model: abilities are physical/mental capacities that a CV almost never mentions and a 12-question quiz
cannot cover, so a user's 52 ability values would be guesses copied from the average occupation.
Skills and knowledge are what CVs and job posts actually talk about."""),
]

# --------------------------------------------------------------------------
NOTEBOOKS["03_job_classifier"] = [
    ("md", """# 3. Job-family classifier: linear SVM on TF-IDF (supervised)

**Question:** given the text of a job post (or a CV), which of the 25 job families is it?

**Why supervised:** here the categories are fixed in advance (O\\*NET's 22 rated major groups, with
Computer & Mathematical split into 4 tech families: 21 + 4 = 25) and we have labelled examples (posts whose title
matches an O\\*NET title), so we learn a mapping text -> family.

The predicted family is used in two places: as a feature of the fit model (*does the CV look like the
same kind of job as the post?*) and to group live posts in the app."""),
    ("code", SETUP),
    ("code", """from fitcheck.job_classifier import make_pipeline, remove_title
posts = pd.read_parquet(paths.PROCESSED / "postings.parquet", columns=["title", "title_norm", "text", "family", "linkedin_functions"])
lab = posts[posts.family.notna()]
row = lab[[t.lower() in x[:120].lower() for t, x in zip(lab.title, lab.text)]].iloc[3]
print("TITLE:", row.title); print("BEFORE:", row.text[:200]); print("AFTER: ", remove_title(row.text, row.title, row.title_norm)[:200])"""),
    ("md", """**The post's own title is removed from its text.** The labels come from the title, so if the title
stayed in, the model could just re-learn our title rule. Without it, it must learn from the *duties and
requirements* - which is also all it has when it reads a CV.

## 3.1 TF-IDF

Each post becomes a vector with one entry per word or word pair (unigrams + bigrams):

**tf-idf(term, post) = (1 + ln tf) x (ln((1 + N) / (1 + df)) + 1)**, then each vector is scaled to
length 1. (This is scikit-learn's smoothed form of the textbook tf x log(N / df).)

* `tf` = how often the term appears in this post (log-damped so 20 mentions are not 20x one mention)
* `df` = how many posts contain the term; common words ("experience", "team") get a small weight
* `min_df=3`, `max_df=0.5`, English stop words removed, 200,000 terms kept

## 3.2 Linear SVM

For each family (one-vs-rest) a linear SVM finds the hyperplane **w . x + b = 0** that separates
that family's posts from the rest with the **largest margin**, minimising

**||w||^2 / 2 + C x sum of squared hinge losses max(0, 1 - y (w . x + b))^2**

with y = +1 for the family and -1 for the rest. A post on the correct side and outside the margin
costs nothing. (Squared hinge is `LinearSVC`'s default; the classic SVM uses the unsquared hinge.)

`C` trades a wide margin (small C, more regularisation) against fitting every training post (large C).
The predicted family is the one with the largest score w . x + b. With 200k sparse features, classes
are close to linearly separable, which is why linear SVMs are a standard strong choice for text.

A small demo on 4 families:"""),
    ("code", """demo = lab[lab.family.isin(["Software & Web Development", "Healthcare Practitioners", "Sales", "Legal"])].sample(4000, random_state=0)
texts = [remove_title(t, ti, c) for t, ti, c in zip(demo.text, demo.title, demo.title_norm)]
pipe = make_pipeline(C=1.0).fit(texts, demo.family)
vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
for fam, w in zip(pipe.classes_, pipe.named_steps["svm"].coef_):
    print(f"{fam:28s} top terms: {', '.join(vocab[np.argsort(-w)[:8]])}")"""),
    ("md", """## 3.3 Honest evaluation without hand labels (D10)

1. **Title-grouped 5-fold CV**: all posts with the same core title go to the same fold, so every test
   post has a title the model never saw. (A random split would let "Registered Nurse" posts appear in
   both train and test, which is far easier.) C was tuned over {0.1, 0.3, 1.0}.
   The best value is the edge of that grid, so larger values were checked afterwards."""),
    ("code", """m = metrics("job_classifier")
print(f"labelled posts {m['labelled_posts']:,} with {m['distinct_core_titles']:,} distinct titles")
print(pd.DataFrame(m["C_grid"]).T.round(3))
print(f"\\nchosen C = {m['best_C']}: macro-F1 {m['grouped_cv_macro_f1']:.3f}, accuracy {m['grouped_cv_accuracy']:.3f}")
print("\\nfollow-up with larger C (scripts/check_svm_c.py): the score falls, so C = 1.0 is the peak")
print(pd.read_csv(paths.REPORTS / "job_classifier_c_check.csv").to_string(index=False))"""),
    ("code", """f1 = pd.Series(m["per_family_f1"]).sort_values()
fig, ax = plt.subplots(figsize=(7, 6.5))
ax.barh(f1.index, f1.values, color=viz.SERIES[0], height=0.65)
for i, v in enumerate(f1.values): ax.annotate(f"{v:.2f}", (v, i), xytext=(3, 0), textcoords="offset points", va="center", fontsize=8)
ax.set_xlim(0, 1); ax.set_xlabel("F1 on held-out titles"); ax.set_title("Per-family F1"); ax.grid(axis="y", visible=False); plt.show()"""),
    ("md", """Weak families are the ones whose posts are rare (Farming) or whose duties overlap other families
(Construction vs Installation & Repair; Personal Care vs Healthcare Support). The confusion matrix
shows where the errors go:"""),
    ("code", "display(Image(paths.FIGURES / \"job_classifier_confusion.png\"))"),
    ("md", """2. **Independent check on the posts our rule could NOT label.** LinkedIn tags each post with job
   functions ("Information Technology", "Sales", ...) chosen by the employer - an independent source we
   never trained on. We count a prediction as *consistent* if its family fits one of the post's
   functions (mapping in `job_classifier.LINKEDIN_TO_FAMILIES`), and compare with always predicting the
   single most consistent family."""),
    ("code", """print(f"checked posts: {m['linkedin_check_posts']:,}")
print(f"SVM consistent with LinkedIn: {m['linkedin_consistency']:.1%}")
print(f"baseline (always '{m['linkedin_baseline_family']}'): {m['linkedin_baseline_consistency']:.1%}")"""),
    ("md", """The classifier roughly doubles the baseline on posts with titles our rule could not handle, which
shows it generalises beyond the labelling rule. (The check is loose: LinkedIn functions are broad and
some posts have none, so it is a sanity check rather than an accuracy.)"""),
]

# --------------------------------------------------------------------------
NOTEBOOKS["04_fit_model"] = [
    ("md", """# 4. Fit model: logistic regression (supervised), plus a from-scratch version

**Question:** how likely is it that this CV is a *Good Fit* for this job?

**Why logistic regression:** the target is binary (Good Fit vs not, D11), we want a calibrated
**probability** to rank jobs, and we want to explain every prediction. A logistic regression's score is
a weighted sum of features, so each feature's contribution can be shown to the user.

**Model:** P(Good Fit | x) = sigmoid(w . z + b), where z are standardised features and
sigmoid(t) = 1 / (1 + e^-t). Training minimises the log-loss plus an L2 penalty ||w||^2 / (2C)."""),
    ("code", SETUP),
    ("code", """from fitcheck.fit_features import FEATURES, MODEL_FEATURES
F = pd.read_parquet(paths.PROCESSED / "fit_features.parquet")
y = F["label_binary"].to_numpy()
print("candidate features:", FEATURES); print("used by the model: ", MODEL_FEATURES)
F.groupby("label_binary")[FEATURES].mean().T.round(3).rename(columns={0: "not Good Fit", 1: "Good Fit"})"""),
    ("md", """## 4.1 The features (D13) and how the three models connect

| feature | source |
|---|---|
| text_similarity | TF-IDF cosine of CV and job text (TF-IDF re-fitted on the training fold only) |
| experience_shortfall / surplus | profile rules: years asked vs years shown, split into two one-sided parts |
| education_surplus | levels held beyond those asked |
| seniority_gap | job seniority minus CV seniority |
| **same_job_family** | **the SVM** classifies both CV and job; 1 if they get the same family |
| **career_family_overlap** | **the GMM**: each side's family mix = weighted average of the GMM memberships of the occupations that use its skills; overlap = sum of min(p_cv, p_job) |

(The family mix averages the *occupations'* memberships rather than running the GMM on one averaged
profile: GMM memberships are nearly all-or-nothing, so the averaged-profile version could jump between
families when a single skill was added. The smooth version scores the same and moves CVs towards a job
when they gain that job's skills in 94% of cases, against 86% before.)

So the unsupervised model (GMM) and the other supervised model (SVM) become inputs to this one -
cluster membership used as a feature, which is a standard reason to use clustering.

**Why split gaps in two (hinge features):** being *over*qualified lowers the Good-Fit rate much more
than a small shortfall does. One signed gap forces a single slope for both sides; it ended up
*rewarding* underqualified CVs (a student scored higher on senior jobs)."""),
    ("code", """gap = F["experience_shortfall"] - F["experience_surplus"]
rate = F.groupby(pd.cut(gap, [-11, -6, -3, -1, 0, 2, 11]), observed=True)["label_binary"].agg(["mean", "size"])
rate.index = ["6+ yrs over", "3-6 over", "1-3 over", "about equal", "1-2 short", "2+ short"]
rate.round(3)"""),
    ("md", """## 4.2 Grouped validation and the shortcut check (D16)

On average each CV appears in 12 pairs and each job in 23. We evaluate with three grouped schemes:
* **CV-grouped**: test CVs never seen in training
* **job-grouped**: test jobs never seen in training
* **CV+job disjoint**: both new (the real situation in the app: a new user and live posts)

**Metric: PR-AUC** (area under precision-recall). Only 25% of pairs are Good Fit, so accuracy is
misleading (always saying "not a fit" is 75% accurate); PR-AUC focuses on how well Good Fits are ranked
on top. A random ranking has PR-AUC = 0.25. ROC-AUC (0.5 = random) is also reported."""),
    ("code", """m = metrics("fit_model")
ev = pd.DataFrame(m["evaluation"]).T[["pr_auc", "roc_auc", "f1", "brier", "baseline_skill_coverage_pr_auc", "baseline_skill_coverage_roc_auc", "n"]]
ev.round(3)"""),
    ("code", """s = m["shortcut_check"]
print(f"share of label variance explained by the job alone: {s['label_variance_explained_by_job_id']:.0%}")
print(f"job-text-only model ROC-AUC: CV-grouped {s['job_text_only_roc_auc_cv-grouped']:.3f} -> job-grouped {s['job_text_only_roc_auc_job-grouped']:.3f}")"""),
    ("md", """**This is the key finding of the evaluation.** In this dataset some jobs are labelled Good Fit far
more often than others. A model that only reads the *job* text scores ROC-AUC 0.87 when the same jobs
appear in training and testing - it memorises which jobs are "easy" without looking at the CV at all.
On unseen jobs it collapses to 0.59. Our logistic regression is lower on the easy split but holds up on
unseen jobs (0.63), so it actually compares the CV with the job. The modest absolute numbers reflect
noisy labels; the honest comparison is against the baselines.

## 4.3 Feature pruning (drop-one ablation)"""),
    ("code", """ab = pd.Series(m["ablation_pr_auc_drop"]).sort_values()
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.barh(ab.index, ab.values, color=[viz.SERIES[0] if v > 0.001 else viz.MUTED for v in ab.values], height=0.6)
ax.axvline(0, color=viz.INK_2, lw=0.8); ax.set_xlabel("PR-AUC lost when the feature is removed")
ax.set_title("Drop-one-feature ablation (all 9 candidates)"); ax.grid(axis="y", visible=False); plt.show()"""),
    ("md", """`skill_coverage` and `education_shortfall` were removed: dropping them costs nothing, and with the
other features present their coefficients took the counter-intuitive sign (skill coverage overlaps
text similarity and career overlap, r ~ 0.47). A negative weight would make the app claim that learning a
missing skill *lowers* your fit. Skill coverage is still shown to the user as information.

## 4.4 What the model learned"""),
    ("code", """display(Image(paths.FIGURES / "fit_model_coefficients.png"))
print("intercept:", round(m["intercept"], 3), "| decision threshold (max F1 on training data):", round(m["threshold"], 3))"""),
    ("md", """Coefficients are per **one standard deviation** of each feature, so they are comparable. Being
overqualified by experience hurts most; wording overlap and being in the same job family help most.

## 4.5 Logistic regression from scratch (D15)

`logreg_scratch.ScratchLogisticRegression` implements the same objective with plain NumPy gradient
descent:

1. z = X w + b, p = sigmoid(z)
2. gradient: dL/dw = X^T (p - y) + w / C, dL/db = sum(p - y)
3. w <- w - lr * dL/dw / n, repeat until the gradient is ~0

The loss is convex (one minimum), so it must reach the same answer as scikit-learn's solver:"""),
    ("code", """from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from fitcheck.logreg_scratch import ScratchLogisticRegression
Z = StandardScaler().fit_transform(F[MODEL_FEATURES])
ours = ScratchLogisticRegression(C=m["C"]).fit(Z, y)
ref = LogisticRegression(C=m["C"], max_iter=5000).fit(Z, y)
print(pd.DataFrame({"from scratch": ours.coef_, "scikit-learn": ref.coef_[0]}, index=MODEL_FEATURES).round(4))
print("iterations:", ours.n_iter_, "| max probability difference:", np.abs(ours.predict_proba(Z)[:, 1] - ref.predict_proba(Z)[:, 1]).max())
fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(np.arange(len(ours.loss_history)) * 100, ours.loss_history, color=viz.SERIES[0])
ax.set_xlabel("iteration"); ax.set_ylabel("regularised log-loss"); ax.set_title("Gradient descent converges"); plt.show()"""),
    ("md", """## 4.6 Calibration and precision-recall

A probability of 0.3 should mean "about 30% of such pairs are Good Fits". The calibration curve
(out-of-fold predictions) stays close to the diagonal; predictions never go very high because the
features cannot separate the noisy labels perfectly, so the model is (correctly) cautious."""),
    ("code", "display(Image(paths.FIGURES / \"fit_model_calibration.png\")); display(Image(paths.FIGURES / \"fit_model_pr_curve.png\"))"),
    ("md", """## 4.7 Extra: three classes (No / Potential / Good Fit)"""),
    ("code", """t = m["three_class"]
print(f"macro-F1 {t['macro_f1']:.3f}, accuracy {t['accuracy']:.3f} vs majority baseline {t['majority_baseline_accuracy']:.3f}")"""),
    ("md", """A multinomial logistic regression barely beats always predicting "No Fit": "Potential" and "Good" are
not separable with these features. This supports the binary target chosen in D11.

## 4.8 The "why" breakdown used in the app

For one pair, log-odds = b + sum_j w_j z_j. Each term w_j z_j is that feature's push above (+) or below
(-) an average pair, and they add up exactly to the prediction:"""),
    ("code", """from fitcheck.matcher import FitCheck
fc = FitCheck.load()
cv = fc.parse_cv("CS student, B.Sc. in Computer Science 2027. Intern (June 2025 - September 2025). Python, SQL, React, Docker, Git, pandas.")
job = fc.parse_job("Junior Data Engineer", "Build pipelines in Python and SQL on AWS with Airflow and Spark. Bachelor's degree. 1+ years of experience.")
e = fc.explain(cv, job)
print(f"P(Good Fit) = {e['probability']:.2f}; missing skills: {e['missing_skills']}")
pd.DataFrame(e["contributions"])[["label", "value", "contribution"]].round(3)"""),
    ("code", """print(fc.what_if(cv, job, add_skills=["Apache Airflow", "Apache Spark"]))"""),
    ("md", """**Why does the score not move?** Before scoring, every input is clipped to the 1st-99th percentile of the
training pairs (`matcher._logit_parts`), because a logistic regression extrapolates in a straight line and a
very short CV could otherwise get an extreme score. This CV is so short and so close to the post that its
wording overlap and career overlap are already above those caps, so more skills cannot raise them:"""),
    ("code", """after = fc.with_changes(cv, add_skills=["Apache Airflow", "Apache Spark"])
cols = ["text_similarity", "career_family_overlap"]
pd.DataFrame({"before": fc.features(cv, [job]).iloc[0][cols], "after": fc.features(after, [job]).iloc[0][cols],
              "cap": pd.Series(fc.fit_model["feature_max"])[cols]}).round(3)"""),
    ("md", """With a longer post that the CV matches less closely, the same kind of change does raise the score:"""),
    ("code", """job2 = fc.parse_job("Machine Learning Engineer", "We are looking for an engineer to take models into production. You will work with "
    "data scientists and product managers, design features, train and evaluate models, and own services on our platform. "
    "You have 2+ years of experience, a bachelor's degree and strong Python. Experience with Kubernetes, MLflow, Terraform "
    "and Kafka is required. We offer flexible hours, a training budget and a friendly international team.")
cv2 = fc.parse_cv("Data analyst with a B.Sc. in Statistics. Analyst at a retail company (2023 - 2026): built weekly sales reports, "
    "cleaned customer data, ran surveys and presented the results to store managers. Skills: Python, SQL, Excel, Tableau.")
print(fc.what_if(cv2, job2, add_skills=["Kubernetes", "MLflow", "Terraform"]))"""),
]

# --------------------------------------------------------------------------
# The discussion notebook: the whole project in one place, for the defence.
NOTEBOOKS["00_project_walkthrough"] = [
    ("md", """# FitCheck: the whole project in one notebook

**Skill-Based Career Mapping and CV-to-Job Fit Prediction**

This is the notebook we use to present and discuss the project. It tells the story from start to end:
the problem, the data, the three models, how they connect, how we tested them, and a live demo.
The four numbered notebooks (01-04) go deeper into each part.

**How to run it:** open it with the project's environment (`.venv`) and choose *Run All*. It takes about a
minute. Nothing is retrained: the cells load the models and reports saved by the training scripts. The
small drawings marked **toy example** use made-up 2-D points to show how an algorithm works; every
other number comes from our real data.

| Part | What it shows |
|---|---|
| 1 | The problem, what FitCheck does, and how the project meets the requirements |
| 2 | The system diagram: data, three models, website |
| 3 | The data |
| 4 | Turning text into numbers (skills and TF-IDF) |
| 5 | Model 1: Gaussian mixture model career map, with K-means as the comparison |
| 6 | Model 2: linear support vector machine job-family classifier |
| 7 | Model 3: logistic regression fit score, plus our from-scratch version |
| 8 | Live demo: one CV through the whole system |
| 9 | Results summary, limits and next steps |
| 10 | Try it yourself |"""),
    ("code", SETUP + """
from matplotlib.patches import FancyBboxPatch, Ellipse
from fitcheck.matcher import FitCheck, FEATURE_LABELS
fc = FitCheck.load()                      # loads all three saved models
cm = fc.career_map
M = {name: metrics(name) for name in ["career_map", "job_classifier", "fit_model"]}
print("models loaded:", type(cm.gmm).__name__, "|", type(fc.job_classifier.named_steps["svm"]).__name__, "|",
      type(fc.fit_model["model"].named_steps["logisticregression"]).__name__)"""),

    # ------------------------------------------------------------------ 1
    ("md", """## 1. The problem and what FitCheck does

Students and job seekers have two questions:
1. **Where do I fit?** Which kinds of careers match the skills I already have?
2. **Should I apply?** How well does my CV fit this particular job, why, and what should I learn next?

FitCheck answers both. A user uploads a CV (and can answer a 12-question quiz). The website then:
* places them on a **career map** of 21 skill-based career families (model 1),
* sorts live job posts into **25 job families** (model 2),
* gives each post a **fit probability** with a breakdown of *why*, plus a what-if tool and a learning plan (model 3).

### How the project meets the course requirements

| Requirement | Where it is met |
|---|---|
| At least two of: linear regression, logistic regression, K-means, GMM, SVM | We use **four**: GMM (main clustering model), K-means (its baseline), linear SVM, logistic regression |
| Justify each choice (supervised or unsupervised, why this algorithm) | Parts 5, 6, 7 each start with *why* |
| Sample sizes, features and labels stated | Part 3 and the start of each model part |
| Hyperparameters chosen with evidence | GMM K and covariance by BIC; SVM C and logistic regression C by grouped cross-validation |
| Results analysed honestly against baselines | Part 7.3 (shortcut check) and part 9 |
| Working code | Package `src/fitcheck`, 37 tests, live website |"""),

    # ------------------------------------------------------------------ 2
    ("md", """## 2. The system at a glance

Three public datasets feed three models. Two of the models also feed the third: the logistic regression
uses the GMM's career families and the SVM's job families as features."""),
    ("code", """def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=color + "22", ec=color, lw=1.5))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=9.5, weight="semibold", color=viz.INK)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.5, color=viz.INK_2)

def arrow(ax, a, b, label=None, rad=0.0):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=viz.INK_2, lw=1.1,
                                                    connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))
    if label:
        ax.text((a[0] + b[0]) / 2 + 0.1, (a[1] + b[1]) / 2, label, fontsize=7, color=viz.INK_2, va="center")

fig, ax = plt.subplots(figsize=(11, 5.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 6.2); ax.axis("off")
D, Mo, A = viz.MUTED, viz.SERIES[0], viz.SERIES[2]
ax.text(0.2, 5.95, "DATA", fontsize=9, weight="semibold", color=viz.INK_2)
ax.text(4.0, 5.95, "MODELS", fontsize=9, weight="semibold", color=viz.INK_2)
ax.text(8.0, 5.95, "WEBSITE", fontsize=9, weight="semibold", color=viz.INK_2)
box(ax, 0.2, 4.4, 2.9, 1.1, "O*NET occupations", "910 jobs x 68 skill ratings", D)
box(ax, 0.2, 2.6, 2.9, 1.1, "CV-job fit pairs", "8,000 pairs, labelled", D)
box(ax, 0.2, 0.8, 2.9, 1.1, "LinkedIn job posts", "41,038 labelled of 110,989", D)
box(ax, 4.0, 4.4, 3.0, 1.1, "1. Gaussian mixture", "unsupervised, 21 families", Mo)
box(ax, 4.0, 2.6, 3.0, 1.1, "3. Logistic regression", "supervised, P(Good Fit)", Mo)
box(ax, 4.0, 0.8, 3.0, 1.1, "2. Linear SVM", "supervised, 25 job families", Mo)
box(ax, 8.0, 4.4, 2.8, 1.1, "Career map + quiz", "where do I fit?", A)
box(ax, 8.0, 2.6, 2.8, 1.1, "Fit score + why", "what-if, learning plan", A)
box(ax, 8.0, 0.8, 2.8, 1.1, "Job families", "group the live posts", A)
for y in (4.95, 3.15, 1.35):
    arrow(ax, (3.1, y), (4.0, y)); arrow(ax, (7.0, y), (8.0, y))
arrow(ax, (5.5, 4.4), (5.5, 3.7), "feature: career-family overlap")
arrow(ax, (5.5, 1.9), (5.5, 2.6), "feature: same job family")
ax.text(5.5, 0.3, "Skill extraction (dictionary of 370 skills) and TF-IDF turn every CV and post into numbers first",
        ha="center", fontsize=8, color=viz.INK_2, style="italic")
ax.set_title("FitCheck: data -> models -> website"); plt.show()"""),

    # ------------------------------------------------------------------ 3
    ("md", """## 3. The data

| Dataset | Used for | Size | Labels? |
|---|---|---|---|
| **O\\*NET 31.0** (US Department of Labor) | Career map (GMM) | 910 occupations x 68 ratings (35 skills + 33 knowledge areas, 1-5) | No labels used for training; official families only for comparison |
| **LinkedIn job postings 2023-24** (Kaggle) | Job-family classifier (SVM) | 123,849 posts, 110,989 after removing duplicates; 41,038 get a label | Label made automatically: the post title matches an O\\*NET title |
| **Resume-job fit pairs** (Hugging Face) | Fit model (logistic regression) | 8,000 pairs from 643 CVs and 351 jobs | No / Potential / Good Fit; we predict Good Fit vs not (25% Good Fit) |"""),
    ("code", """occ = pd.read_parquet(paths.PROCESSED / "occupations.parquet")
posts = pd.read_parquet(paths.PROCESSED / "postings.parquet", columns=["title", "text", "family"])
pairs = pd.read_parquet(paths.PROCESSED / "fit_pairs.parquet")
print(f"occupations: {len(occ)} | posts: {len(posts):,} ({posts.family.notna().sum():,} labelled) | fit pairs: {len(pairs):,}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [2.2, 1]})
fam = posts.family.value_counts().head(12)[::-1]
a1.barh(fam.index, fam.values, color=viz.SERIES[0], height=0.65); a1.grid(axis="y", visible=False)
a1.set_title("Labelled posts: the 12 largest of 25 job families"); a1.set_xlabel("posts")
lab = pairs.label.value_counts().reindex(["No Fit", "Potential Fit", "Good Fit"])
bars = a2.bar(lab.index, lab.values, color=[viz.MUTED, viz.MUTED, viz.SERIES[0]], width=0.6)
a2.bar_label(bars, [f"{v / len(pairs):.0%}" for v in lab.values], fontsize=8, color=viz.INK_2)
a2.set_title("Fit pair labels"); a2.grid(axis="x", visible=False); plt.tight_layout(); plt.show()"""),
    ("md", """Two things in these charts shape the whole project:
* The job families are **imbalanced**, so the SVM uses balanced class weights and is scored with
  **macro-F1** (every family counts equally).
* Only **25%** of pairs are Good Fit, so for the fit model accuracy is misleading (always saying "no" is
  75% accurate). We use **PR-AUC**, where random guessing scores 0.25."""),

    # ------------------------------------------------------------------ 4
    ("md", """## 4. Turning text into numbers

A model only understands numbers. We use two ways to turn a CV or a job post into numbers.

**Skill extraction:** a dictionary of 370 skills with their other spellings ("ML" -> Machine learning).
We look for the longest match first, and words that are also ordinary words (Go, R, Swift) only count when
they are written like a skill."""),
    ("code", """from fitcheck.skills import get_matcher
sm = get_matcher()
for text in ["Built REST APIs in Python (FastAPI) and Go; deployed with Docker on AWS.", "Let's go to the office."]:
    print(f"{text!r:75} -> {sorted(sm.extract(text))}")"""),
    ("md", """**TF-IDF (term frequency x inverse document frequency):** one number per word. A word scores high in
a text when it appears often there (term frequency) but is rare across all texts (inverse document
frequency). Common words such as "experience" get almost no weight. Below, three tiny texts:"""),
    ("code", """from sklearn.feature_extraction.text import TfidfVectorizer
docs = ["python developer building data pipelines", "registered nurse caring for patients", "python data analyst for patients data"]
tv = TfidfVectorizer().fit(docs)
pd.DataFrame(tv.transform(docs).toarray(), columns=tv.get_feature_names_out(), index=["text 1", "text 2", "text 3"]).round(2)"""),
    ("md", """"data" and "python" appear in two texts, so they get less weight than words found in only one. The SVM
reads TF-IDF vectors of job posts, and the fit model compares the TF-IDF vectors of a CV and a post
(cosine similarity = how much their words overlap)."""),

    # ------------------------------------------------------------------ 5
    ("md", """## 5. Model 1: career map with a Gaussian mixture model (GMM)

**Question:** which groups of occupations need similar skills, and where does a user sit among them?

**Why unsupervised:** there is no "correct" grouping of careers to learn from. The official O\\*NET families
group jobs by type of work, not by the skills they need. So we let the groups come from the 68 skill
ratings themselves, and use the official families only afterwards, for comparison.

**Why a GMM and not only K-means:** careers blend into each other. K-means gives each point exactly one
group (hard). A GMM gives each point a **probability for every group** (soft), so we can say
"60% Software, 40% Data analysis". K-means is our comparison model.

### 5.1 How it works (toy example)

A GMM assumes the data come from K overlapping bell-shaped clouds (Gaussians). It is trained with the
**EM algorithm**, repeated until nothing changes:
* **E-step:** for every point, compute the probability that each cloud produced it.
* **M-step:** move each cloud's centre, shape and size to fit the points, weighted by those probabilities.

Below: the same made-up points grouped by K-means (left) and by a GMM (right). In the GMM the pale points
are the uncertain ones between two clouds; K-means cannot express that."""),
    ("code", """from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
Xt, _ = make_blobs(400, centers=[[0, 0], [3, 1.2], [1.2, 3]], cluster_std=[0.8, 0.9, 0.7], random_state=4)
Xt = Xt @ np.array([[1.0, 0.35], [0.0, 0.8]])                      # stretch the clouds
km = KMeans(3, n_init=10, random_state=0).fit(Xt)
gm = GaussianMixture(3, covariance_type="tied", random_state=0).fit(Xt)
P = gm.predict_proba(Xt)
cols = np.array(viz.SERIES[:3])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
a1.scatter(*Xt.T, c=cols[km.labels_], s=12, edgecolors="white", linewidths=0.3)
a1.scatter(*km.cluster_centers_.T, marker="X", s=120, c=viz.INK); a1.set_title("K-means: one hard label per point")
a2.scatter(*Xt.T, c=cols[P.argmax(1)], s=12, alpha=np.clip((P.max(1) - 0.34) / 0.66, 0.12, 1), edgecolors="none")
vals, vecs = np.linalg.eigh(gm.covariances_)                     # tied: one shared shape
for mu in gm.means_:
    for n_sd in (1, 2):
        a2.add_patch(Ellipse(mu, *(2 * n_sd * np.sqrt(vals[::-1])), angle=np.degrees(np.arctan2(*vecs[:, 1][::-1])),
                             fill=False, ec=viz.INK_2, lw=0.8, ls="-" if n_sd == 1 else ":"))
a2.set_title("GMM: probabilities (pale = uncertain)")
for a in (a1, a2): a.set_xticks([]); a.set_yticks([])
fig.suptitle("Toy example (made-up 2-D points)", x=0.01, ha="left", fontsize=9, color=viz.INK_2); plt.show()
print(f"points the GMM is less than 80% sure about: {(P.max(1) < 0.8).mean():.0%}")"""),
    ("md", """### 5.2 Our real model

Steps: **standardise** the 68 ratings (mean 0, spread 1) -> **PCA** to 16 dimensions (keeps 86% of the
information and removes the strong overlap between ratings) -> **GMM**.

**Choosing K (number of families) and the covariance type with BIC (Bayesian information criterion):**
BIC = how badly the model fits + a penalty for every extra parameter. Lower is better. We tried 4
covariance types x K = 2 to 40 x 3 random starts, and took the smallest K within one standard deviation of
the best. Result: **tied covariance, K = 21** (all clouds share one shape: 492 parameters instead of 3,212
for full covariance, with only 910 occupations)."""),
    ("code", "display(Image(paths.FIGURES / \"career_map_bic.png\"))"),
    ("code", """c = M["career_map"]
pd.DataFrame({"GMM (tied, K=21)": [c["gmm_ari_vs_official_families"], c["gmm_silhouette"]],
              "K-means (K=21)": [c["kmeans_ari_vs_official_families"], c["kmeans_silhouette"]]},
             index=["ARI vs official O*NET families (0 = chance, 1 = same)", "silhouette (-1 to 1, higher = more separated)"]).round(3)"""),
    ("md", """* The GMM agrees more with the official families (ARI 0.39 vs 0.28) while still being its own,
  skill-based grouping.
* Both silhouettes are low: careers are not separate islands. This supports the soft GMM: 9.5% of
  occupations get less than 80% membership in their top family."""),
    ("code", "display(Image(paths.FIGURES / \"career_map.png\"))"),
    ("md", """The map is drawn with t-SNE, a method that keeps similar occupations close on a 2-D page. It is only
for drawing; the GMM itself works in the 16-D space."""),

    # ------------------------------------------------------------------ 6
    ("md", """## 6. Model 2: job-family classifier with a linear support vector machine (SVM)

**Question:** given the text of a job post (or a CV), which of 25 job families is it?

**Why supervised:** the 25 families are fixed in advance and we have labelled examples: posts whose title
matches an O\\*NET job title. The title is then **removed from the text**, so the model must learn from
the duties, not re-learn our title rule.

**Why a linear SVM:** text as TF-IDF has 200,000 dimensions, where classes are nearly separable by
straight lines (hyperplanes). A linear SVM finds the line with the **widest margin**, which generalises
well and trains in seconds. With 25 families it trains one SVM per family (one-vs-rest) and picks the
family with the highest score.

### 6.1 How it works (toy example)"""),
    ("code", """from sklearn.svm import SVC
Xs, ys = make_blobs(80, centers=[[0, 0], [3.2, 2.6]], cluster_std=0.75, random_state=1)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True, sharey=True)
for ax, C in zip(axes, [100, 0.05]):
    s = SVC(kernel="linear", C=C).fit(Xs, ys)
    w, b = s.coef_[0], s.intercept_[0]
    xx = np.linspace(Xs[:, 0].min() - 1, Xs[:, 0].max() + 1, 50)
    for off, ls in [(0, "-"), (1, "--"), (-1, "--")]:
        ax.plot(xx, -(w[0] * xx + b - off) / w[1], color=viz.INK_2, ls=ls, lw=1.2 if off == 0 else 0.9)
    ax.scatter(*Xs.T, c=np.array(viz.SERIES[:2])[ys], s=16, edgecolors="white", linewidths=0.3)
    ax.scatter(*s.support_vectors_.T, s=90, facecolors="none", edgecolors=viz.INK, linewidths=1)
    ax.set_ylim(Xs[:, 1].min() - 1, Xs[:, 1].max() + 1); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"C = {C}: margin width {2 / np.linalg.norm(w):.2f}, {len(s.support_vectors_)} support vectors")
fig.suptitle("Toy example: solid line = decision boundary, dashed = margin, circled = support vectors",
             x=0.01, ha="left", fontsize=9, color=viz.INK_2); plt.show()"""),
    ("md", """`C` sets the trade-off: a large C punishes every mistake (narrow margin, fits the training data
closely), a small C allows some points inside the margin for a wider, simpler boundary. We chose C with
cross-validation.

### 6.2 Our real model: results

Testing is **title-grouped 5-fold cross-validation**: all posts with the same title are in the same fold,
so every test post has a title the model never saw."""),
    ("code", """j = M["job_classifier"]
grid = {**{float(k): v["macro_f1"] for k, v in j["C_grid"].items()},
        **dict(zip(*pd.read_csv(paths.REPORTS / "job_classifier_c_check.csv")[["C", "macro_f1"]].T.values))}
grid = pd.Series(grid).sort_index()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1, 1.4]})
a1.plot(grid.index, grid.values, marker="o", color=viz.SERIES[0]); a1.set_xscale("log")
a1.annotate(f"C = 1.0 chosen ({grid[1.0]:.3f})", (1.0, grid[1.0]), xytext=(0, -34), textcoords="offset points", ha="center", fontsize=8, color=viz.INK_2)
a1.set_xlabel("C (log scale)"); a1.set_ylabel("macro-F1"); a1.set_title("Choosing C")
f1 = pd.Series(j["per_family_f1"]).sort_values()
show = pd.concat([f1.head(4), f1.tail(4)])
a2.barh(show.index, show.values, color=[viz.SERIES[1]] * 4 + [viz.SERIES[0]] * 4, height=0.6)
a2.set_xlim(0, 1); a2.grid(axis="y", visible=False); a2.set_title("Weakest 4 and strongest 4 families (F1)")
plt.tight_layout(); plt.show()
print(f"macro-F1 {j['grouped_cv_macro_f1']:.3f} | accuracy {j['grouped_cv_accuracy']:.3f} | "
      f"LinkedIn check on {j['linkedin_check_posts']:,} unlabelled posts: {j['linkedin_consistency']:.0%} "
      f"vs {j['linkedin_baseline_consistency']:.0%} for always guessing one family")"""),
    ("md", """The weak families are rare (Farming) or overlap with others (Construction vs Installation & Repair).
The **LinkedIn check** uses posts our rule could not label and the job functions employers chose on
LinkedIn, a source the model never saw. The model is consistent with them twice as often as the baseline.

Try it: the SVM reads any text and names a family."""),
    ("code", """for text in ["We need someone to prepare tax returns, reconcile accounts and close the books each month.",
             "Care for patients after surgery, give medication and keep medical records.",
             "Design and build React front ends and REST APIs; write unit tests and review code."]:
    print(f"{fc.job_family(text):32} <- {text}")"""),

    # ------------------------------------------------------------------ 7
    ("md", """## 7. Model 3: fit score with logistic regression

**Question:** what is the probability that this CV is a *Good Fit* for this job?

**Why supervised:** we have 8,000 labelled CV-job pairs. **Why logistic regression:** the answer is yes/no
(Good Fit or not), we want a **probability** to sort jobs, and we must explain each score. Logistic
regression adds up weighted features, so each feature's share of the score can be shown.

**The formula:** P(Good Fit) = sigmoid(w1 x1 + ... + w7 x7 + b), where sigmoid(t) = 1 / (1 + e^-t) squeezes any
number into 0..1. Training finds the weights w that make the labels most likely (minimum log-loss), with an
L2 penalty controlled by C = 10."""),
    ("code", """t = np.linspace(-6, 6, 300)
thr = fc.fit_model["threshold"]
fig, ax = plt.subplots(figsize=(7.5, 3.3))
ax.plot(t, 1 / (1 + np.exp(-t)), color=viz.SERIES[0])
ax.axhline(thr, color=viz.SERIES[1], ls="--", lw=1)
ax.annotate(f"decision threshold {thr:.3f}: above it we say Good Fit", (-6, thr), xytext=(0, 5), textcoords="offset points", fontsize=8, color=viz.INK_2)
ax.set_xlabel("weighted sum of features (log-odds)"); ax.set_ylabel("P(Good Fit)"); ax.set_title("The sigmoid turns a score into a probability")
plt.show()"""),
    ("md", """The threshold is 0.204 rather than 0.5 because only 25% of pairs are Good Fit; it was picked to give the
best F1 on the training data.

### 7.1 The features, and how the three models connect

| Feature | Where it comes from |
|---|---|
| Wording overlap | TF-IDF cosine similarity of CV and post |
| Years missing / overqualified by experience | rules that read years from the text, split into two one-sided features |
| Overqualified by education | rules that read the degree level |
| Seniority gap | rules that read the job title |
| **Same job family** | **the SVM** labels both the CV and the job; 1 if they match |
| **Career-map overlap** | **the GMM**: how much the CV's and the job's family probabilities overlap |

Two more candidates (skill coverage, education missing) were dropped: removing them cost nothing and
their weights took the wrong sign."""),
    ("code", """coef = pd.Series(M["fit_model"]["coefficients"]).rename(index=FEATURE_LABELS).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.barh(coef.index, coef.values, color=[viz.SERIES[1] if v < 0 else viz.SERIES[0] for v in coef.values], height=0.6)
ax.axvline(0, color=viz.INK_2, lw=0.8); ax.grid(axis="y", visible=False)
ax.set_xlabel("weight per one standard deviation (orange lowers the fit, blue raises it)"); ax.set_title("What the fit model learned")
plt.show()"""),
    ("md", """### 7.2 Our own logistic regression from scratch

To show we understand the algorithm, `logreg_scratch.py` trains it with plain NumPy gradient descent:
p = sigmoid(Xw + b); gradient = X^T (p - y) + w / C; w <- w - learning rate x gradient; repeat.
The loss is convex (one lowest point), so it must reach the same weights as scikit-learn:"""),
    ("code", """from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from fitcheck.fit_features import MODEL_FEATURES
from fitcheck.logreg_scratch import ScratchLogisticRegression
F = pd.read_parquet(paths.PROCESSED / "fit_features.parquet")
Z, y = StandardScaler().fit_transform(F[MODEL_FEATURES]), F["label_binary"].to_numpy()
ours = ScratchLogisticRegression(C=M["fit_model"]["C"]).fit(Z, y)
ref = LogisticRegression(C=M["fit_model"]["C"], max_iter=5000).fit(Z, y)
print(pd.DataFrame({"from scratch": ours.coef_, "scikit-learn": ref.coef_[0]}, index=MODEL_FEATURES).round(4))
print("largest weight difference:", f"{np.abs(ours.coef_ - ref.coef_[0]).max():.1e}", "| gradient-descent steps:", ours.n_iter_)"""),
    ("md", """### 7.3 Honest testing: the shortcut check

Each CV appears in about 12 pairs and each job in about 23, so a random split would put the same CV or job
in both training and testing. We test three ways: **new CVs**, **new jobs**, and **both new** (the real
situation on the website). The baseline ranks pairs by skill coverage alone."""),
    ("code", """ev = pd.DataFrame(M["fit_model"]["evaluation"]).T
x = np.arange(len(ev)); wbar = 0.36
fig, ax = plt.subplots(figsize=(8, 3.6))
b1 = ax.bar(x - wbar / 2 - 0.01, ev["pr_auc"], wbar, color=viz.SERIES[0], label="logistic regression")
b2 = ax.bar(x + wbar / 2 + 0.01, ev["baseline_skill_coverage_pr_auc"], wbar, color=viz.MUTED, label="baseline: skill coverage")
ax.axhline(0.25, color=viz.INK_2, ls=":", lw=1, label="random guessing = 0.25"); ax.set_ylim(0, 0.46)
ax.bar_label(b1, fmt="%.2f", fontsize=8); ax.bar_label(b2, fmt="%.2f", fontsize=8, color=viz.INK_2)
ax.set_xticks(x, ["new CVs", "new jobs", "both new"]); ax.set_ylabel("PR-AUC"); ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", ncol=3, fontsize=8); ax.set_title("Fit model vs baseline on three grouped splits"); plt.show()
s = M["fit_model"]["shortcut_check"]
print(f"A model that reads ONLY the job text: ROC-AUC {s['job_text_only_roc_auc_cv-grouped']:.2f} when jobs repeat, "
      f"{s['job_text_only_roc_auc_job-grouped']:.2f} on new jobs.")
print(f"Our model on both new: ROC-AUC {ev.loc['cv+job disjoint', 'roc_auc']:.2f}, PR-AUC {ev.loc['cv+job disjoint', 'pr_auc']:.2f}")"""),
    ("md", """**The key finding:** in this dataset some jobs are labelled Good Fit much more often than others. A model
that never looks at the CV can score 0.87 just by remembering those jobs, and drops to 0.59 on new jobs.
Our model scores lower on the easy split but holds up when both CV and job are new, because it really
compares the two. The numbers are modest because the labels are noisy, so we judge them against the
baselines, not against 1.0."""),

    # ------------------------------------------------------------------ 8
    ("md", """## 8. Live demo: one CV through the whole system

A made-up student CV, and six real job posts from the LinkedIn data."""),
    ("code", """CV_TEXT = \"\"\"Computer science student, B.Sc. expected 2027. Data analysis intern at a retail company
(June 2025 - September 2025): cleaned store data in Python and pandas, wrote SQL queries, built Tableau dashboards.
Course projects in machine learning with scikit-learn. Skills: Python, SQL, pandas, Excel, Git, statistics.\"\"\"
cv = fc.parse_cv(CV_TEXT)
print("skills found:", sorted(cv.skills))
print(f"years of experience: {cv.exp_years:.1f} | education level: {cv.edu_level} (3 = bachelor's) | SVM family: {fc.job_family(cv.text)}")"""),
    ("md", """**Step 1, model 1: where does this person fit?**"""),
    ("code", """place = fc.place(cv)
top = place["family_probs"].head(5)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.5, 1]})
xy = cm.occupations[["x", "y"]].to_numpy()
a1.scatter(*xy.T, s=6, c=viz.MUTED, edgecolors="none")
a1.scatter(*place["xy"], s=180, marker="*", c=viz.SERIES[1], edgecolors="white", linewidths=1, zorder=3)
a1.annotate("you", place["xy"], xytext=(8, 6), textcoords="offset points", weight="semibold")
a1.set_xticks([]); a1.set_yticks([]); a1.grid(False); a1.set_title("Your place on the career map (910 occupations)")
a2.barh(top.index[::-1], top.values[::-1], color=viz.SERIES[0], height=0.6); a2.set_xlim(0, 1)
a2.grid(axis="y", visible=False); a2.set_title("GMM family probabilities")
plt.tight_layout(); plt.show()
place["nearest_occupations"][["title", "similarity"]].head(5)"""),
    ("md", """**Step 2 and 3, models 2 and 3: classify and score real job posts.**"""),
    ("code", """titles = ["Data Analyst", "Data Scientist", "Software Engineer", "Registered Nurse", "Accountant", "Paralegal"]
sample = pd.concat([posts[posts.title.str.lower() == t.lower()].iloc[[0]] for t in titles])
jobs = [fc.parse_job(r.title, r.text, job_id=str(i)) for i, r in sample.iterrows()]
ranked = fc.score(cv, jobs)
ranked["job family (SVM)"] = [fc.job_family(next(j.text for j in jobs if j.job_id == i)) for i in ranked.job_id]
ranked[["title", "job family (SVM)", "probability", "label", "matched_skills", "missing_skills"]].round(3)"""),
    ("md", """The two data jobs come out on top, and the nurse post comes last. The "Good Fit" label uses the
threshold 0.204, which is low because only 1 in 4 training pairs is a Good Fit, so a few unrelated posts
land just above it. On the website the **order** and the probability matter more than this label.

**Step 4: why this score?** Each bar is one feature's push above or below an average pair. Together
with the intercept they add up exactly to the log-odds, which the sigmoid turns into the probability.
A bar compares this pair with an **average** training pair: "Overqualified by experience" pushes *up* here
because this student is not overqualified at all, which is better than the average pair."""),
    ("code", """best = next(j for j in jobs if j.job_id == ranked.job_id.iloc[0])
e = fc.explain(cv, best)
con = pd.DataFrame(e["contributions"]).set_index("label")["contribution"][::-1]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.barh(con.index, con.values, color=[viz.SERIES[1] if v < 0 else viz.SERIES[0] for v in con.values], height=0.6)
ax.axvline(0, color=viz.INK_2, lw=0.8); ax.grid(axis="y", visible=False); ax.set_xlabel("push on the log-odds")
ax.set_title(f"Why '{best.title}' scores {e['probability']:.2f}"); plt.show()
print(f"intercept {e['intercept']:.3f} + contributions {con.sum():.3f} = {e['intercept'] + con.sum():.3f} -> sigmoid -> {e['probability']:.3f}")"""),
    ("md", """**Step 5: what should I learn next?** The learning plan adds each missing skill in turn and measures how
much the average fit probability over these jobs goes up."""),
    ("code", """fc.learning_plan(cv, jobs, top_n=5).round(4)"""),

    # ------------------------------------------------------------------ 9
    ("md", """## 9. Results summary, limits and next steps"""),
    ("code", """c, j, f = M["career_map"], M["job_classifier"], M["fit_model"]["evaluation"]["cv+job disjoint"]
pd.DataFrame([
    ["GMM career map", "unsupervised", "910 occupations", "ARI vs official families", f"{c['gmm_ari_vs_official_families']:.2f}", f"K-means {c['kmeans_ari_vs_official_families']:.2f}"],
    ["Linear SVM", "supervised", f"{j['labelled_posts']:,} posts", "macro-F1 (new titles)", f"{j['grouped_cv_macro_f1']:.2f}", "accuracy " + f"{j['grouped_cv_accuracy']:.2f}"],
    ["Linear SVM", "", f"{j['linkedin_check_posts']:,} posts", "LinkedIn consistency", f"{j['linkedin_consistency']:.0%}", f"one-family guess {j['linkedin_baseline_consistency']:.0%}"],
    ["Logistic regression", "supervised", "8,000 pairs", "PR-AUC (new CV + new job)", f"{f['pr_auc']:.2f}", f"skill coverage {f['baseline_skill_coverage_pr_auc']:.2f}, random 0.25"],
    ["Logistic regression", "", "8,000 pairs", "ROC-AUC (new CV + new job)", f"{f['roc_auc']:.2f}", f"skill coverage {f['baseline_skill_coverage_roc_auc']:.2f}, random 0.50"],
], columns=["model", "type", "data", "metric", "ours", "comparison"])"""),
    ("md", """**Limits**
* The fit labels are noisy and come from one dataset, so the fit scores are modest (PR-AUC 0.34). The model
  beats the baselines, but a score should be read as a guide, not a verdict.
* The SVM's labels come from a title rule, not from people; the LinkedIn check is a loose sanity check.
* O\\*NET describes US occupations; careers elsewhere may need different skills.
* Skill extraction uses a fixed dictionary, so skills not on the list are missed (users can add them by hand
  on the website).

**Next steps:** collect fit labels from real recruiters, try a model that reads whole sentences instead of
word counts, and add non-US occupation data.

The website is live at https://fitcheck-vert-ten.vercel.app."""),

    # ------------------------------------------------------------------ 10
    ("md", """## 10. Try it yourself

Change the CV text or the job post below and run the cell again. This is also handy if the examiner asks
"what happens if...?"."""),
    ("code", """MY_CV = "Web developer, B.Sc. in Computer Science. Front-end developer at a startup (2023 - present). JavaScript, React, HTML, CSS, Git."
MY_JOB_TITLE = "Frontend Engineer"
MY_JOB = "Build our web app in React and TypeScript, write tests with Jest, work with designers in Figma. Bachelor's degree, 2+ years of experience."

me, job = fc.parse_cv(MY_CV), fc.parse_job(MY_JOB_TITLE, MY_JOB)
e = fc.explain(me, job)
print("top career families:", fc.place(me)["family_probs"].head(3).round(2).to_dict())
print(f"CV family: {e['cv_family']} | job family: {e['job_family']}")
print(f"P(Good Fit) = {e['probability']:.3f} -> {'Good Fit' if e['probability'] >= thr else 'Stretch'}")
print("matched skills:", e["matched_skills"], "| missing skills:", e["missing_skills"])
pd.DataFrame(e["contributions"])[["label", "value", "contribution"]].round(3)"""),
]


def build(name: str, cells: list[tuple[str, str]]) -> Path:
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src)
                for kind, src in cells]
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    path = OUT / f"{name}.ipynb"
    nbformat.write(nb, path)
    return path


def main() -> None:
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(NOTEBOOKS)
    for name in names:
        print("building", build(name, NOTEBOOKS[name]).name)


if __name__ == "__main__":
    main()
