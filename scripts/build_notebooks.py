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
