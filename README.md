# FitCheck ML

Skill-Based Career Mapping and CV-to-Job Fit Prediction with Explainable Skill-Gap Recommendations.

This repo holds the machine-learning part of FitCheck: the data preparation, three models, their
evaluation and the notebooks that explain them. The web app lives in the
[fitcheck-app](https://github.com/TheOutputIsNotRight/fitcheck-app) repo and imports this package, so
it uses the same code as training. Live site: https://fitcheck-vert-ten.vercel.app

## The three models

| Question | Data | Model | Why this one |
|---|---|---|---|
| Where do my skills place me among careers? | 910 occupations x 68 ratings, **no labels** | **Gaussian mixture** (unsupervised), with K-means as baseline | Careers overlap, so each one needs a probability for every family, not one hard label |
| What kind of job is this post? | 41,038 posts, 25 **known families** | **Linear SVM** on TF-IDF (supervised) | Text gives up to 200,000 sparse features, where a linear maximum-margin classifier works well |
| How well does this CV fit this job? | 8,000 CV-job pairs labelled **Good Fit or not** | **Logistic regression** (supervised), also written from scratch in NumPy | Gives a probability, and each feature's contribution can be shown to the user |

The models are connected. The mixture model's family overlap and the SVM's "same job family" are two of
the seven inputs of the logistic regression (cluster-based feature engineering).

## Results

All scores come from grouped cross-validation, so the model is tested on things it has not seen.

| Model | Result | Compared with |
|---|---|---|
| Gaussian mixture, K = 21, tied covariance | ARI 0.39 against O*NET's official families | K-means 0.28 |
| Linear SVM, C = 1.0 | macro-F1 0.62, accuracy 67% on unseen titles | 16% accuracy when always guessing the largest family |
| Linear SVM, posts without a label | 68% consistent with LinkedIn's own tags | 33% for the best single guess |
| Logistic regression, new CVs and new jobs | ROC-AUC 0.63, PR-AUC 0.34 | 0.59 and 0.28 for skill overlap alone |

**The main finding is about evaluation.** A model that reads only the *job text*, and never the CV, scores
ROC-AUC 0.87 when test jobs also appear in training, but 0.59 on new jobs. In this dataset the job alone
explains 39% of the label variance. That is why the fit model is also tested on unseen jobs.

**Limits.** The fit labels come from one public dataset and are noisy, so a ROC-AUC of 0.63 supports ranking
jobs with reasons, not rejecting people. The training data is mostly from the US. The SVM is close to
unusable on Farming, which has only 40 labelled posts.

## Where to start reading

The notebooks explain the code step by step and are already executed.
Start with the walkthrough, which covers the whole project in one place and is the notebook we present from:

0. `notebooks/00_project_walkthrough.ipynb`: the problem, a system diagram, the data, how each model works
   (with toy drawings), the results against baselines, a live demo of one CV, and a cell to try your own CV
1. `notebooks/01_data_and_skills.ipynb`: datasets, skill extraction, profile rules, labels
2. `notebooks/02_career_map.ipynb`: scaling, PCA, the mixture model, choosing K with BIC, K-means
3. `notebooks/03_job_classifier.ipynb`: TF-IDF, the linear SVM, evaluation by title
4. `notebooks/04_fit_model.ipynb`: features, grouped validation, logistic regression from scratch

| Folder | Contents |
|---|---|
| `src/fitcheck/` | The package: `skills.py` and `profile.py` read text, `career_map.py`, `job_classifier.py`, `fit_features.py` and `logreg_scratch.py` hold the models, `matcher.py` ties them together |
| `scripts/` | One script per step: download, build, train, rebuild notebooks |
| `reports/` | Metrics (JSON, CSV) and figures written by the training scripts |
| `tests/` | Unit tests |

## Run it

Needs Python 3.11 and [uv](https://docs.astral.sh/uv/). Commands are for Windows; on macOS or Linux use
`.venv/bin/python`.

```bash
uv sync
.venv/Scripts/python -m pytest -q
```

To rebuild everything from the raw data, in this order:

```bash
.venv/Scripts/python scripts/download_data.py          # needs KAGGLE_KEY in ../.env
.venv/Scripts/python scripts/build_dataset.py
.venv/Scripts/python scripts/train_career_map.py
.venv/Scripts/python scripts/train_job_classifier.py
.venv/Scripts/python scripts/train_fit_model.py        # uses the two models above
.venv/Scripts/python scripts/build_notebooks.py
```

`scripts/check_svm_c.py` is an extra check that values of C above 1.0 score lower. The raw data and the trained
models are not in the repo because of their size. Repeated SVM runs can differ by about 0.001.

## Data sources

- [O*NET 31.0 Database](https://www.onetcenter.org/database.html), US Department of Labor, CC BY 4.0
- [LinkedIn Job Postings 2023-2024](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings), Kaggle
- [Resume and job description fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit), Hugging Face
