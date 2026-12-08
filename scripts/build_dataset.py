"""Turn the raw downloads into clean, model-ready tables in data/processed/.

Outputs
-------
occupations.parquet          910 occupations: title, family, job zone + 68 features (D6)
occupation_abilities.parquet the 52 ability ratings (for the D6 experiment)
occupation_skills.parquet    which canonical skills each occupation uses (for D7)
postings.parquet             LinkedIn posts: clean text, skills, profile fields,
                             title-matched O*NET family (D10), LinkedIn job functions
fit_pairs.parquet            all 8,000 CV-job pairs with group ids (D16) and
                             extracted skills / profile fields for both sides

Run:  .venv/Scripts/python scripts/build_dataset.py
"""
from __future__ import annotations

import re
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from fitcheck import onet, paths
from fitcheck import profile as prof
from fitcheck.skills import get_matcher, write_hot_technology_file
from fitcheck.text import clean_text

N_JOBS = -2  # all CPU cores but one


def _extract_batch(texts: list[str]) -> list[list[str]]:
    m = get_matcher()  # each worker process builds its own matcher once
    return [sorted(m.extract(t)) for t in texts]


def extract_skills_parallel(texts: list[str], batch: int = 500) -> list[list[str]]:
    chunks = [texts[i:i + batch] for i in range(0, len(texts), batch)]
    out = Parallel(n_jobs=N_JOBS)(delayed(_extract_batch)(c) for c in chunks)
    return [s for chunk in out for s in chunk]


def normalise_title(title: str) -> str:
    t = clean_text(title).lower()
    t = re.sub(r"[^a-z0-9+#/&\- ]", " ", t)
    return re.sub(r"\s+", " ", t).strip(" -/")


_SENIORITY_WORDS = re.compile(
    r"\b(?:senior|sr|junior|jr|lead|principal|staff|entry level|entry-level|associate level|"
    r"i{1,3}|iv|level [1-4]|[1-4])\b")


def core_title(title: str) -> str:
    """The occupation part of a posting title, used for the exact match (D10).

    "Senior Software Engineer II" -> "software engineer"
    "Registered Nurse - RN - LTAC" -> "registered nurse"
    Seniority is removed because it is predicted separately, and anything after
    " - ", " | ", "," or "(" is usually a location, shift or team, not the job.
    """
    t = clean_text(title)
    t = re.split(r"\s[-–|]\s|,|\(|/\s", t)[0]
    t = normalise_title(t)
    t = _SENIORITY_WORDS.sub(" ", t)
    return re.sub(r"\s+", " ", t).strip(" -/")


# --------------------------------------------------------------- occupations
def build_occupations() -> None:
    occ = onet.occupations()
    X = onet.occupation_matrix()
    out = occ.join(X, how="inner").reset_index().rename(columns={onet.CODE: "code"})
    out.to_parquet(paths.PROCESSED / "occupations.parquet", index=False)
    print(f"occupations: {out.shape}")

    A = onet.occupation_matrix(include_abilities=True)
    A = A[[c for c in A.columns if c.startswith("A: ")]].loc[out["code"]]
    A.reset_index().rename(columns={onet.CODE: "code"}).to_parquet(
        paths.PROCESSED / "occupation_abilities.parquet", index=False)

    # Skills each occupation uses: run the same matcher over O*NET's software names.
    m = get_matcher()
    sw = pd.read_parquet(paths.ONET / "software_skills.parquet")
    sw = sw[sw[onet.CODE].isin(out["code"])]
    rows = []
    for code, name, hot in sw[[onet.CODE, "Workplace Example", "Hot Technology"]].itertuples(index=False):
        for skill in m.extract(name):
            rows.append((code, skill, hot == "Y"))
    os_ = pd.DataFrame(rows, columns=["code", "skill", "hot"])
    os_ = os_.groupby(["code", "skill"], as_index=False)["hot"].max()
    os_.to_parquet(paths.PROCESSED / "occupation_skills.parquet", index=False)
    print(f"occupation_skills: {len(os_):,} rows, {os_.skill.nunique()} skills, "
          f"{os_.code.nunique()} occupations")


# ------------------------------------------------------------------ postings
def title_family_lookup() -> dict[str, tuple[str, str]]:
    """Core job title -> (O*NET code, family), only for (nearly) unambiguous titles.

    O*NET lists some titles under several occupations. A title gets a label
    only if at least 2/3 of its occupations are in ONE family ("Network
    Engineer": 3 of 4 in IT). Truly split titles such as "Data Analyst"
    (spread over 3 families) get no label.
    """
    titles = onet.job_titles()
    titles["family"] = titles["code"].map(onet.family_of)
    titles = titles.dropna(subset=["family"])
    titles["norm"] = titles["title"].map(core_title)
    # Official occupation names are plural ("Registered Nurses"): add singulars.
    occ_names = set(pd.read_parquet(paths.ONET / "occupations.parquet")["Title"].map(core_title))
    singular = titles[titles["norm"].isin(occ_names) & titles["norm"].str.endswith("s")
                      & ~titles["norm"].str.endswith("ss")].copy()
    singular["norm"] = singular["norm"].str[:-1]
    titles = pd.concat([titles, singular], ignore_index=True)
    titles = titles[titles["norm"].str.len() > 2].drop_duplicates(["norm", "code"])

    lookup = {}
    for norm, grp in titles.groupby("norm"):
        shares = grp["family"].value_counts(normalize=True)
        if shares.iloc[0] >= 2 / 3:
            fam = shares.index[0]
            lookup[norm] = (grp.loc[grp["family"] == fam, "code"].iloc[0], fam)
    return lookup


def build_postings() -> None:
    cols = ["job_id", "title", "description", "skills_desc", "company_name", "location",
            "formatted_experience_level", "remote_allowed", "normalized_salary", "listed_time"]
    p = pd.read_parquet(paths.LINKEDIN / "postings.parquet", columns=cols)
    p = p.dropna(subset=["title", "description"])
    p["text"] = [clean_text(f"{d} {s}" if isinstance(s, str) else d)
                 for d, s in zip(p["description"], p["skills_desc"])]
    before = len(p)
    p = p.drop_duplicates(subset=["title", "text"])  # identical reposts would leak across splits
    print(f"postings: {before:,} -> {len(p):,} after removing exact duplicates")

    t0 = time.time()
    p["skills"] = extract_skills_parallel(p["text"].tolist())
    print(f"  skill extraction: {time.time() - t0:.0f}s")

    p["exp_years"] = [prof.job_experience_years(t) for t in p["text"]]
    p["edu_level"] = [prof.job_education(t) for t in p["text"]]
    p["seniority"] = [prof.job_seniority(ti, te, lv) for ti, te, lv in
                      zip(p["title"], p["text"], p["formatted_experience_level"])]

    # D10: exact title match -> O*NET occupation and family.
    lookup = title_family_lookup()
    p["title_norm"] = p["title"].map(core_title)
    matched = p["title_norm"].map(lookup)
    p["onet_code"] = matched.map(lambda x: x[0] if isinstance(x, tuple) else None)
    p["family"] = matched.map(lambda x: x[1] if isinstance(x, tuple) else None)
    print(f"  title-matched to a family: {p['family'].notna().sum():,} "
          f"({p['family'].notna().mean():.1%})")

    # LinkedIn's own job-function tags: the independent check for D10.
    js = pd.read_parquet(paths.LINKEDIN / "job_skills.parquet")
    mp = pd.read_parquet(paths.LINKEDIN / "skill_mapping.parquet").set_index("skill_abr")["skill_name"]
    js["function"] = js["skill_abr"].map(mp)
    funcs = js.groupby("job_id")["function"].apply(lambda s: sorted(set(s.dropna())))
    p["linkedin_functions"] = p["job_id"].map(funcs).apply(lambda x: x if isinstance(x, list) else [])

    keep = ["job_id", "title", "title_norm", "text", "company_name", "location",
            "formatted_experience_level", "remote_allowed", "normalized_salary", "listed_time",
            "skills", "exp_years", "edu_level", "seniority", "onet_code", "family",
            "linkedin_functions"]
    p[keep].to_parquet(paths.PROCESSED / "postings.parquet", index=False, compression="zstd")
    print(f"  saved postings: {len(p):,} rows")


# ----------------------------------------------------------------- fit pairs
def build_fit_pairs() -> None:
    tr = pd.read_parquet(paths.FIT_PAIRS / "train.parquet").assign(original_split="train")
    te = pd.read_parquet(paths.FIT_PAIRS / "test.parquet").assign(original_split="test")
    df = pd.concat([tr, te], ignore_index=True)
    df["cv_text"] = [clean_text(t) for t in df["resume_text"]]
    df["job_text"] = [clean_text(t) for t in df["job_description_text"]]
    # Group ids (D16): the same CV or job must never sit in both train and test.
    df["cv_id"] = df["cv_text"].factorize()[0]
    df["job_id"] = df["job_text"].factorize()[0]
    df["label_binary"] = (df["label"] == "Good Fit").astype(int)

    cvs = df.drop_duplicates("cv_id")[["cv_id", "cv_text"]]
    jobs = df.drop_duplicates("job_id")[["job_id", "job_text"]]
    cv_sk = dict(zip(cvs["cv_id"], extract_skills_parallel(cvs["cv_text"].tolist(), batch=50)))
    job_sk = dict(zip(jobs["job_id"], extract_skills_parallel(jobs["job_text"].tolist(), batch=50)))
    df["cv_skills"] = df["cv_id"].map(cv_sk)
    df["job_skills"] = df["job_id"].map(job_sk)

    cv_prof = {i: (prof.cv_experience_years(t), prof.cv_education(t)) for i, t in zip(cvs.cv_id, cvs.cv_text)}
    df["cv_exp_years"] = df["cv_id"].map(lambda i: cv_prof[i][0])
    df["cv_edu_level"] = df["cv_id"].map(lambda i: cv_prof[i][1])
    df["cv_seniority"] = df["cv_exp_years"].map(prof.seniority_from_years)
    # Job title: the fit-pair job texts have no separate title field, so the
    # seniority rule uses the first 120 characters, where the title usually is.
    df["job_exp_years"] = [prof.job_experience_years(t) for t in df["job_text"]]
    df["job_edu_level"] = [prof.job_education(t) for t in df["job_text"]]
    df["job_seniority"] = [prof.job_seniority(t[:120], t) for t in df["job_text"]]

    keep = ["cv_id", "job_id", "cv_text", "job_text", "label", "label_binary", "original_split",
            "cv_skills", "job_skills", "cv_exp_years", "cv_edu_level", "cv_seniority",
            "job_exp_years", "job_edu_level", "job_seniority"]
    df[keep].to_parquet(paths.PROCESSED / "fit_pairs.parquet", index=False, compression="zstd")
    print(f"fit_pairs: {len(df):,} pairs, {df.cv_id.nunique()} CVs, {df.job_id.nunique()} jobs, "
          f"Good Fit rate {df.label_binary.mean():.1%}")


if __name__ == "__main__":
    # Refresh the packaged O*NET hot-technology list first (the vocabulary reads it).
    print(f"hot technologies: {write_hot_technology_file()}")
    get_matcher.cache_clear()
    build_occupations()
    build_fit_pairs()
    build_postings()
    print("Done.")
