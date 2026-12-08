"""O*NET helpers: occupation feature matrix, job families and occupation skills.

Decisions used here:
- D6: occupations are described by the IMPORTANCE ratings (scale "IM", 1-5)
  of 35 skills and 33 knowledge areas = 68 numeric features.
  O*NET 31.0 splits the 35 skills into "Essential" (10) and
  "Transferable" (25); together they are the classic 35 skills.
- D9: occupations are grouped into 25 job families: the official SOC major
  groups, with "Computer and Mathematical" (15-xxxx) split into four tech
  families because matching is tuned for tech roles (D2).
"""
from __future__ import annotations

import pandas as pd

from . import paths

CODE = "O*NET-SOC Code"

# SOC major group (first two digits of the code) -> family name.
MAJOR_GROUP_FAMILIES = {
    "11": "Management",
    "13": "Business & Financial Operations",
    "17": "Architecture & Engineering",
    "19": "Life, Physical & Social Science",
    "21": "Community & Social Service",
    "23": "Legal",
    "25": "Education & Library",
    "27": "Arts, Design, Media & Sports",
    "29": "Healthcare Practitioners",
    "31": "Healthcare Support",
    "33": "Protective Service",
    "35": "Food Preparation & Serving",
    "37": "Building & Grounds Maintenance",
    "39": "Personal Care & Service",
    "41": "Sales",
    "43": "Office & Administrative Support",
    "45": "Farming, Fishing & Forestry",
    "47": "Construction & Extraction",
    "49": "Installation, Maintenance & Repair",
    "51": "Production",
    "53": "Transportation & Material Moving",
}

# The 15-xxxx "Computer and Mathematical" group split into four tech families.
# Keys are code prefixes; the longest matching prefix wins.
TECH_FAMILIES = {
    "15-1251": "Software & Web Development",   # computer programmers
    "15-1252": "Software & Web Development",   # software developers
    "15-1253": "Software & Web Development",   # QA analysts and testers
    "15-1254": "Software & Web Development",   # web developers
    "15-1255": "Software & Web Development",   # web/digital interface designers, game designers
    "15-1221": "Software & Web Development",   # computer & information research scientists
    "15-1299.07": "Software & Web Development",  # blockchain engineers
    "15-1242": "Data, Databases & Analytics",  # database administrators
    "15-1243": "Data, Databases & Analytics",  # database architects, data warehousing
    "15-20": "Data, Databases & Analytics",    # actuaries, statisticians, data scientists, BI ...
    "15-1212": "Cybersecurity",                # information security analysts
    "15-1299.04": "Cybersecurity",             # penetration testers
    "15-1299.05": "Cybersecurity",             # information security engineers
    "15-1299.06": "Cybersecurity",             # digital forensics analysts
    "15-1": "IT Infrastructure & Support",     # everything else in computer occupations
}

FAMILIES = sorted(set(MAJOR_GROUP_FAMILIES.values()) | set(TECH_FAMILIES.values()))


def family_of(code: str) -> str | None:
    """Map an O*NET-SOC code (e.g. '15-1252.00') to its job family."""
    if code.startswith("15-"):
        for prefix in sorted(TECH_FAMILIES, key=len, reverse=True):
            if code.startswith(prefix):
                return TECH_FAMILIES[prefix]
        return None
    return MAJOR_GROUP_FAMILIES.get(code[:2])  # "55" (military) has no ratings -> None


def _ratings(name: str, scale: str = "IM") -> pd.DataFrame:
    df = pd.read_parquet(paths.ONET / f"{name}.parquet")
    df = df[df["Scale ID"] == scale]
    df = df.assign(value=pd.to_numeric(df["Data Value"]))
    return df.pivot_table(index=CODE, columns="Element Name", values="value")


def occupation_matrix(include_abilities: bool = False) -> pd.DataFrame:
    """Occupations x features (importance ratings, 1-5).

    Default (D6): 35 skills + 33 knowledge areas = 68 columns.
    ``include_abilities=True`` adds the 52 abilities for the experiment.
    Column names are prefixed with S:/K:/A: so their source stays visible.
    """
    skills = pd.concat([_ratings("essential_skills"), _ratings("transferable_skills")], axis=1)
    parts = [skills.add_prefix("S: "), _ratings("knowledge").add_prefix("K: ")]
    if include_abilities:
        parts.append(_ratings("abilities").add_prefix("A: "))
    X = pd.concat(parts, axis=1, join="inner").sort_index()
    return X.dropna()


def occupations() -> pd.DataFrame:
    """One row per rated occupation: code, title, description, family, job zone."""
    occ = pd.read_parquet(paths.ONET / "occupations.parquet").set_index(CODE)
    jz = pd.read_parquet(paths.ONET / "job_zones.parquet").set_index(CODE)["Job Zone"]
    out = occ.rename(columns={"Title": "title", "Description": "description"})
    out["family"] = [family_of(c) for c in out.index]
    out["job_zone"] = pd.to_numeric(jz.reindex(out.index))
    rated = occupation_matrix().index
    return out.loc[out.index.isin(rated) & out["family"].notna()]


def job_titles() -> pd.DataFrame:
    """All known job titles (O*NET Job Titles + Sample of Reported Titles) -> code."""
    jt = pd.read_parquet(paths.ONET / "job_titles.parquet")[[CODE, "Job Title"]]
    rt = pd.read_parquet(paths.ONET / "reported_titles.parquet")[[CODE, "Reported Job Title"]]
    rt = rt.rename(columns={"Reported Job Title": "Job Title"})
    occ = pd.read_parquet(paths.ONET / "occupations.parquet")[[CODE, "Title"]].rename(columns={"Title": "Job Title"})
    allt = pd.concat([jt, rt, occ], ignore_index=True).rename(columns={CODE: "code", "Job Title": "title"})
    return allt.drop_duplicates()
