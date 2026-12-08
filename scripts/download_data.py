"""Download every raw dataset the project needs and store it as compressed Parquet.

Sources
-------
1. O*NET 31.0 database (CC BY 4.0) -- occupations, skill/knowledge ratings,
   technology skills, alternate titles, job zones.
2. Kaggle "LinkedIn Job Postings (2023-2024)" by arshkon -- ~124k job posts.
3. Hugging Face "cnamuangtoun/resume-job-description-fit" -- 8k labelled CV-job pairs.

Disk is tight (< 5 GB free), so every CSV/TXT is converted to Parquet
(zstd-compressed) and the original download is deleted immediately.

Run:  .venv/Scripts/python scripts/download_data.py
"""
from __future__ import annotations

import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TMP = ROOT / "data" / "tmp_download"

ONET_URL = "https://www.onetcenter.org/dl_files/database/db_31_0_text.zip"
# Only the O*NET tables we use (file name inside the zip -> output name).
# O*NET 31.0 renamed several files: the 35 skills are now split into
# "Essential Skills" (10) and "Transferable Skills" (25), "Technology Skills"
# became "Software Skills", and "Alternate Titles" became "Job Titles".
ONET_FILES = {
    "Occupation Data.txt": "occupations",
    "Essential Skills.txt": "essential_skills",
    "Transferable Skills.txt": "transferable_skills",
    "Knowledge.txt": "knowledge",
    "Abilities.txt": "abilities",
    "Software Skills.txt": "software_skills",
    "Job Titles.txt": "job_titles",
    "Sample of Reported Titles.txt": "reported_titles",
    "Job Zones.txt": "job_zones",
    "Education.txt": "education",
}

KAGGLE_DATASET = "arshkon/linkedin-job-postings"
KAGGLE_FILES = {
    "postings.csv": "postings",
    "jobs/job_skills.csv": "job_skills",
    "mappings/skills.csv": "skill_mapping",
    "jobs/salaries.csv": "salaries",
    "jobs/job_industries.csv": "job_industries",
    "mappings/industries.csv": "industry_mapping",
}

HF_DATASET = "cnamuangtoun/resume-job-description-fit"


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, compression="zstd", index=False)
    print(f"  saved {path.relative_to(ROOT)}  ({len(df):,} rows, {path.stat().st_size / 1e6:.1f} MB)")


def download_onet() -> None:
    out_dir = RAW / "onet"
    if all((out_dir / f"{name}.parquet").exists() for name in ONET_FILES.values()):
        print("O*NET: already downloaded")
        return
    print("O*NET 31.0: downloading ...")
    r = requests.get(ONET_URL, timeout=300)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        members = {Path(n).name: n for n in zf.namelist()}
        for fname, name in ONET_FILES.items():
            with zf.open(members[fname]) as fh:
                df = pd.read_csv(fh, sep="\t", dtype=str, encoding="utf-8")
            save_parquet(df, out_dir / f"{name}.parquet")


def download_kaggle() -> None:
    out_dir = RAW / "linkedin"
    TMP.mkdir(parents=True, exist_ok=True)
    for fname, name in KAGGLE_FILES.items():
        target = out_dir / f"{name}.parquet"
        if target.exists():
            print(f"Kaggle {fname}: already downloaded")
            continue
        print(f"Kaggle {fname}: downloading ...")
        cmd = [sys.executable, str(ROOT / "scripts" / "_kaggle.py"), "datasets", "download",
               KAGGLE_DATASET, "-f", fname, "-p", str(TMP), "--quiet"]
        subprocess.run(cmd, check=True)
        # Kaggle serves single files either raw or zipped, and may keep the
        # dataset's sub-folder (e.g. jobs/job_skills.csv), so search for it.
        base = Path(fname).name
        found = [p for p in TMP.rglob("*") if p.is_file() and p.name in (base, f"{base}.zip")]
        if not found:
            raise FileNotFoundError(f"Kaggle download for {fname} not found in {TMP}")
        path = found[0]
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as zf:
                with zf.open(zf.namelist()[0]) as fh:
                    df = pd.read_csv(fh, low_memory=False)
        else:
            df = pd.read_csv(path, low_memory=False)
        path.unlink()
        save_parquet(df, target)
    shutil.rmtree(TMP, ignore_errors=True)


def download_hf_fit_pairs() -> None:
    out_dir = RAW / "fit_pairs"
    if (out_dir / "train.parquet").exists() and (out_dir / "test.parquet").exists():
        print("Hugging Face fit pairs: already downloaded")
        return
    print("Hugging Face fit pairs: downloading ...")
    info = requests.get("https://datasets-server.huggingface.co/parquet",
                        params={"dataset": HF_DATASET}, timeout=60).json()
    for f in info["parquet_files"]:
        df = pd.read_parquet(io.BytesIO(requests.get(f["url"], timeout=300).content))
        save_parquet(df, out_dir / f"{f['split']}.parquet")


if __name__ == "__main__":
    download_onet()
    download_hf_fit_pairs()
    download_kaggle()
    print("Done.")
