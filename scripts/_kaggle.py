"""Run the Kaggle CLI with credentials from ../.env, keeping all Kaggle files on E:.

Usage: python scripts/_kaggle.py <kaggle CLI args...>
The token is passed through the environment and never printed.
"""
import os
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT.parent / ".env")

env = dict(os.environ)
env["KAGGLE_API_TOKEN"] = env["KAGGLE_KEY"]  # new-style KGAT_ tokens
env["KAGGLE_CONFIG_DIR"] = str(ROOT.parent / ".kaggle")  # keep config off C:
Path(env["KAGGLE_CONFIG_DIR"]).mkdir(exist_ok=True)

exe = ROOT / ".venv" / "Scripts" / "kaggle.exe"
sys.exit(subprocess.run([str(exe), *sys.argv[1:]], env=env).returncode)
