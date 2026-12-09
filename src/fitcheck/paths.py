"""Central place for file locations, so every script and notebook agrees."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

ONET = RAW / "onet"
LINKEDIN = RAW / "linkedin"
FIT_PAIRS = RAW / "fit_pairs"

# Only inside the repo checkout: when the package is pip-installed (the deployed
# API), ROOT is site-packages' parent and the API supplies its own folders.
if (ROOT / "pyproject.toml").exists():
    for _p in (PROCESSED, MODELS, FIGURES):
        _p.mkdir(parents=True, exist_ok=True)
