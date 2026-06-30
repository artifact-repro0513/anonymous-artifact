from pathlib import Path

# project root
ROOT_DIR = Path(__file__).resolve().parents[1]

# core directories
CONFIGS_DIR = ROOT_DIR / "configs"
SRC_DIR = ROOT_DIR / "src"
DATA_DIR = ROOT_DIR / "data"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
RESULTS_DIR = ROOT_DIR / "results"

# data directories
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# artifact directories
MODELS_DIR = ARTIFACTS_DIR / "models"
SCALERS_DIR = ARTIFACTS_DIR / "scalers"
OUTPUTS_DIR = ARTIFACTS_DIR / "outputs"

# result directories
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"


def ensure_project_dirs() -> None:
    """
    Create all standard project directories if they do not exist.
    """
    dirs = [
        CONFIGS_DIR,
        SRC_DIR,
        DATA_DIR,
        ARTIFACTS_DIR,
        RESULTS_DIR,
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        SCALERS_DIR,
        OUTPUTS_DIR,
        TABLES_DIR,
        FIGURES_DIR,
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
OUTPUTS_DIR = ARTIFACTS_DIR / "outputs"
SCALERS_DIR = ARTIFACTS_DIR / "scalers"

RESULTS_DIR = PROJECT_ROOT / "results"

for path in [
    DATA_DIR,
    RAW_DATA_DIR,
    ARTIFACTS_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    SCALERS_DIR,
    RESULTS_DIR,
    RESULTS_DIR / "tables",
    RESULTS_DIR / "figures",
]:
    path.mkdir(parents=True, exist_ok=True)