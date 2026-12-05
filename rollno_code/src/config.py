"""Global configuration and deterministic environment setup."""
import os
import random
from pathlib import Path

SEED: int = 42
HOLDOUT_FRACTION: float = 0.20
N_SPLITS: int = 5
THRESHOLD_GRID = [round(0.30 + 0.05 * i, 2) for i in range(9)]  # 0.30 .. 0.70

# Project root is the parent directory of src/
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = Path(os.environ.get("WIDS_DATA_DIR", PROJECT_ROOT / "data"))
OUTPUT_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUT_DIR / "figures"


def set_deterministic_environment(seed: int = SEED) -> None:
    """Fix seeds and restrict BLAS/OpenMP threads for deterministic runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    random.seed(seed)

    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def ensure_output_dirs() -> None:
    """Create output and figure directories if they do not already exist."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
