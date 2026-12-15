from pathlib import Path

# Frequency setup
FREQ = "quarterly"  # quarterly | semiannual

# Window sizes for our framework
SHORT_WINDOW = 4
MID_WINDOW = 12
LONG_WINDOW = 20

# One-year lookahead horizon in current frequency
LOOKAHEAD_STEPS = 4

# Time split (keep aligned with annual experiment strategy)
TRAIN_MAX_YEAR = 2020
VAL_YEAR = 2021
TEST_MIN_YEAR = 2022

# Data range for feature panel
START_YEAR = 2012
FEATURE_END_YEAR = 2024

# Robust preprocessing
WINSOR_LOW_Q = 0.01
WINSOR_HIGH_Q = 0.99

# Paths
THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw_data"
PROCESSED_DIR = PROJECT_ROOT / "data" / "quarterly" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

NPZ_PATH = PROCESSED_DIR / "dataset_windows.npz"
META_PATH = PROCESSED_DIR / "meta.csv"
PANEL_PATH = PROCESSED_DIR / "panel_with_labels.csv"
