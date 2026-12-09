from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"



def _data_file(name: str) -> Path:
    """The README names files with underscores (train_test.csv) but the email
    attachments use hyphens (train-test.csv). Accept either."""
    underscore = DATA_DIR / name
    hyphen = DATA_DIR / name.replace("_", "-")
    if not underscore.exists() and hyphen.exists():
        return hyphen
    return underscore


TRAIN_PATH = _data_file("train_test.csv")
VALIDATION_PATH = _data_file("validation.csv")
TEMPLATE_PATH = _data_file("validation_predictions_template.csv")
DECEMBER_PATH = _data_file("december_chart_inputs.csv")
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"

TARGET = "posted_rate"
EQUIPMENT_TYPES = ["Dry Van", "Flatbed", "Reefer"]

# Weight is reported in lb; observed valid range is [5,000, 47,500].
WEIGHT_MIN, WEIGHT_MAX = 5_000.0, 47_500.0

# A load is a label outlier when its rate is off by more than this factor
# from an out-of-fold model prediction. The residual distribution has an empty
# gap between ~0.5x-0.8x and ~1.4x-2x, so any threshold in that gap gives the
# same split; 1.5x sits in the middle of it.
OUTLIER_FACTOR = 1.5

RANDOM_STATE = 42

# LightGBM threads. Default -1 = all cores. On a busy machine, all cores means
# heavy OpenMP oversubscription and fits can slow down 10-50x; set e.g.
# FREIGHT_N_JOBS=4 to cap it. (Thread count can change the last decimals of
# LightGBM results, so the submission is produced with the default.)
import os  # noqa: E402

N_JOBS = int(os.environ.get("FREIGHT_N_JOBS", "-1"))
