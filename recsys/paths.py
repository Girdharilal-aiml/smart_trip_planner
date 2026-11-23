"""Project-root based paths, so the code runs from any working directory."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_PAKISTAN = PROJECT_ROOT / "data" / "pakistan"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

ACTIVITIES_JSON = PROJECT_ROOT / "activities.json"          # original Pakistani activities
PAKISTAN_DETAILS_JSON = DATA_PAKISTAN / "activity_details.json"

# Original artifacts from the notebook (never overwritten by this package).
ORIGINAL_SVD_PICKLE = MODELS_DIR / "svd_model.pkl"
ORIGINAL_SVD_RESULTS = DATA_PROCESSED / "svd_evaluation.csv"

# Artifacts created by this package.
RECOVERED_SVD_NPZ = MODELS_DIR / "svd_recovered.npz"
NUMPY_MF_NPZ = MODELS_DIR / "numpy_mf.npz"
CONTENT_MODEL = MODELS_DIR / "content_tfidf.joblib"
HYBRID_PARAMS_JSON = MODELS_DIR / "hybrid_params.json"
