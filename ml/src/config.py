from pathlib import Path

# ============================================================
# BASE DIRECTORIES
# ============================================================
# ml/
BASE_DIR = Path(__file__).resolve().parent.parent

# ml/data/
DATA_DIR = BASE_DIR / "data"

# ml/data/raw/
RAW_DATA_DIR = DATA_DIR / "raw"

# ml/data/processed/
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Dataset path


# ml/models/
MODEL_DIR = BASE_DIR / "models"

# ml/results/
RESULTS_DIR = BASE_DIR / "results"


# Create directories automatically
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# DATASET PATHS
# ============================================================
DATASET_PATH = (
    RAW_DATA_DIR / "medicine_spectral_as7343.csv"
)
TRAIN_PATH = PROCESSED_DATA_DIR / "train.csv"
VALIDATION_PATH = PROCESSED_DATA_DIR / "validation.csv"
TEST_PATH = PROCESSED_DATA_DIR / "test.csv"


# ============================================================
# MODEL PATHS
# ============================================================

CLASSIFIER_PATH = MODEL_DIR / "best_classifier.joblib"

ANOMALY_PROFILE_PATH = MODEL_DIR / "anomaly_profiles.joblib"

ANOMALY_THRESHOLD_PATH = MODEL_DIR / "anomaly_thresholds.joblib"


# ============================================================
# RESULT PATHS
# ============================================================

CLASSIFICATION_RESULTS_PATH = RESULTS_DIR / "classification_results.csv"
TEST_RESULTS_PATH = RESULTS_DIR / "test_results.csv"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
XAI_RESULTS_PATH = RESULTS_DIR / "xai_results.csv"


# ============================================================
# AS7343 SENSOR CONFIGURATION
# ============================================================

SENSOR_TYPE = "AS7343"

# All 13 sensor channels in the dataset
SENSOR_CHANNELS = [
    "F1_405",
    "F2_425",
    "FZ_450",
    "F3_475",
    "F4_515",
    "F5_550",
    "FY_555",
    "FXL_600",
    "F6_640",
    "F7_690",
    "F8_745",
    "NIR_855",
    "VIS",
]

# F1_405 and F8_745 are constant zero in the current dataset.
# Exclude them from initial model features.
CHANNELS = [
    "F2_425",
    "FZ_450",
    "F3_475",
    "F4_515",
    "F5_550",
    "FY_555",
    "FXL_600",
    "F6_640",
    "F7_690",
    "NIR_855",
    "VIS",
]

FEATURES = CHANNELS

READINGS_PER_SCAN = 100


# ============================================================
# DATASET COLUMNS
# ============================================================

TARGET = "medicine"
GROUP = "sample_id"

METADATA_COLUMNS = [
    "sample_id",
    "medicine",
    "batch_id",
    "manufacturer",
    "measurement_id",
    "millis",
]


# ============================================================
# RANDOMNESS
# ============================================================

RANDOM_STATE = 42


# ============================================================
# DATA SPLIT
# ============================================================

TRAIN_SIZE = 0.70
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15


# ============================================================
# CROSS VALIDATION
# ============================================================

N_CV_SPLITS = 3


# ============================================================
# CLASSIFICATION CONFIDENCE
# ============================================================

CLASSIFICATION_LOW_THRESHOLD = 0.50
CLASSIFICATION_HIGH_THRESHOLD = 0.70

CLASSIFIER_CONFIDENCE_THRESHOLD = 0.60


# ============================================================
# ANOMALY CONFIGURATION
# ============================================================

ANOMALY_GENUINE_PERCENTILE = 95
ANOMALY_COUNTERFEIT_PERCENTILE = 99


# ============================================================
# AUTHENTICATION RESULT LABELS
# ============================================================

GENUINE = "GENUINE"
SUSPICIOUS = "SUSPICIOUS"
COUNTERFEIT = "COUNTERFEIT"