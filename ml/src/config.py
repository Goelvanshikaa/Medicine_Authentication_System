from pathlib import Path

# Expected layout:
# ml/
#   data/raw/medicine_spectral.csv
#   data/processed/train.csv
#   data/processed/test.csv
#   models/
#   results/
#   src/*.py

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
RAW_DATASET_PATH = DATA_DIR / "raw" / "medicine_spectral.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

TRAIN_PATH = PROCESSED_DIR / "train.csv"
TEST_PATH = PROCESSED_DIR / "test.csv"

CLASSIFIER_PATH = MODEL_DIR / "best_classifier.joblib"
ANOMALY_MODEL_PATH = MODEL_DIR / "anomaly_model.joblib"
ANOMALY_THRESHOLD_PATH = MODEL_DIR / "anomaly_thresholds.joblib"

for path in (PROCESSED_DIR, MODEL_DIR, RESULTS_DIR):
    path.mkdir(parents=True, exist_ok=True)

SENSOR_TYPE = "AS7343"

# Exact order expected by the backend and by the Arduino/React payload.
# F1_405 and F8_745 are excluded because they were constant zero
# in the supplied dataset. Confirm this against your actual sensor firmware.
CHANNELS = [
    "F2_425", "FZ_450", "F3_475", "F4_515", "F5_550",
    "FY_555", "FXL_600", "F6_640", "F7_690", "NIR_855", "VIS"
]
SPECTRAL_CHANNELS = [
    "F2_425", "FZ_450", "F3_475", "F4_515", "F5_550",
    "FY_555", "FXL_600", "F6_640", "F7_690", "NIR_855"
]
WAVELENGTHS = [425, 450, 475, 515, 550, 555, 600, 640, 690, 855]

TARGET = "medicine"
GROUP = "sample_id"
READINGS_PER_SCAN = 100
RANDOM_STATE = 42
N_CV_SPLITS = 5

# These are abstention thresholds, not counterfeit probabilities.
MIN_CLASSIFICATION_CONFIDENCE = 0.60
MIN_CLASSIFICATION_MARGIN = 0.10

# Anomaly threshold calibration
ANOMALY_GENUINE_PERCENTILE = 95
ANOMALY_REVIEW_PERCENTILE = 99

GENUINE = "GENUINE_REFERENCE_MATCH"
SUSPICIOUS = "SUSPICIOUS"
UNCERTAIN = "UNCERTAIN"
COUNTERFEIT = "COUNTERFEIT"
