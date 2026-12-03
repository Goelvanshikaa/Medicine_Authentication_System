
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


try:
    from .config import (
        MODEL_DIR,
        RESULTS_DIR,
        ANOMALY_GENUINE_PERCENTILE,
        ANOMALY_COUNTERFEIT_PERCENTILE,
    )

except ImportError:
    from config import (
        MODEL_DIR,
        RESULTS_DIR,
        ANOMALY_GENUINE_PERCENTILE,
        ANOMALY_COUNTERFEIT_PERCENTILE,
    )


# ============================================================
# PATHS
# ============================================================

MODEL_DIR = Path(MODEL_DIR)
RESULTS_DIR = Path(RESULTS_DIR)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

ANOMALY_MODEL_PATH = (
    MODEL_DIR / "anomaly_model.joblib"
)

THRESHOLD_PATH = (
    MODEL_DIR / "anomaly_thresholds.joblib"
)

RESULT_PATH = (
    RESULTS_DIR / "anomaly_calibration_scores.csv"
)


# ============================================================
# LOAD ANOMALY MODEL
# ============================================================

def load_anomaly_model():

    if not ANOMALY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Anomaly model not found:\n"
            f"{ANOMALY_MODEL_PATH}\n\n"
            "Run anomaly_training.py first."
        )

    package = joblib.load(
        ANOMALY_MODEL_PATH
    )

    required_keys = [
        "medicine_profiles",
        "preprocessor",
        "imputer",
        "channels",
        "feature_names",
    ]

    missing_keys = [
        key
        for key in required_keys
        if key not in package
    ]

    if missing_keys:
        raise ValueError(
            "The saved anomaly model is incomplete. "
            f"Missing keys: {missing_keys}. "
            "Rerun anomaly_training.py."
        )

    if package.get("sensor") != "AS7343":
        raise ValueError(
            "The saved anomaly model is not an AS7343 model. "
            "Rerun anomaly_training.py."
        )

    if package.get("model_type") != "medicine_aware_mahalanobis":
        raise ValueError(
            "Unexpected anomaly model type."
        )

    print("\nAS7343 anomaly model loaded.")

    print("\nMedicine profiles:")

    for medicine in package["medicine_profiles"]:
        print(" ", medicine)

    return package


# ============================================================
# GET PHYSICAL-SAMPLE REFERENCE SCORES
# ============================================================

def get_reference_scores(
    profile,
    medicine,
):

    if "training_sample_scores" not in profile:
        raise ValueError(
            f"{medicine} does not contain physical-sample-level "
            "reference scores. Rerun anomaly_training.py."
        )

    scores = np.asarray(
        profile["training_sample_scores"],
        dtype=float,
    )

    scores = scores[
        np.isfinite(scores)
    ]

    if len(scores) < 3:
        raise ValueError(
            f"{medicine} has only {len(scores)} valid "
            "physical-sample scores. At least 3 are required."
        )

    return scores


# ============================================================
# CALCULATE THRESHOLDS
# ============================================================

def calculate_thresholds(package):

    profiles = package[
        "medicine_profiles"
    ]

    thresholds = {}
    report_rows = []

    print("\n" + "=" * 65)
    print("AS7343 MEDICINE-AWARE ANOMALY CALIBRATION")
    print("=" * 65)

    for medicine, profile in profiles.items():

        scores = get_reference_scores(
            profile,
            medicine,
        )

        genuine_threshold = np.percentile(
            scores,
            ANOMALY_GENUINE_PERCENTILE,
        )

        counterfeit_threshold = np.percentile(
            scores,
            ANOMALY_COUNTERFEIT_PERCENTILE,
        )

        if counterfeit_threshold < genuine_threshold:
            raise ValueError(
                f"Invalid threshold ordering for {medicine}. "
                "Check the configured percentiles."
            )

        thresholds[medicine] = {
            "genuine_threshold": float(
                genuine_threshold
            ),

            "counterfeit_threshold": float(
                counterfeit_threshold
            ),

            "genuine_percentile": (
                ANOMALY_GENUINE_PERCENTILE
            ),

            "counterfeit_percentile": (
                ANOMALY_COUNTERFEIT_PERCENTILE
            ),

            "n_reference_samples": int(
                len(scores)
            ),

            "n_reference_measurements": int(
                profile["n_measurements"]
            ),
        }

        report_rows.append({
            "medicine": medicine,

            "n_reference_samples": len(scores),

            "n_reference_measurements": (
                profile["n_measurements"]
            ),

            "score_min": float(
                np.min(scores)
            ),

            "score_median": float(
                np.median(scores)
            ),

            "score_max": float(
                np.max(scores)
            ),

            "genuine_percentile": (
                ANOMALY_GENUINE_PERCENTILE
            ),

            "genuine_threshold": float(
                genuine_threshold
            ),

            "counterfeit_percentile": (
                ANOMALY_COUNTERFEIT_PERCENTILE
            ),

            "counterfeit_threshold": float(
                counterfeit_threshold
            ),
        })

        print(f"\n{medicine}")

        print(
            "  Physical reference samples:",
            len(scores),
        )

        print(
            "  Individual measurements:",
            profile["n_measurements"],
        )

        print(
            "  Genuine boundary:",
            f"{genuine_threshold:.4f}",
        )

        print(
            "  Upper anomaly boundary:",
            f"{counterfeit_threshold:.4f}",
        )

    if not thresholds:
        raise ValueError(
            "No medicine thresholds could be calculated."
        )

    report_df = pd.DataFrame(
        report_rows
    )

    return thresholds, report_df


# ============================================================
# SAVE THRESHOLDS
# ============================================================

def save_thresholds(thresholds):

    threshold_package = {
        "version": "2.0",

        "sensor": "AS7343",

        "model_type": "medicine_aware_mahalanobis",

        "calibration_unit": "physical_sample",

        "description": (
            "Medicine-specific anomaly boundaries calculated "
            "from genuine training reference scores."
        ),

        "profiles": thresholds,
    }

    joblib.dump(
        threshold_package,
        THRESHOLD_PATH,
    )

    print("\nThresholds saved to:")
    print(THRESHOLD_PATH)


# ============================================================
# SAVE CALIBRATION REPORT
# ============================================================

def save_calibration_report(report_df):

    report_df.to_csv(
        RESULT_PATH,
        index=False,
    )

    print("\nCalibration report saved to:")
    print(RESULT_PATH)


# ============================================================
# MAIN
# ============================================================

def main():

    package = load_anomaly_model()

    thresholds, report_df = calculate_thresholds(
        package
    )

    save_thresholds(
        thresholds
    )

    save_calibration_report(
        report_df
    )

    print("\n" + "=" * 65)
    print("AS7343 ANOMALY CALIBRATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
