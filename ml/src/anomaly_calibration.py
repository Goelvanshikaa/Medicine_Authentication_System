
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from .config import MODEL_DIR, RESULTS_DIR
except ImportError:
    from config import MODEL_DIR, RESULTS_DIR


# ============================================================
# PATHS
# ============================================================

MODEL_DIR = Path(MODEL_DIR)
RESULTS_DIR = Path(RESULTS_DIR)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ANOMALY_MODEL_PATH = MODEL_DIR / "anomaly_model.joblib"
THRESHOLD_PATH = MODEL_DIR / "anomaly_thresholds.joblib"
RESULT_PATH = RESULTS_DIR / "anomaly_calibration_scores.csv"


# ============================================================
# CONFIGURATION
# ============================================================

EXPECTED_VERSION = "3.0"
SENSOR_NAME = "AS7343"

MIN_REFERENCE_SAMPLES = 3


# ============================================================
# LOAD ANOMALY MODEL
# ============================================================

def load_anomaly_model():

    if not ANOMALY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Anomaly model not found:\n{ANOMALY_MODEL_PATH}\n"
            "Run anomaly_training.py first."
        )

    package = joblib.load(ANOMALY_MODEL_PATH)

    required_keys = [
        "medicine_profiles",
        "preprocessor",
        "imputer",
        "channels",
        "feature_names",
        "training_unit",
        "calibration_unit",
    ]

    missing_keys = [
        key for key in required_keys
        if key not in package
    ]

    if missing_keys:
        raise ValueError(
            f"Incomplete anomaly model. Missing keys: {missing_keys}"
        )

    if package.get("sensor") != SENSOR_NAME:
        raise ValueError(
            "Saved anomaly model is not an AS7343 model."
        )

    if package.get("model_type") != "medicine_aware_mahalanobis":
        raise ValueError("Unexpected anomaly model type.")

    if package.get("version") != EXPECTED_VERSION:
        raise ValueError(
            f"This script requires anomaly model version "
            f"{EXPECTED_VERSION}. Run anomaly_training.py again."
        )

    if package.get("training_unit") != "physical_sample_median":
        raise ValueError(
            "Model was not trained on physical-sample medians."
        )

    if package.get("calibration_unit") != "physical_sample_leave_one_out":
        raise ValueError(
            "Model does not contain the expected leave-one-out scores."
        )

    print("\nAS7343 anomaly model loaded.")
    print("\nMedicine profiles:")

    for medicine in package["medicine_profiles"]:
        print(" ", medicine)

    return package


# ============================================================
# GET REFERENCE SCORES
# ============================================================

def get_reference_scores(profile, medicine):

    if profile.get("scoring_method") != "leave_one_physical_sample_out":
        raise ValueError(
            f"{medicine} does not contain leave-one-out scores. "
            "Rerun anomaly_training.py."
        )

    if "training_sample_scores" not in profile:
        raise ValueError(
            f"{medicine} is missing training_sample_scores."
        )

    scores = np.asarray(
        profile["training_sample_scores"],
        dtype=float,
    ).reshape(-1)

    scores = scores[np.isfinite(scores)]

    if len(scores) < MIN_REFERENCE_SAMPLES:
        raise ValueError(
            f"{medicine} has only {len(scores)} valid physical-sample "
            f"scores. At least {MIN_REFERENCE_SAMPLES} are required."
        )

    if np.any(scores < 0):
        raise ValueError(
            f"{medicine} contains negative Mahalanobis scores."
        )

    return scores


# ============================================================
# CALCULATE PROVISIONAL THRESHOLDS
# ============================================================

def calculate_thresholds(package):

    profiles = package["medicine_profiles"]

    thresholds = {}
    report_rows = []

    print("\n" + "=" * 70)
    print("AS7343 MEDICINE-AWARE ANOMALY CALIBRATION")
    print("=" * 70)

    for medicine, profile in profiles.items():

        print("\n" + "-" * 65)
        print(f"Medicine: {medicine}")
        print("-" * 65)

        # ----------------------------------------------------
        # 1. Load reference scores
        # ----------------------------------------------------

        try:
            scores = get_reference_scores(
                profile,
                medicine,
            )

        except ValueError as error:

            reason = str(error)

            print("CALIBRATION SKIPPED:", reason)

            report_rows.append({
                "medicine": medicine,
                "calibration_status": "INSUFFICIENT_CALIBRATION",
                "calibration_reason": reason,
                "n_reference_samples": 0,
                "n_unique_scores": 0,
                "score_min": np.nan,
                "score_median": np.nan,
                "score_max": np.nan,
                "score_std": np.nan,
                "genuine_threshold": np.nan,
                "upper_anomaly_threshold": np.nan,
            })

            continue

        # ----------------------------------------------------
        # 2. Inspect score distribution
        # ----------------------------------------------------

        unique_scores = np.unique(scores)

        score_min = float(np.min(scores))
        score_max = float(np.max(scores))
        score_median = float(np.median(scores))
        score_std = float(np.std(scores))

        print("Physical reference samples:", len(scores))
        print("Unique reference scores:", len(unique_scores))

        print(f"Minimum score: {score_min:.10f}")
        print(f"Median score:  {score_median:.10f}")
        print(f"Maximum score: {score_max:.10f}")
        print(f"Standard deviation: {score_std:.10f}")

        print("\nIndividual reference scores:")

        for index, score in enumerate(scores, start=1):
            print(f"  Sample {index}: {score:.10f}")

        # ----------------------------------------------------
        # 3. Use observed range
        # ----------------------------------------------------
        #
        # The 95th and 99th percentiles are not useful with
        # the current small reference sample counts.
        #
        # These boundaries are provisional and must not be
        # interpreted as validated counterfeit thresholds.
        # ----------------------------------------------------

        genuine_threshold = score_min
        upper_threshold = score_max

        print("\nProvisional genuine boundary:", genuine_threshold)
        print("Provisional upper boundary:", upper_threshold)

        # ----------------------------------------------------
        # 4. Check whether a range exists
        # ----------------------------------------------------

        if upper_threshold <= genuine_threshold:

            reason = (
                "All leave-one-out reference scores are identical. "
                "A distinct anomaly range cannot be established."
            )

            print("\nCALIBRATION STATUS: INSUFFICIENT_CALIBRATION")
            print(reason)

            report_rows.append({
                "medicine": medicine,
                "calibration_status": "INSUFFICIENT_CALIBRATION",
                "calibration_reason": reason,
                "n_reference_samples": int(len(scores)),
                "n_unique_scores": int(len(unique_scores)),
                "score_min": score_min,
                "score_median": score_median,
                "score_max": score_max,
                "score_std": score_std,
                "genuine_threshold": genuine_threshold,
                "upper_anomaly_threshold": upper_threshold,
            })

            continue

        # ----------------------------------------------------
        # 5. Save provisional profile
        # ----------------------------------------------------

        sample_ids = profile.get(
            "training_sample_ids",
            [],
        )

        thresholds[medicine] = {
            "genuine_threshold": genuine_threshold,

            # Preserve this key for existing inference code.
            "counterfeit_threshold": upper_threshold,

            "genuine_percentile": None,
            "counterfeit_percentile": None,

            "n_reference_samples": int(len(scores)),

            "n_reference_measurements": int(
                profile.get("n_measurements", 0)
            ),

            "reference_sample_ids": [
                str(sample_id)
                for sample_id in sample_ids
            ],

            "calibration_method": "observed_reference_range",

            "calibration_status": "PRELIMINARY",

            "validated_for_counterfeit_detection": False,
        }

        report_rows.append({
            "medicine": medicine,
            "calibration_status": "PRELIMINARY",
            "calibration_reason": (
                "Boundaries use the minimum and maximum observed "
                "genuine leave-one-out scores. More independent "
                "reference samples are required."
            ),
            "n_reference_samples": int(len(scores)),
            "n_unique_scores": int(len(unique_scores)),
            "score_min": score_min,
            "score_median": score_median,
            "score_max": score_max,
            "score_std": score_std,
            "genuine_threshold": genuine_threshold,
            "upper_anomaly_threshold": upper_threshold,
            "calibration_method": "observed_reference_range",
        })

        print("\nCALIBRATION STATUS: PRELIMINARY")

        print(
            f"Genuine boundary: {genuine_threshold:.8f}"
        )

        print(
            f"Upper anomaly boundary: {upper_threshold:.8f}"
        )

        print(
            "WARNING: This is a preliminary reference range, "
            "not a validated counterfeit threshold."
        )

        if len(scores) < 10:
            print(
                "WARNING: Very few independent physical samples. "
                "Collect more reference samples."
            )

    # --------------------------------------------------------
    # 6. Summary
    # --------------------------------------------------------

    report_df = pd.DataFrame(report_rows)

    calibrated_count = len(thresholds)
    skipped_count = len(profiles) - calibrated_count

    print("\n" + "=" * 70)
    print("CALIBRATION SUMMARY")
    print("=" * 70)

    print("Total medicine profiles:", len(profiles))
    print("Provisional profiles created:", calibrated_count)
    print("Insufficient calibration:", skipped_count)

    for medicine, profile in thresholds.items():
        print(
            f"  {medicine}: {profile['calibration_status']}"
        )

    return thresholds, report_df


# ============================================================
# SAVE THRESHOLDS
# ============================================================

def save_thresholds(thresholds):

    threshold_package = {
        "version": EXPECTED_VERSION,

        "sensor": SENSOR_NAME,

        "model_type": "medicine_aware_mahalanobis",

        "training_unit": "physical_sample_median",

        "calibration_unit": "physical_sample_leave_one_out",

        "description": (
            "Provisional medicine-specific anomaly boundaries "
            "calculated from the minimum and maximum genuine "
            "leave-one-physical-sample-out scores. These ranges "
            "are not validated counterfeit detection thresholds. "
            "More independent physical reference samples and "
            "counterfeit validation data are required."
        ),

        "profiles": thresholds,

        "calibration_status": (
            "PRELIMINARY"
            if thresholds
            else "NO_MEDICINES_CALIBRATED"
        ),

        "validated_for_counterfeit_detection": False,
    }

    joblib.dump(
        threshold_package,
        THRESHOLD_PATH,
    )

    print("\nThreshold package saved to:")
    print(THRESHOLD_PATH)

    print("\nUsable medicine profiles:")

    if thresholds:
        for medicine in thresholds:
            print(" ", medicine)
    else:
        print("  NONE")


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

    thresholds, report_df = calculate_thresholds(package)

    save_calibration_report(report_df)

    save_thresholds(thresholds)

    print("\n" + "=" * 70)

    if thresholds:
        print("AS7343 PROVISIONAL CALIBRATION COMPLETED")
    else:
        print("AS7343 CALIBRATION COMPLETED WITH NO USABLE PROFILES")

    print("=" * 70)

    print(
        "\nIMPORTANT: Preliminary anomaly indices are not "
        "counterfeit probabilities."
    )


if __name__ == "__main__":
    main()
