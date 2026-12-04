
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from .config import MODEL_DIR
except ImportError:
    from config import MODEL_DIR


MODEL_DIR = Path(MODEL_DIR)
ANOMALY_MODEL_PATH = MODEL_DIR / "anomaly_model.joblib"
THRESHOLD_PATH = MODEL_DIR / "anomaly_thresholds.joblib"
REPORT_PATH = MODEL_DIR / "anomaly_calibration_report.csv"

EXPECTED_VERSION = "4.0"
EXPECTED_SENSOR = "AS7343"
EXPECTED_MODEL_TYPE = "medicine_aware_mahalanobis"
EXPECTED_TRAINING_UNIT = "physical_sample_median"
EXPECTED_CALIBRATION_UNIT = "physical_sample_leave_one_out"
EXPECTED_SCORING_METHOD = "leave_one_physical_sample_out"

# ------------------------------------------------------------
# PERMISSIVE TEMPORARY THRESHOLDS
# ------------------------------------------------------------

# These floors deliberately increase the tolerance of the system.
# They are provisional testing values, NOT validated counterfeit limits.

GENUINE_MARGIN_FACTOR = 10.0
REVIEW_MARGIN_FACTOR = 5.0

MIN_GENUINE_THRESHOLD = 20000.0
MIN_REVIEW_THRESHOLD = 100000.0

ABSOLUTE_FLOOR = 0.01


def load_anomaly_model():

    if not ANOMALY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Anomaly model not found: {ANOMALY_MODEL_PATH}. "
            "Run anomaly_training.py first."
        )

    package = joblib.load(ANOMALY_MODEL_PATH)

    required = [
        "medicine_profiles",
        "preprocessor",
        "imputer",
        "channels",
        "feature_names",
        "training_unit",
        "calibration_unit",
        "sensor",
        "model_type",
        "version",
    ]

    missing = [
        key for key in required
        if key not in package
    ]

    if missing:
        raise ValueError(
            f"Anomaly model is missing keys: {missing}"
        )

    checks = {
        "version": EXPECTED_VERSION,
        "sensor": EXPECTED_SENSOR,
        "model_type": EXPECTED_MODEL_TYPE,
        "training_unit": EXPECTED_TRAINING_UNIT,
        "calibration_unit": EXPECTED_CALIBRATION_UNIT,
    }

    for key, expected in checks.items():

        if package.get(key) != expected:
            raise ValueError(
                f"Incompatible anomaly model {key}: "
                f"expected {expected!r}, "
                f"got {package.get(key)!r}"
            )

    if (
        not isinstance(package["medicine_profiles"], dict)
        or not package["medicine_profiles"]
    ):
        raise ValueError("No medicine profiles found.")

    return package


def get_reference_scores(profile, medicine):

    if profile.get("scoring_method") != EXPECTED_SCORING_METHOD:
        raise ValueError(
            f"{medicine}: unexpected scoring method "
            f"{profile.get('scoring_method')!r}"
        )

    scores = np.asarray(
        profile.get("training_sample_scores", []),
        dtype=float,
    ).reshape(-1)

    scores = scores[
        np.isfinite(scores) & (scores >= 0)
    ]

    if len(scores) < 3:
        raise ValueError(
            f"{medicine}: at least 3 valid reference scores required."
        )

    return scores


def calibrate_medicine(medicine, profile):

    scores = get_reference_scores(profile, medicine)

    score_min = float(np.min(scores))
    score_max = float(np.max(scores))
    score_median = float(np.median(scores))
    score_std = float(np.std(scores))

    # --------------------------------------------------------
    # HIGHER GENUINE THRESHOLD
    # --------------------------------------------------------

    genuine_threshold = max(
        score_max * GENUINE_MARGIN_FACTOR,
        score_max + ABSOLUTE_FLOOR,
        MIN_GENUINE_THRESHOLD,
    )

    # --------------------------------------------------------
    # HIGHER REVIEW / HIGH-DEVIATION THRESHOLD
    # --------------------------------------------------------

    review_threshold = max(
        genuine_threshold * REVIEW_MARGIN_FACTOR,
        genuine_threshold + ABSOLUTE_FLOOR,
        MIN_REVIEW_THRESHOLD,
    )

    sample_ids = [
        str(x)
        for x in profile.get("training_sample_ids", [])
    ]

    threshold_profile = {
        "genuine_threshold": float(genuine_threshold),
        "review_threshold": float(review_threshold),

        # Compatibility key used by ml_inference.py.
        "counterfeit_threshold": float(review_threshold),

        "n_reference_samples": int(len(scores)),
        "n_reference_measurements": int(
            profile.get("n_measurements", 0)
        ),

        "reference_sample_ids": sample_ids,

        "calibration_method": (
            "loo_maximum_with_permissive_absolute_floors"
        ),

        "calibration_status": "PROVISIONAL_HIGH_THRESHOLDS",

        "validated_for_counterfeit_detection": False,

        "reference_score_min": score_min,
        "reference_score_max": score_max,
        "reference_score_median": score_median,
        "reference_score_std": score_std,

        "n_unique_reference_scores": int(
            np.unique(scores).size
        ),

        "genuine_margin_factor": GENUINE_MARGIN_FACTOR,
        "review_margin_factor": REVIEW_MARGIN_FACTOR,
        "minimum_genuine_threshold": MIN_GENUINE_THRESHOLD,
        "minimum_review_threshold": MIN_REVIEW_THRESHOLD,
    }

    report_row = {
        "medicine": medicine,
        "calibration_status": "PROVISIONAL_HIGH_THRESHOLDS",
        "calibration_method": (
            "loo_maximum_with_permissive_absolute_floors"
        ),
        "n_reference_samples": len(scores),
        "n_unique_scores": int(np.unique(scores).size),
        "score_min": score_min,
        "score_median": score_median,
        "score_max": score_max,
        "score_std": score_std,
        "genuine_threshold": genuine_threshold,
        "review_threshold": review_threshold,
        "counterfeit_threshold": review_threshold,
        "validated_for_counterfeit_detection": False,
    }

    return threshold_profile, report_row


def calculate_thresholds(package):

    thresholds = {}
    rows = []

    print("\n" + "=" * 72)
    print("AS7343 COVARIANCE ANOMALY CALIBRATION")
    print("PERMISSIVE THRESHOLDS")
    print("=" * 72)

    for medicine, profile in package["medicine_profiles"].items():

        try:

            threshold, report = calibrate_medicine(
                medicine,
                profile,
            )

            thresholds[medicine] = threshold
            rows.append(report)

            print(f"\nMedicine: {medicine}")
            print(
                f"  Reference maximum: "
                f"{threshold['reference_score_max']:.6f}"
            )
            print(
                f"  Genuine threshold: "
                f"{threshold['genuine_threshold']:.6f}"
            )
            print(
                f"  Review threshold: "
                f"{threshold['review_threshold']:.6f}"
            )

        except (ValueError, TypeError, KeyError) as exc:

            print(
                f"{medicine}: CALIBRATION FAILED: {exc}"
            )

            rows.append({
                "medicine": medicine,
                "calibration_status": "INSUFFICIENT_REFERENCE_DATA",
                "calibration_method": None,
                "calibration_reason": str(exc),
                "n_reference_samples": 0,
                "n_unique_scores": 0,
                "score_min": np.nan,
                "score_median": np.nan,
                "score_max": np.nan,
                "score_std": np.nan,
                "genuine_threshold": np.nan,
                "review_threshold": np.nan,
                "counterfeit_threshold": np.nan,
                "validated_for_counterfeit_detection": False,
            })

    return thresholds, pd.DataFrame(rows)


def save_outputs(thresholds, report_df):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    package = {
        "version": EXPECTED_VERSION,
        "sensor": EXPECTED_SENSOR,
        "model_type": EXPECTED_MODEL_TYPE,
        "training_unit": EXPECTED_TRAINING_UNIT,
        "calibration_unit": EXPECTED_CALIBRATION_UNIT,
        "scoring_method": EXPECTED_SCORING_METHOD,

        "description": (
            "Provisional permissive anomaly thresholds. "
            "Threshold floors are intentionally high to reduce "
            "false suspicious classifications during testing. "
            "These thresholds are not validated for counterfeit detection."
        ),

        "profiles": thresholds,

        "calibration_status": (
            "PROVISIONAL_HIGH_THRESHOLDS"
            if thresholds
            else "NO_PROFILES"
        ),

        "validated_for_counterfeit_detection": False,
    }

    joblib.dump(
        package,
        THRESHOLD_PATH,
    )

    report_df.to_csv(
        REPORT_PATH,
        index=False,
    )

    print(f"\nThreshold package saved: {THRESHOLD_PATH}")
    print(f"Calibration report saved: {REPORT_PATH}")
    print(f"Profiles generated: {len(thresholds)}")


def main():

    print(
        "\nStarting AS7343 permissive covariance calibration..."
    )

    model = load_anomaly_model()

    thresholds, report = calculate_thresholds(model)

    save_outputs(
        thresholds,
        report,
    )

    missing = (
        set(model["medicine_profiles"])
        - set(thresholds)
    )

    if missing:
        print(
            "\nMissing calibration profiles:",
            sorted(missing),
        )
    else:
        print("\nAll medicine profiles calibrated.")

    print(
        "\nWARNING: These deliberately high thresholds are "
        "provisional. They do not establish counterfeit detection."
    )


if __name__ == "__main__":
    main()
