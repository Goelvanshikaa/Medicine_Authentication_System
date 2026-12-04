import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from .config import (
    CHANNELS,
    TARGET,
    TEST_PATH,
    ANOMALY_MODEL_PATH,
    ANOMALY_THRESHOLD_PATH,
    RESULTS_DIR,
    ANOMALY_GENUINE_PERCENTILE,
    ANOMALY_REVIEW_PERCENTILE
)

from .preprocessing import aggregate_samples

from .anomaly_training import (
    calculate_mahalanobis_scores
)


MODEL_VERSION = "5.0"


# ============================================================
# CALIBRATION
# ============================================================

def calibrate_anomaly_thresholds():

    print("\nLoading anomaly model...")

    if not Path(ANOMALY_MODEL_PATH).exists():

        raise FileNotFoundError(
            "Anomaly model not found. "
            "Run anomaly_training.py first."
        )

    anomaly_model = joblib.load(
        ANOMALY_MODEL_PATH
    )

    if anomaly_model.get("version") != MODEL_VERSION:

        raise ValueError(
            "Anomaly model version mismatch."
        )

    # --------------------------------------------------------
    # LOAD HELD-OUT TEST DATA
    # --------------------------------------------------------

    print("\nLoading test dataset...")

    if not Path(TEST_PATH).exists():

        raise FileNotFoundError(
            f"Test dataset not found: {TEST_PATH}"
        )

    raw_test = pd.read_csv(
        TEST_PATH
    )

    # One median reading per physical sample.
    test_df = aggregate_samples(
        raw_test
    )

    X_raw = test_df[
        CHANNELS
    ]

    y = test_df[
        TARGET
    ].astype(str).to_numpy()

    # --------------------------------------------------------
    # TRANSFORM TEST SAMPLES
    # --------------------------------------------------------

    preprocessor = anomaly_model[
        "preprocessor"
    ]

    scaler = anomaly_model[
        "scaler"
    ]

    profiles = anomaly_model[
        "profiles"
    ]

    X_features = preprocessor.transform(
        X_raw
    )

    X_scaled = scaler.transform(
        X_features
    )

    # --------------------------------------------------------
    # CALCULATE SCORES PER MEDICINE
    # --------------------------------------------------------

    scores_by_medicine = {}

    print("\nCalculating anomaly scores...")

    for medicine in sorted(
        np.unique(y)
    ):

        if medicine not in profiles:

            print(
                f"Skipping {medicine}: "
                "no training reference profile."
            )

            continue

        mask = (
            y == medicine
        )

        X_medicine = X_scaled[
            mask
        ]

        profile = profiles[
            medicine
        ]

        scores = calculate_mahalanobis_scores(
            X_medicine,
            profile["mean"],
            profile["precision"]
        )

        scores_by_medicine[medicine] = scores

    if not scores_by_medicine:

        raise ValueError(
            "No anomaly scores available for calibration."
        )

    # --------------------------------------------------------
    # VALIDATE PERCENTILES
    # --------------------------------------------------------

    genuine_percentile = float(
        ANOMALY_GENUINE_PERCENTILE
    )

    review_percentile = float(
        ANOMALY_REVIEW_PERCENTILE
    )

    if not (
        0 < genuine_percentile
        < review_percentile
        <= 100
    ):

        raise ValueError(
            "Invalid anomaly percentiles. "
            "Expected 0 < genuine percentile "
            "< review percentile <= 100."
        )

    # --------------------------------------------------------
    # CALCULATE THRESHOLDS
    # --------------------------------------------------------

    thresholds = {}

    print("\nMedicine-specific thresholds")

    print("-" * 70)

    for medicine, scores in scores_by_medicine.items():

        scores = np.asarray(
            scores,
            dtype=float
        )

        if len(scores) == 0:
            continue

        genuine_limit = float(
            np.percentile(
                scores,
                genuine_percentile
            )
        )

        review_limit = float(
            np.percentile(
                scores,
                review_percentile
            )
        )

        thresholds[medicine] = {

            "genuine_limit": genuine_limit,

            "review_limit": review_limit,

            "n_calibration_samples": int(
                len(scores)
            ),

            "genuine_percentile": genuine_percentile,

            "review_percentile": review_percentile
        }

        print(
            f"{medicine:<20}"
            f"Genuine: {genuine_limit:.4f} | "
            f"Review: {review_limit:.4f} | "
            f"Samples: {len(scores)}"
        )

    # --------------------------------------------------------
    # SAVE THRESHOLDS
    # --------------------------------------------------------

    artifact = {

        "version": MODEL_VERSION,

        "channels": tuple(CHANNELS),

        "calibration_unit": "held_out_physical_sample",

        "thresholds": thresholds
    }

    Path(ANOMALY_THRESHOLD_PATH).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        artifact,
        ANOMALY_THRESHOLD_PATH
    )

    # --------------------------------------------------------
    # SAVE CALIBRATION SCORES
    # --------------------------------------------------------

    Path(RESULTS_DIR).mkdir(
        parents=True,
        exist_ok=True
    )

    rows = []

    for medicine, scores in scores_by_medicine.items():

        limits = thresholds[
            medicine
        ]

        for score in scores:

            rows.append({

                "medicine": medicine,

                "anomaly_score": float(
                    score
                ),

                "genuine_limit": limits[
                    "genuine_limit"
                ],

                "review_limit": limits[
                    "review_limit"
                ]
            })

    scores_path = (
        Path(RESULTS_DIR)
        / "anomaly_calibration_scores.csv"
    )

    pd.DataFrame(rows).to_csv(
        scores_path,
        index=False
    )

    print(
        f"\nThresholds saved: {ANOMALY_THRESHOLD_PATH}"
    )

    print(
        f"Calibration scores saved: {scores_path}"
    )

    return artifact


if __name__ == "__main__":

    calibrate_anomaly_thresholds()