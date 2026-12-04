import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

from .config import (
    CHANNELS,
    TARGET,
    TRAIN_PATH,
    ANOMALY_MODEL_PATH,
    RANDOM_STATE
)

from .preprocessing import (
    AS7343Preprocessor,
    aggregate_samples
)


MODEL_VERSION = "5.0"
FEATURE_VERSION = "AS7343_ENGINEERED_V1"


# ============================================================
# MAHALANOBIS DISTANCE
# ============================================================

def calculate_mahalanobis_scores(
    X,
    mean,
    precision
):
    """
    Calculate Mahalanobis distance for each sample.

    Distance is calculated using the medicine-specific
    covariance profile.
    """

    differences = X - mean

    squared_distances = np.einsum(
        "ij,jk,ik->i",
        differences,
        precision,
        differences
    )

    squared_distances = np.maximum(
        squared_distances,
        0
    )

    return np.sqrt(
        squared_distances
    )


# ============================================================
# TRAIN ANOMALY MODEL
# ============================================================

def train_anomaly_model():

    print("\nLoading training dataset...")

    if not Path(TRAIN_PATH).exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_PATH}"
        )

    raw_train = pd.read_csv(
        TRAIN_PATH
    )

    # --------------------------------------------------------
    # AGGREGATE PHYSICAL SAMPLES
    # --------------------------------------------------------

    print("\nAggregating physical samples...")

    train_df = aggregate_samples(
        raw_train
    )

    print(
        f"Physical samples: {len(train_df)}"
    )

    X_raw = train_df[
        CHANNELS
    ]

    y = train_df[
        TARGET
    ].astype(str)

    # --------------------------------------------------------
    # FEATURE ENGINEERING
    # --------------------------------------------------------

    print("\nExtracting spectral features...")

    preprocessor = AS7343Preprocessor()

    X_features = preprocessor.fit_transform(
        X_raw
    )

    # --------------------------------------------------------
    # STANDARDIZATION
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X_features
    )

    # --------------------------------------------------------
    # MEDICINE-SPECIFIC PROFILES
    # --------------------------------------------------------

    profiles = {}

    print("\nBuilding reference profiles...")

    for medicine in sorted(
        y.unique()
    ):

        mask = (
            y.to_numpy() == medicine
        )

        X_medicine = X_scaled[
            mask
        ]

        if len(X_medicine) < 2:

            print(
                f"Skipping {medicine}: fewer than two samples."
            )

            continue

        covariance_model = LedoitWolf().fit(
            X_medicine
        )

        mean = covariance_model.location_

        covariance = covariance_model.covariance_

        precision = covariance_model.precision_

        profiles[medicine] = {

            "mean": mean,

            "covariance": covariance,

            "precision": precision,

            "n_samples": int(
                len(X_medicine)
            )
        }

        print(
            f"{medicine}: {len(X_medicine)} samples"
        )

    if not profiles:

        raise ValueError(
            "No medicine reference profiles could be created."
        )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    artifact = {

        "version": MODEL_VERSION,

        "feature_version": FEATURE_VERSION,

        "channels": tuple(CHANNELS),

        "training_unit": "physical_sample_median",

        "preprocessor": preprocessor,

        "scaler": scaler,

        "profiles": profiles
    }

    Path(ANOMALY_MODEL_PATH).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        artifact,
        ANOMALY_MODEL_PATH
    )

    print(
        f"\nAnomaly model saved: {ANOMALY_MODEL_PATH}"
    )

    return artifact


if __name__ == "__main__":

    train_anomaly_model()