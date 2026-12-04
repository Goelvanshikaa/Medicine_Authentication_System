import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from functools import lru_cache

from .config import (
    CHANNELS,
    CLASSIFIER_PATH,
    ANOMALY_MODEL_PATH,
    ANOMALY_THRESHOLD_PATH,
    MIN_CLASSIFICATION_CONFIDENCE,
    MIN_CLASSIFICATION_MARGIN,
    GENUINE,
    SUSPICIOUS,
    UNCERTAIN
)

from .anomaly_training import (
    calculate_mahalanobis_scores
)


MODEL_VERSION = "5.0"
FEATURE_VERSION = "AS7343_ENGINEERED_V1"


# ============================================================
# LOAD MODELS
# ============================================================

@lru_cache(maxsize=1)
def load_models():

    paths = {
        "classifier": CLASSIFIER_PATH,
        "anomaly": ANOMALY_MODEL_PATH,
        "thresholds": ANOMALY_THRESHOLD_PATH
    }

    for name, path in paths.items():

        if not Path(path).exists():

            raise FileNotFoundError(
                f"{name} artifact not found: {path}"
            )

    classifier_artifact = joblib.load(
        CLASSIFIER_PATH
    )

    anomaly_artifact = joblib.load(
        ANOMALY_MODEL_PATH
    )

    threshold_artifact = joblib.load(
        ANOMALY_THRESHOLD_PATH
    )

    # --------------------------------------------------------
    # VERSION VALIDATION
    # --------------------------------------------------------

    if classifier_artifact.get("version") != MODEL_VERSION:

        raise ValueError(
            "Classifier model version mismatch."
        )

    if anomaly_artifact.get("version") != MODEL_VERSION:

        raise ValueError(
            "Anomaly model version mismatch."
        )

    if threshold_artifact.get("version") != MODEL_VERSION:

        raise ValueError(
            "Threshold model version mismatch."
        )

    # --------------------------------------------------------
    # FEATURE VERSION VALIDATION
    # --------------------------------------------------------

    if (
        classifier_artifact.get("feature_version")
        != FEATURE_VERSION
    ):

        raise ValueError(
            "Classifier feature version mismatch."
        )

    if (
        anomaly_artifact.get("feature_version")
        != FEATURE_VERSION
    ):

        raise ValueError(
            "Anomaly feature version mismatch."
        )

    # --------------------------------------------------------
    # CHANNEL VALIDATION
    # --------------------------------------------------------

    expected_channels = tuple(
        CHANNELS
    )

    if tuple(
        classifier_artifact["channels"]
    ) != expected_channels:

        raise ValueError(
            "Classifier channel order does not match config.py."
        )

    if tuple(
        anomaly_artifact["channels"]
    ) != expected_channels:

        raise ValueError(
            "Anomaly channel order does not match config.py."
        )

    if tuple(
        threshold_artifact["channels"]
    ) != expected_channels:

        raise ValueError(
            "Threshold channel order does not match config.py."
        )

    # --------------------------------------------------------
    # TRAINING/CALIBRATION UNIT VALIDATION
    # --------------------------------------------------------

    if (
        anomaly_artifact.get("training_unit")
        != "physical_sample_median"
    ):

        raise ValueError(
            "Anomaly model was not trained on physical-sample medians."
        )

    if (
        threshold_artifact.get("calibration_unit")
        != "held_out_physical_sample"
    ):

        raise ValueError(
            "Thresholds were not calibrated on held-out physical samples."
        )

    return {

        "classifier": classifier_artifact["model"],

        "anomaly": anomaly_artifact,

        "thresholds": threshold_artifact["thresholds"]
    }


# ============================================================
# INPUT VALIDATION
# ============================================================

def prepare_aggregated_reading(reading):
    """
    Accepts ONE already-aggregated AS7343 reading.

    Does not aggregate multiple readings.

    Expected:
        {
            "F2_425": 125.5,
            ...
            "VIS": 500.0
        }
    """

    if isinstance(reading, list):

        raise ValueError(
            "Expected one aggregated reading, "
            "not a list of individual readings."
        )

    if isinstance(reading, pd.DataFrame):

        if len(reading) != 1:

            raise ValueError(
                "Inference DataFrame must contain exactly one row."
            )

        reading = reading.iloc[0].to_dict()

    if not isinstance(reading, dict):

        raise TypeError(
            "Input must be a dictionary or one-row DataFrame."
        )

    missing = [
        channel
        for channel in CHANNELS
        if channel not in reading
    ]

    if missing:

        raise ValueError(
            f"Missing AS7343 channels: {missing}"
        )

    values = {}

    for channel in CHANNELS:

        try:

            value = float(
                reading[channel]
            )

        except (TypeError, ValueError):

            raise ValueError(
                f"Invalid value for {channel}: "
                f"{reading[channel]}"
            )

        if not np.isfinite(value):

            raise ValueError(
                f"Non-finite value in channel {channel}."
            )

        values[channel] = value

    return pd.DataFrame(
        [values],
        columns=list(CHANNELS)
    )


# ============================================================
# CLASSIFICATION
# ============================================================

def classify_reading(X):

    models = load_models()

    classifier = models[
        "classifier"
    ]

    probabilities = classifier.predict_proba(
        X
    )[0]

    classes = classifier.named_steps[
        "classifier"
    ].classes_

    sorted_indices = np.argsort(
        probabilities
    )[::-1]

    top_index = sorted_indices[0]

    predicted_medicine = str(
        classes[top_index]
    )

    confidence = float(
        probabilities[top_index]
    )

    if len(sorted_indices) > 1:

        second_confidence = float(
            probabilities[sorted_indices[1]]
        )

    else:

        second_confidence = 0.0

    margin = (
        confidence - second_confidence
    )

    accepted = (
        confidence >= MIN_CLASSIFICATION_CONFIDENCE
        and margin >= MIN_CLASSIFICATION_MARGIN
    )

    return {

        "medicine": predicted_medicine,

        "confidence": confidence,

        "second_best_confidence": second_confidence,

        "margin": float(margin),

        "accepted": bool(accepted),

        "status": (
            "CLASSIFIED"
            if accepted
            else UNCERTAIN
        ),

        "probabilities": {

            str(classes[i]): float(
                probabilities[i]
            )

            for i in range(
                len(classes)
            )
        }
    }


# ============================================================
# ANOMALY SCORE
# ============================================================

def calculate_anomaly_score(
    X,
    medicine
):

    models = load_models()

    anomaly_model = models[
        "anomaly"
    ]

    profiles = anomaly_model[
        "profiles"
    ]

    if medicine not in profiles:

        return None

    preprocessor = anomaly_model[
        "preprocessor"
    ]

    scaler = anomaly_model[
        "scaler"
    ]

    # Apply the same feature transformations as training.
    features = preprocessor.transform(
        X
    )

    # Apply the same scaler as training.
    scaled_features = scaler.transform(
        features
    )

    profile = profiles[
        medicine
    ]

    score = calculate_mahalanobis_scores(

        scaled_features,

        profile["mean"],

        profile["precision"]

    )[0]

    return float(score)


# ============================================================
# ANOMALY STATUS
# ============================================================

def determine_anomaly_status(
    score,
    medicine
):

    if score is None:

        return {

            "status": "INSUFFICIENT_REFERENCE_DATA",

            "severity": None,

            "genuine_limit": None,

            "review_limit": None
        }

    models = load_models()

    thresholds = models[
        "thresholds"
    ]

    if medicine not in thresholds:

        return {

            "status": "INSUFFICIENT_REFERENCE_DATA",

            "severity": None,

            "genuine_limit": None,

            "review_limit": None
        }

    limits = thresholds[
        medicine
    ]

    genuine_limit = float(
        limits["genuine_limit"]
    )

    review_limit = float(
        limits["review_limit"]
    )

    if score <= genuine_limit:

        status = GENUINE

        severity = "NORMAL"

    else:

        status = SUSPICIOUS

        if score > review_limit:

            severity = "HIGH"

        else:

            severity = "ELEVATED"

    return {

        "status": status,

        "severity": severity,

        "genuine_limit": genuine_limit,

        "review_limit": review_limit
    }


# ============================================================
# FINAL DECISION
# ============================================================

def determine_final_status(
    classification_result,
    anomaly_result
):

    # Low classification confidence means uncertain.
    if classification_result["status"] != "CLASSIFIED":

        return UNCERTAIN

    # No reference profile means no reliable authentication.
    if (
        anomaly_result["status"]
        == "INSUFFICIENT_REFERENCE_DATA"
    ):

        return UNCERTAIN

    # Anomaly detector flags the sample.
    if anomaly_result["status"] == SUSPICIOUS:

        return SUSPICIOUS

    # Both classifier and anomaly detector accept it.
    if anomaly_result["status"] == GENUINE:

        return GENUINE

    return UNCERTAIN


# ============================================================
# MAIN AUTHENTICATION FUNCTION
# ============================================================

def authenticate_scan(reading):
    """
    Main inference function.

    Receives one already-aggregated AS7343 reading.

    Processing:
        1. Validate the aggregated reading.
        2. Classify medicine using RBF SVM.
        3. Calculate medicine-specific anomaly score.
        4. Compare against calibrated thresholds.
        5. Generate final status.

    No aggregation is performed here.
    """

    # Load trained models.
    load_models()

    # Validate the one aggregated reading.
    X = prepare_aggregated_reading(
        reading
    )

    # --------------------------------------------------------
    # CLASSIFICATION
    # --------------------------------------------------------

    classification_result = classify_reading(
        X
    )

    predicted_medicine = classification_result[
        "medicine"
    ]

    # --------------------------------------------------------
    # ANOMALY DETECTION
    # --------------------------------------------------------

    anomaly_score = calculate_anomaly_score(
        X,
        predicted_medicine
    )

    anomaly_result = determine_anomaly_status(
        anomaly_score,
        predicted_medicine
    )

    # --------------------------------------------------------
    # FINAL DECISION
    # --------------------------------------------------------

    final_status = determine_final_status(
        classification_result,
        anomaly_result
    )

    # --------------------------------------------------------
    # RESPONSE
    # --------------------------------------------------------

    return {

        "medicine": predicted_medicine,

        "classification_confidence": round(
            classification_result["confidence"],
            4
        ),

        "classification_margin": round(
            classification_result["margin"],
            4
        ),

        "classification_status": classification_result[
            "status"
        ],

        "class_probabilities": classification_result[
            "probabilities"
        ],

        "anomaly_score": (
            round(anomaly_score, 4)
            if anomaly_score is not None
            else None
        ),

        "anomaly_status": anomaly_result[
            "status"
        ],

        "anomaly_severity": anomaly_result[
            "severity"
        ],

        "genuine_limit": anomaly_result[
            "genuine_limit"
        ],

        "review_limit": anomaly_result[
            "review_limit"
        ],

        "final_status": final_status,

        "counterfeit_detection": (
            "NOT_ESTABLISHED_WITH_CURRENT_DATASET"
        ),

        "scan_data": {

            channel: float(
                X.iloc[0][channel]
            )

            for channel in CHANNELS
        },

        "explainability": {

            "classification_method": "RBF_SVM",

            "feature_engineering": FEATURE_VERSION,

            "anomaly_method": (
                "MEDICINE_SPECIFIC_MAHALANOBIS_DISTANCE"
            ),

            "covariance_method": "LEDOIT_WOLF",

            "training_unit": "PHYSICAL_SAMPLE_MEDIAN",

            "inference_input": "ALREADY_AGGREGATED_READING"
        }
    }


# ============================================================
# LOCAL TEST
# ============================================================

if __name__ == "__main__":

    example_reading = {

        channel: 500.0

        for channel in CHANNELS
    }

    result = authenticate_scan(
        example_reading
    )

    import json

    print(
        json.dumps(
            result,
            indent=4
        )
    )