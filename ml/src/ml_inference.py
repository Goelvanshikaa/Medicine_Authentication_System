
"""
AS7343 medicine authentication using ONE aggregated reading.

The frontend collects 100 sensor readings and calculates the
channel-wise median. This module receives only that one median row.

SHAP explains the medicine classifier's predicted probability.
It does NOT explain the Mahalanobis anomaly score.
"""

from pathlib import Path
import logging

import joblib
import numpy as np
import pandas as pd

try:
    from .config import (
        CHANNELS,
        CLASSIFIER_PATH,
        MODEL_DIR,
        TRAIN_PATH,
        CLASSIFIER_CONFIDENCE_THRESHOLD,
        CLASSIFICATION_LOW_THRESHOLD,
        CLASSIFICATION_HIGH_THRESHOLD,
        GENUINE,
        SUSPICIOUS,
    )
except ImportError:
    from config import (
        CHANNELS,
        CLASSIFIER_PATH,
        MODEL_DIR,
        TRAIN_PATH,
        CLASSIFIER_CONFIDENCE_THRESHOLD,
        CLASSIFICATION_LOW_THRESHOLD,
        CLASSIFICATION_HIGH_THRESHOLD,
        GENUINE,
        SUSPICIOUS,
    )


logger = logging.getLogger(__name__)

MODEL_DIR = Path(MODEL_DIR)
TRAIN_PATH = Path(TRAIN_PATH)

ANOMALY_MODEL_PATH = MODEL_DIR / "anomaly_model.joblib"
ANOMALY_THRESHOLD_PATH = MODEL_DIR / "anomaly_thresholds.joblib"

SHAP_BACKGROUND_SIZE = 30
SHAP_TOP_CHANNELS = 5

_classifier = None
_anomaly_package = None
_anomaly_thresholds = None
_shap_background = None


# ============================================================
# LOAD MODELS
# ============================================================

def load_models(force_reload=False):
    global _classifier
    global _anomaly_package
    global _anomaly_thresholds

    if (
        not force_reload
        and _classifier is not None
        and _anomaly_package is not None
        and _anomaly_thresholds is not None
    ):
        return (
            _classifier,
            _anomaly_package,
            _anomaly_thresholds,
        )

    paths = {
        "Classifier": Path(CLASSIFIER_PATH),
        "Anomaly model": ANOMALY_MODEL_PATH,
        "Anomaly thresholds": ANOMALY_THRESHOLD_PATH,
    }

    for name, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"{name} not found: {path}. "
                "Train and calibrate the models first."
            )

    _classifier = joblib.load(CLASSIFIER_PATH)
    _anomaly_package = joblib.load(ANOMALY_MODEL_PATH)
    _anomaly_thresholds = joblib.load(ANOMALY_THRESHOLD_PATH)

    if not hasattr(_classifier, "predict_proba"):
        raise ValueError("Classifier must support predict_proba().")

    required_keys = [
        "preprocessor",
        "imputer",
        "medicine_profiles",
        "channels",
    ]

    missing = [
        key for key in required_keys
        if key not in _anomaly_package
    ]

    if missing:
        raise ValueError(
            f"Anomaly model missing keys: {missing}. "
            "Rerun anomaly_training.py."
        )

    if "profiles" not in _anomaly_thresholds:
        raise ValueError(
            "Invalid threshold package. "
            "Expected a 'profiles' dictionary."
        )

    saved_channels = list(_anomaly_package["channels"])

    if saved_channels != list(CHANNELS):
        raise ValueError(
            "Channel mismatch between config.py and anomaly_model.joblib.\n"
            f"Configured: {list(CHANNELS)}\n"
            f"Saved: {saved_channels}"
        )

    logger.info("AS7343 inference models loaded.")

    return (
        _classifier,
        _anomaly_package,
        _anomaly_thresholds,
    )


# ============================================================
# VALIDATE ONE AGGREGATED READING
# ============================================================

def prepare_aggregated_reading(reading):
    """
    Convert one aggregated reading into a one-row DataFrame.
    Multirow input is deliberately rejected.
    """

    if isinstance(reading, pd.DataFrame):
        if len(reading) != 1:
            raise ValueError(
                "Inference accepts exactly ONE aggregated reading."
            )
        df = reading.copy()

    elif isinstance(reading, dict):
        df = pd.DataFrame([reading])

    else:
        array = np.asarray(reading, dtype=float)

        if array.ndim != 1:
            raise ValueError(
                "Expected one aggregated reading, not multiple measurements."
            )

        if len(array) != len(CHANNELS):
            raise ValueError(
                f"Expected {len(CHANNELS)} channel values, "
                f"received {len(array)}."
            )

        df = pd.DataFrame([array], columns=CHANNELS)

    missing = [
        channel for channel in CHANNELS
        if channel not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing AS7343 channels: {missing}")

    df = df[CHANNELS].copy()

    for channel in CHANNELS:
        df[channel] = pd.to_numeric(
            df[channel],
            errors="coerce",
        )

    values = df.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Aggregated reading contains missing, non-numeric, "
            "or infinite values."
        )

    if np.any(values < 0):
        raise ValueError("Spectral channel values cannot be negative.")

    if np.any(values.sum(axis=1) <= 0):
        raise ValueError(
            "Aggregated reading must have positive total spectral intensity."
        )

    return df


# ============================================================
# CLASSIFICATION
# ============================================================

def classify_reading(df, classifier):
    probabilities = classifier.predict_proba(df[CHANNELS])[0]
    classes = list(classifier.classes_)

    best_index = int(np.argmax(probabilities))
    medicine = str(classes[best_index])
    confidence = float(probabilities[best_index])

    probability_dict = {
        str(label): float(probability)
        for label, probability in zip(classes, probabilities)
    }

    if confidence >= CLASSIFICATION_HIGH_THRESHOLD:
        classification_status = "HIGH_CONFIDENCE"
    elif confidence >= CLASSIFICATION_LOW_THRESHOLD:
        classification_status = "MODERATE_CONFIDENCE"
    else:
        classification_status = "LOW_CONFIDENCE"

    accepted = confidence >= CLASSIFIER_CONFIDENCE_THRESHOLD

    return {
        "medicine": medicine,
        "classification_confidence": confidence,
        "classification_status": classification_status,
        "classification_accepted": bool(accepted),
        "classification_probabilities": probability_dict,
        "predicted_class_index": best_index,
    }


# ============================================================
# SHAP BACKGROUND DATA
# ============================================================

def load_shap_background():
    """
    Load the training split and construct sample-level median rows.

    This is important because inference receives one median row
    representing a physical sample, not an individual measurement.
    """

    global _shap_background

    if _shap_background is not None:
        return _shap_background

    if not TRAIN_PATH.exists():
        raise FileNotFoundError(
            f"SHAP background training file not found: {TRAIN_PATH}"
        )

    training_df = pd.read_csv(TRAIN_PATH)

    missing = [
        channel for channel in CHANNELS
        if channel not in training_df.columns
    ]

    if missing:
        raise ValueError(
            f"Training data is missing SHAP channels: {missing}"
        )

    if "sample_id" in training_df.columns:
        background = (
            training_df.groupby("sample_id")[CHANNELS]
            .median()
            .reset_index(drop=True)
        )
    else:
        # Fallback for a training file without sample_id.
        # This uses individual rows, so sample-level background
        # is preferred and should be retained in the training split.
        background = training_df[CHANNELS].copy()

    background = background.replace(
        [np.inf, -np.inf],
        np.nan,
    ).dropna()

    if background.empty:
        raise ValueError("No valid SHAP background rows were found.")

    background = background.sample(
        n=min(SHAP_BACKGROUND_SIZE, len(background)),
        random_state=42,
    )

    _shap_background = background[CHANNELS].reset_index(drop=True)

    return _shap_background


# ============================================================
# PER-SCAN SHAP EXPLANATION
# ============================================================

def explain_classification_with_shap(
    df,
    classifier,
    predicted_class_index,
    predicted_medicine,
):
    """
    Explain the predicted medicine probability for one scan.

    Positive SHAP value:
        Pushes the predicted medicine probability upward.

    Negative SHAP value:
        Pushes the predicted medicine probability downward.

    SHAP values are probability contributions, not anomaly scores.
    """

    try:
        import shap

        background = load_shap_background()

        def predict_probabilities(values):
            values_df = pd.DataFrame(
                values,
                columns=CHANNELS,
            )
            return classifier.predict_proba(values_df)

        explainer = shap.Explainer(
            predict_probabilities,
            background,
            algorithm="permutation",
            feature_names=CHANNELS,
        )

        explanation = explainer(
            df[CHANNELS],
            max_evals=(2 * len(CHANNELS)) + 1,
        )

        values = np.asarray(explanation.values)

        if values.ndim == 3:
            # Shape: samples x features x classes
            shap_values = values[0, :, predicted_class_index]
        elif values.ndim == 2:
            # Shape: samples x features
            shap_values = values[0]
        else:
            raise ValueError(
                f"Unexpected SHAP output shape: {values.shape}"
            )

        if len(shap_values) != len(CHANNELS):
            raise ValueError("SHAP output does not match channel count.")

        channel_results = []

        for channel, value in zip(CHANNELS, shap_values):
            value = float(value)

            channel_results.append({
                "channel": channel,
                "shap_value": value,
                "contribution": (
                    "positive" if value > 0
                    else "negative" if value < 0
                    else "neutral"
                ),
                "importance": abs(value),
            })

        channel_results.sort(
            key=lambda item: item["importance"],
            reverse=True,
        )

        top_channels = channel_results[:SHAP_TOP_CHANNELS]

        if top_channels:
            strongest = top_channels[0]

            direction = (
                "increased"
                if strongest["shap_value"] > 0
                else "decreased"
            )

            summary = (
                f"{strongest['channel']} had the strongest contribution "
                f"and {direction} the predicted probability of "
                f"{predicted_medicine}."
            )
        else:
            summary = "No dominant spectral channel was identified."

        return {
            "method": "SHAP",
            "explains": "medicine_classification",
            "predicted_medicine": predicted_medicine,
            "status": "AVAILABLE",
            "top_channels": top_channels,
        }, summary

    except Exception as error:
        logger.exception("SHAP explanation could not be generated.")

        return {
            "method": "SHAP",
            "explains": "medicine_classification",
            "predicted_medicine": predicted_medicine,
            "status": "UNAVAILABLE",
            "reason": str(error),
            "top_channels": [],
        }, (
            "SHAP explanation is unavailable for this scan. "
            "The medicine prediction was still generated."
        )


# ============================================================
# ANOMALY SCORING
# ============================================================

def calculate_anomaly_score(df, medicine, anomaly_package):
    profiles = anomaly_package["medicine_profiles"]

    if medicine not in profiles:
        return None

    profile = profiles[medicine]

    features = anomaly_package["preprocessor"].transform(
        df[CHANNELS]
    )

    features = anomaly_package["imputer"].transform(features)

    scaled_features = profile["scaler"].transform(features)

    scores = profile["covariance"].mahalanobis(scaled_features)

    score = float(np.asarray(scores).reshape(-1)[0])

    if not np.isfinite(score):
        raise ValueError("Anomaly model generated an invalid score.")

    return score


# ============================================================
# ANOMALY INTERPRETATION
# ============================================================

def interpret_anomaly(medicine, anomaly_score, threshold_package):
    thresholds = threshold_package["profiles"]

    if medicine not in thresholds:
        return {
            "anomaly_status": "INSUFFICIENT_REFERENCE_DATA",
            "anomaly_score": anomaly_score,
            "genuine_threshold": None,
            "counterfeit_threshold": None,
        }

    medicine_thresholds = thresholds[medicine]

    genuine_threshold = float(
        medicine_thresholds["genuine_threshold"]
    )

    counterfeit_threshold = float(
        medicine_thresholds["counterfeit_threshold"]
    )

    if anomaly_score <= genuine_threshold:
        status = "WITHIN_GENUINE_REFERENCE_RANGE"
    elif anomaly_score <= counterfeit_threshold:
        status = "ABOVE_GENUINE_REFERENCE_RANGE"
    else:
        status = "EXTREME_ANOMALY"

    return {
        "anomaly_status": status,
        "anomaly_score": float(anomaly_score),
        "genuine_threshold": genuine_threshold,
        "counterfeit_threshold": counterfeit_threshold,
    }


# ============================================================
# TEXT EXPLANATION
# ============================================================

def build_explanation(classification, anomaly):
    explanation = [
        f"Predicted medicine: {classification['medicine']}.",
        (
            "Classification confidence: "
            f"{classification['classification_confidence']:.2%}."
        ),
    ]

    if not classification["classification_accepted"]:
        explanation.append(
            "Classification confidence is below the configured "
            "acceptance threshold."
        )

    if anomaly["anomaly_status"] == "WITHIN_GENUINE_REFERENCE_RANGE":
        explanation.append(
            "The spectral reading is within the genuine reference range."
        )
    elif anomaly["anomaly_status"] == "ABOVE_GENUINE_REFERENCE_RANGE":
        explanation.append(
            "The spectral reading is above the genuine reference boundary."
        )
    elif anomaly["anomaly_status"] == "EXTREME_ANOMALY":
        explanation.append(
            "The spectral reading has an extreme anomaly score."
        )
    else:
        explanation.append(
            "No calibrated anomaly threshold is available for this medicine."
        )

    return explanation


# ============================================================
# MAIN AUTHENTICATION FUNCTION
# ============================================================

def authenticate_scan(reading):
    """
    Authenticate exactly ONE aggregated AS7343 reading.
    """

    classifier, anomaly_package, threshold_package = load_models()

    df = prepare_aggregated_reading(reading)

    classification = classify_reading(df, classifier)
    medicine = classification["medicine"]

    anomaly_score = calculate_anomaly_score(
        df,
        medicine,
        anomaly_package,
    )

    if anomaly_score is None:
        anomaly = {
            "anomaly_status": "INSUFFICIENT_REFERENCE_DATA",
            "anomaly_score": None,
            "genuine_threshold": None,
            "counterfeit_threshold": None,
        }
    else:
        anomaly = interpret_anomaly(
            medicine,
            anomaly_score,
            threshold_package,
        )

    if not classification["classification_accepted"]:
        final_status = "UNCERTAIN"
    elif anomaly["anomaly_status"] == "WITHIN_GENUINE_REFERENCE_RANGE":
        final_status = GENUINE
    elif anomaly["anomaly_status"] == "INSUFFICIENT_REFERENCE_DATA":
        final_status = "INSUFFICIENT_REFERENCE_DATA"
    else:
        final_status = SUSPICIOUS

    shap_explanation, shap_summary = explain_classification_with_shap(
        df=df,
        classifier=classifier,
        predicted_class_index=classification["predicted_class_index"],
        predicted_medicine=medicine,
    )

    narrative = build_explanation(classification, anomaly)

    return {
        "medicine": medicine,
        "classification_confidence": classification[
            "classification_confidence"
        ],
        "classification_status": classification[
            "classification_status"
        ],
        "classification_probabilities": classification[
            "classification_probabilities"
        ],
        "anomaly_status": anomaly["anomaly_status"],
        "anomaly_score": anomaly["anomaly_score"],
        "genuine_threshold": anomaly["genuine_threshold"],
        "counterfeit_threshold": anomaly["counterfeit_threshold"],
        "final_status": final_status,
        "explainability": {
            "summary": shap_summary,
            "narrative": narrative,
            "classification": shap_explanation,
            "anomaly": {
                "method": "Mahalanobis distance",
                "explains": "distance_from_genuine_reference",
                "status": "NOT_EXPLAINED_BY_SHAP",
            },
        },
        "input_type": "single_aggregated_reading",
    }


if __name__ == "__main__":
    example_reading = {
        channel: 500.0
        for channel in CHANNELS
    }

    try:
        result = authenticate_scan(example_reading)
        print("\nAuthentication result:")
        for key, value in result.items():
            print(f"{key}: {value}")
    except Exception as error:
        print("\nInference test failed:", str(error))
