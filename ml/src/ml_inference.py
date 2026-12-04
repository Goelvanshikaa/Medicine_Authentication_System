
"""
AS7343 Medicine Authentication using ONE aggregated reading.

Frontend:
    Collects 100 sensor readings.
    Calculates channel-wise median.
    Sends one aggregated row to the backend.

ML:
    1. Classifies the medicine.
    2. Calculates medicine-specific Mahalanobis anomaly score.
    3. Converts the score into a normalized 0-100 anomaly index.
    4. Generates SHAP explanations for classification only.

ANOMALY MODEL:
    Version: 3.0
    Training unit: physical_sample_median
    Calibration unit: physical_sample_leave_one_out
    Scoring method: leave_one_physical_sample_out

IMPORTANT:
    anomaly_percentage is an anomaly index, NOT counterfeit probability.
    SHAP explains classifier probabilities, NOT Mahalanobis scores.
"""

import sys
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# SUPPORT LEGACY CLASSIFIER PICKLE IMPORTS
# ============================================================

# Project structure:
# Medicine_Authentication_System/
#   ml/
#     src/
#       ml_inference.py

ML_PACKAGE_ROOT = Path(__file__).resolve().parents[1]

# Allows older joblib files referencing src.* to resolve.
if str(ML_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_PACKAGE_ROOT))


# ============================================================
# IMPORT CONFIGURATION
# ============================================================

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


# ============================================================
# CONFIGURATION
# ============================================================

logger = logging.getLogger(__name__)

MODEL_DIR = Path(MODEL_DIR)
TRAIN_PATH = Path(TRAIN_PATH)

ANOMALY_MODEL_PATH = MODEL_DIR / "anomaly_model.joblib"
ANOMALY_THRESHOLD_PATH = MODEL_DIR / "anomaly_thresholds.joblib"

SHAP_BACKGROUND_SIZE = 30
SHAP_TOP_CHANNELS = 5

# Version 3.0: physical-sample median approach
EXPECTED_ANOMALY_VERSION = "4.0"

EXPECTED_ANOMALY_TRAINING_UNIT = (
    "physical_sample_median"
)

EXPECTED_ANOMALY_CALIBRATION_UNIT = (
    "physical_sample_leave_one_out"
)

EXPECTED_ANOMALY_SCORING_METHOD = (
    "leave_one_physical_sample_out"
)


# ============================================================
# CACHED MODELS
# ============================================================

_classifier = None
_anomaly_package = None
_anomaly_thresholds = None
_shap_background = None


# ============================================================
# LOAD MODELS
# ============================================================

def load_models(force_reload=False):
    """
    Load classifier, anomaly model and threshold package.

    Validates compatibility with anomaly model version 3.0.
    """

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

    # --------------------------------------------------------
    # Load saved models
    # --------------------------------------------------------

    _classifier = joblib.load(CLASSIFIER_PATH)

    _anomaly_package = joblib.load(
        ANOMALY_MODEL_PATH
    )

    _anomaly_thresholds = joblib.load(
        ANOMALY_THRESHOLD_PATH
    )

    # --------------------------------------------------------
    # Validate classifier
    # --------------------------------------------------------

    if not hasattr(_classifier, "predict_proba"):

        raise ValueError(
            "Classifier must support predict_proba()."
        )

    # --------------------------------------------------------
    # Validate anomaly package structure
    # --------------------------------------------------------

    required_keys = [
        "preprocessor",
        "imputer",
        "medicine_profiles",
        "channels",
        "feature_names",
        "version",
        "sensor",
        "training_unit",
        "calibration_unit",
    ]

    missing = [
        key for key in required_keys
        if key not in _anomaly_package
    ]

    if missing:

        raise ValueError(
            f"Anomaly model is missing keys: {missing}"
        )

    # --------------------------------------------------------
    # Validate sensor
    # --------------------------------------------------------

    if _anomaly_package["sensor"] != "AS7343":

        raise ValueError(
            "Loaded anomaly model is not an AS7343 model."
        )

    # --------------------------------------------------------
    # Validate version
    # --------------------------------------------------------

    if (
        str(_anomaly_package["version"])
        != EXPECTED_ANOMALY_VERSION
    ):

        raise ValueError(
            "Incompatible anomaly model version. "
            f"Expected {EXPECTED_ANOMALY_VERSION}, "
            f"received {_anomaly_package['version']}."
        )

    # --------------------------------------------------------
    # Validate training unit
    # --------------------------------------------------------

    if (
        _anomaly_package["training_unit"]
        != EXPECTED_ANOMALY_TRAINING_UNIT
    ):

        raise ValueError(
            "Incompatible anomaly training unit. "
            f"Expected {EXPECTED_ANOMALY_TRAINING_UNIT}, "
            f"received {_anomaly_package['training_unit']}."
        )

    # --------------------------------------------------------
    # Validate calibration unit
    # --------------------------------------------------------

    if (
        _anomaly_package["calibration_unit"]
        != EXPECTED_ANOMALY_CALIBRATION_UNIT
    ):

        raise ValueError(
            "Incompatible anomaly calibration unit. "
            f"Expected {EXPECTED_ANOMALY_CALIBRATION_UNIT}, "
            f"received {_anomaly_package['calibration_unit']}."
        )

    # --------------------------------------------------------
    # Validate scoring method when available
    # --------------------------------------------------------

    model_scoring_method = _anomaly_package.get(
        "scoring_method"
    )

    if (
        model_scoring_method is not None
        and model_scoring_method
        != EXPECTED_ANOMALY_SCORING_METHOD
    ):

        raise ValueError(
            "Incompatible anomaly scoring method. "
            f"Expected {EXPECTED_ANOMALY_SCORING_METHOD}, "
            f"received {model_scoring_method}."
        )

    # --------------------------------------------------------
    # Validate threshold package
    # --------------------------------------------------------

    if not isinstance(_anomaly_thresholds, dict):

        raise ValueError(
            "Invalid anomaly threshold package."
        )

    threshold_required_keys = [
        "version",
        "sensor",
        "training_unit",
        "calibration_unit",
        "profiles",
    ]

    missing = [
        key for key in threshold_required_keys
        if key not in _anomaly_thresholds
    ]

    if missing:

        raise ValueError(
            f"Threshold package is missing keys: {missing}"
        )

    # --------------------------------------------------------
    # Validate threshold version
    # --------------------------------------------------------

    if (
        str(_anomaly_thresholds["version"])
        != EXPECTED_ANOMALY_VERSION
    ):

        raise ValueError(
            "Anomaly threshold version mismatch. "
            f"Expected {EXPECTED_ANOMALY_VERSION}, "
            f"received {_anomaly_thresholds['version']}."
        )

    # --------------------------------------------------------
    # Validate threshold sensor
    # --------------------------------------------------------

    if _anomaly_thresholds["sensor"] != "AS7343":

        raise ValueError(
            "Threshold package is not for AS7343."
        )

    # --------------------------------------------------------
    # Validate threshold training unit
    # --------------------------------------------------------

    if (
        _anomaly_thresholds["training_unit"]
        != EXPECTED_ANOMALY_TRAINING_UNIT
    ):

        raise ValueError(
            "Threshold package has an incompatible training unit."
        )

    # --------------------------------------------------------
    # Validate threshold calibration unit
    # --------------------------------------------------------

    if (
        _anomaly_thresholds["calibration_unit"]
        != EXPECTED_ANOMALY_CALIBRATION_UNIT
    ):

        raise ValueError(
            "Threshold package has an incompatible calibration unit."
        )

    # --------------------------------------------------------
    # Validate threshold scoring method when available
    # --------------------------------------------------------

    threshold_scoring_method = (
        _anomaly_thresholds.get("scoring_method")
    )

    if (
        threshold_scoring_method is not None
        and threshold_scoring_method
        != EXPECTED_ANOMALY_SCORING_METHOD
    ):

        raise ValueError(
            "Threshold package has an incompatible scoring method. "
            f"Expected {EXPECTED_ANOMALY_SCORING_METHOD}, "
            f"received {threshold_scoring_method}."
        )

    if not isinstance(
        _anomaly_thresholds["profiles"],
        dict,
    ):

        raise ValueError(
            "Threshold profiles must be a dictionary."
        )

    # --------------------------------------------------------
    # Validate channels
    # --------------------------------------------------------

    saved_channels = list(
        _anomaly_package["channels"]
    )

    if saved_channels != list(CHANNELS):

        raise ValueError(
            "Channel mismatch between config.py and anomaly model.\n"
            f"Configured: {list(CHANNELS)}\n"
            f"Saved: {saved_channels}"
        )

    # --------------------------------------------------------
    # Validate feature names
    # --------------------------------------------------------

    saved_feature_names = list(
        _anomaly_package["feature_names"]
    )

    if not saved_feature_names:

        raise ValueError(
            "Anomaly model contains no engineered features."
        )

    # --------------------------------------------------------
    # Validate medicine profiles
    # --------------------------------------------------------

    profiles = _anomaly_package["medicine_profiles"]

    if not profiles:

        raise ValueError(
            "Anomaly model contains no medicine profiles."
        )

    for medicine, profile in profiles.items():

        required_profile_keys = [
            "scaler",
            "covariance",
            "feature_names",
        ]

        missing_profile_keys = [
            key for key in required_profile_keys
            if key not in profile
        ]

        if missing_profile_keys:

            raise ValueError(
                f"Medicine profile {medicine} is missing: "
                f"{missing_profile_keys}"
            )

        if (
            list(profile["feature_names"])
            != saved_feature_names
        ):

            raise ValueError(
                f"Feature mismatch in anomaly profile: {medicine}"
            )

    # --------------------------------------------------------
    # Check missing thresholds
    # --------------------------------------------------------

    model_medicines = set(
        profiles.keys()
    )

    threshold_medicines = set(
        _anomaly_thresholds["profiles"].keys()
    )

    missing_thresholds = (
        model_medicines - threshold_medicines
    )

    if missing_thresholds:

        logger.warning(
            "Missing calibrated thresholds for medicines: %s",
            sorted(missing_thresholds),
        )

    # --------------------------------------------------------
    # Successful loading logs
    # --------------------------------------------------------

    logger.info(
        "AS7343 classifier and anomaly models loaded."
    )

    logger.info(
        "Anomaly model version: %s",
        _anomaly_package["version"],
    )

    logger.info(
        "Training unit: %s",
        _anomaly_package["training_unit"],
    )

    logger.info(
        "Calibration unit: %s",
        _anomaly_package["calibration_unit"],
    )

    logger.info(
        "Scoring method: %s",
        model_scoring_method or "Not specified",
    )

    logger.info(
        "Medicine profiles: %s",
        sorted(model_medicines),
    )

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
    Accept exactly one aggregated reading.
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

        array = np.asarray(
            reading,
            dtype=float,
        )

        if array.ndim != 1:

            raise ValueError(
                "Expected one aggregated reading, not multiple readings."
            )

        if len(array) != len(CHANNELS):

            raise ValueError(
                f"Expected {len(CHANNELS)} channel values, "
                f"received {len(array)}."
            )

        df = pd.DataFrame(
            [array],
            columns=CHANNELS,
        )

    missing = [
        channel for channel in CHANNELS
        if channel not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing AS7343 channels: {missing}"
        )

    df = df[CHANNELS].copy()

    for channel in CHANNELS:

        df[channel] = pd.to_numeric(
            df[channel],
            errors="coerce",
        )

    values = df.to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():

        raise ValueError(
            "Aggregated reading contains missing, non-numeric "
            "or infinite values."
        )

    if np.any(values < 0):

        raise ValueError(
            "Spectral channel values cannot be negative."
        )

    if np.any(values.sum(axis=1) <= 0):

        raise ValueError(
            "Aggregated reading must have positive total intensity."
        )

    return df


# ============================================================
# CLASSIFICATION
# ============================================================

def classify_reading(df, classifier):

    probabilities = classifier.predict_proba(
        df[CHANNELS]
    )[0]

    classes = list(
        classifier.classes_
    )

    best_index = int(
        np.argmax(probabilities)
    )

    medicine = str(
        classes[best_index]
    )

    confidence = float(
        probabilities[best_index]
    )

    probability_dict = {
        str(label): float(probability)
        for label, probability in zip(
            classes,
            probabilities,
        )
    }

    if confidence >= CLASSIFICATION_HIGH_THRESHOLD:

        classification_status = "HIGH_CONFIDENCE"

    elif confidence >= CLASSIFICATION_LOW_THRESHOLD:

        classification_status = "MODERATE_CONFIDENCE"

    else:

        classification_status = "LOW_CONFIDENCE"

    accepted = (
        confidence >= CLASSIFIER_CONFIDENCE_THRESHOLD
    )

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

    global _shap_background

    if _shap_background is not None:

        return _shap_background

    if not TRAIN_PATH.exists():

        raise FileNotFoundError(
            f"SHAP background training file not found: {TRAIN_PATH}"
        )

    training_df = pd.read_csv(
        TRAIN_PATH
    )

    missing = [
        channel for channel in CHANNELS
        if channel not in training_df.columns
    ]

    if missing:

        raise ValueError(
            f"Training data is missing SHAP channels: {missing}"
        )

    if (
        "sample_id" in training_df.columns
        and "medicine" in training_df.columns
    ):

        background = (
            training_df.groupby(
                ["medicine", "sample_id"]
            )[CHANNELS]
            .median()
            .reset_index(drop=True)
        )

    elif "sample_id" in training_df.columns:

        background = (
            training_df.groupby(
                "sample_id"
            )[CHANNELS]
            .median()
            .reset_index(drop=True)
        )

    else:

        logger.warning(
            "SHAP background has no sample_id. "
            "Using individual training rows."
        )

        background = training_df[
            CHANNELS
        ].copy()

    background = (
        background.replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .dropna()
    )

    if background.empty:

        raise ValueError(
            "No valid SHAP background rows were found."
        )

    background = background.sample(
        n=min(
            SHAP_BACKGROUND_SIZE,
            len(background),
        ),
        random_state=42,
    )

    _shap_background = (
        background[CHANNELS]
        .reset_index(drop=True)
    )

    return _shap_background


# ============================================================
# SHAP EXPLANATION
# ============================================================

def explain_classification_with_shap(
    df,
    classifier,
    predicted_class_index,
    predicted_medicine,
):

    try:

        import shap

        background = load_shap_background()

        def predict_probabilities(values):

            values_df = pd.DataFrame(
                values,
                columns=CHANNELS,
            )

            return classifier.predict_proba(
                values_df
            )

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

        values = np.asarray(
            explanation.values
        )

        if values.ndim == 3:

            shap_values = values[
                0,
                :,
                predicted_class_index,
            ]

        elif values.ndim == 2:

            shap_values = values[0]

        else:

            raise ValueError(
                f"Unexpected SHAP output shape: {values.shape}"
            )

        if len(shap_values) != len(CHANNELS):

            raise ValueError(
                "SHAP output does not match channel count."
            )

        channel_results = []

        for channel, value in zip(
            CHANNELS,
            shap_values,
        ):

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

        top_channels = channel_results[
            :SHAP_TOP_CHANNELS
        ]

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

            summary = (
                "No dominant spectral channel was identified."
            )

        return {
            "method": "SHAP",
            "explains": "medicine_classification",
            "predicted_medicine": predicted_medicine,
            "status": "AVAILABLE",
            "top_channels": top_channels,
        }, summary

    except Exception as error:

        logger.exception(
            "SHAP explanation could not be generated."
        )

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

def calculate_anomaly_score(
    df,
    medicine,
    anomaly_package,
):

    profiles = anomaly_package[
        "medicine_profiles"
    ]

    if medicine not in profiles:

        logger.warning(
            "No anomaly profile available for medicine: %s",
            medicine,
        )

        return None

    profile = profiles[medicine]

    # --------------------------------------------------------
    # Feature engineering
    # --------------------------------------------------------

    features = anomaly_package[
        "preprocessor"
    ].transform(
        df[CHANNELS]
    )

    # --------------------------------------------------------
    # Imputation
    # --------------------------------------------------------

    features = anomaly_package[
        "imputer"
    ].transform(features)

    features = np.asarray(
        features,
        dtype=float,
    )

    if not np.isfinite(features).all():

        raise ValueError(
            "Non-finite values generated during anomaly preprocessing."
        )

    # --------------------------------------------------------
    # Medicine-specific scaling
    # --------------------------------------------------------

    scaled_features = profile[
        "scaler"
    ].transform(features)

    # --------------------------------------------------------
    # Squared Mahalanobis distance
    # --------------------------------------------------------

    scores = profile[
        "covariance"
    ].mahalanobis(
        scaled_features
    )

    score = float(
        np.asarray(scores).reshape(-1)[0]
    )

    if not np.isfinite(score):

        raise ValueError(
            "Anomaly model generated an invalid score."
        )

    return score


# ============================================================
# ANOMALY INTERPRETATION
# ============================================================


def interpret_anomaly(
    anomaly_score,
    genuine_threshold,
    counterfeit_threshold,
):
    """
    Convert squared Mahalanobis distance into a 0-100 index.

    counterfeit_threshold is retained as the existing API key,
    but represents a provisional high-deviation boundary.
    """

    score = float(anomaly_score)
    genuine = float(genuine_threshold)
    high_deviation = float(counterfeit_threshold)

    if not np.isfinite(score):
        raise ValueError("Anomaly score is not finite.")

    if (
        not np.isfinite(genuine)
        or not np.isfinite(high_deviation)
        or genuine < 0
        or high_deviation <= genuine
    ):
        raise ValueError("Anomaly thresholds are invalid.")

    # Normalize against the higher high-deviation threshold.
    anomaly_percentage = float(
        np.clip(
            (score / high_deviation) * 100.0,
            0.0,
            100.0,
        )
    )

    if score <= genuine:

        anomaly_status = "WITHIN_GENUINE_REFERENCE_RANGE"

    elif score <= high_deviation:

        anomaly_status = "REVIEW_REQUIRED"

    else:

        anomaly_status = "HIGH_DEVIATION"

    return {
        "anomaly_score": score,
        "anomaly_percentage": anomaly_percentage,
        "genuine_threshold": genuine,
        "counterfeit_threshold": high_deviation,
        "anomaly_status": anomaly_status,
    }


def build_explanation(classification, anomaly):

    explanation = [
        (
            f"Predicted medicine: "
            f"{classification['medicine']}."
        ),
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

    status = anomaly["anomaly_status"]

    if status == "WITHIN_GENUINE_REFERENCE_RANGE":

        explanation.append(
            "The spectral reading is within the configured "
            "genuine reference boundary."
        )

    elif status == "REVIEW_REQUIRED":

        explanation.append(
            "The spectral reading exceeds the genuine reference "
            "boundary and requires further verification."
        )

    elif status == "HIGH_DEVIATION":

        explanation.append(
            "The spectral reading exceeds the configured "
            "high-deviation boundary. Further investigation is required."
        )

    elif status == "INSUFFICIENT_REFERENCE_DATA":

        explanation.append(
            "No calibrated anomaly reference is available "
            "for this medicine."
        )

    return explanation



# ============================================================
# TEXT EXPLANATION
# ============================================================

def build_explanation(
    classification,
    anomaly,
):

    explanation = [
        (
            f"Predicted medicine: "
            f"{classification['medicine']}."
        ),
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

    status = anomaly[
        "anomaly_status"
    ]

    if status == "WITHIN_GENUINE_REFERENCE_RANGE":

        explanation.append(
            "The spectral reading is within the genuine reference range."
        )

    elif status == "ABOVE_GENUINE_REFERENCE_RANGE":

        explanation.append(
            "The spectral reading is above the genuine reference boundary."
        )

    elif status == "EXTREME_ANOMALY":

        explanation.append(
            "The spectral reading has an extreme anomaly score."
        )

    elif status == "INSUFFICIENT_REFERENCE_DATA":

        explanation.append(
            "No calibrated anomaly reference is available for this medicine."
        )

    return explanation


# ============================================================
# MAIN AUTHENTICATION FUNCTION
# ============================================================

def authenticate_scan(reading):
    """
    Authenticate exactly ONE aggregated AS7343 reading.
    """

    # 1. Load models
    (
        classifier,
        anomaly_package,
        threshold_package,
    ) = load_models()

    # 2. Validate aggregated reading
    df = prepare_aggregated_reading(
        reading
    )

    # 3. Classify medicine
    classification = classify_reading(
        df,
        classifier,
    )

    medicine = classification[
        "medicine"
    ]

    # 4. Calculate anomaly score
    anomaly_score = calculate_anomaly_score(
        df=df,
        medicine=medicine,
        anomaly_package=anomaly_package,
    )

    # 5. Retrieve thresholds
    medicine_thresholds = threshold_package[
        "profiles"
    ].get(medicine)

    # 6. Interpret anomaly score
    if (
        anomaly_score is None
        or medicine_thresholds is None
    ):

        if anomaly_score is not None:

            logger.warning(
                "No calibrated thresholds for medicine: %s",
                medicine,
            )

        anomaly = {
            "anomaly_status": "INSUFFICIENT_REFERENCE_DATA",
            "anomaly_score": anomaly_score,
            "anomaly_percentage": None,
            "genuine_threshold": None,
            "counterfeit_threshold": None,
        }

    else:

        if (
            "genuine_threshold" not in medicine_thresholds
            or "counterfeit_threshold" not in medicine_thresholds
        ):

            raise ValueError(
                f"Incomplete threshold profile for medicine: {medicine}"
            )

        anomaly = interpret_anomaly(
            anomaly_score=anomaly_score,
            genuine_threshold=medicine_thresholds[
                "genuine_threshold"
            ],
            counterfeit_threshold=medicine_thresholds[
                "counterfeit_threshold"
            ],
        )

    # 7. Determine final status
    if not classification[
        "classification_accepted"
    ]:

        final_status = "UNCERTAIN"

    elif (
        anomaly["anomaly_status"]
        == "WITHIN_GENUINE_REFERENCE_RANGE"
    ):

        final_status = GENUINE

    elif (
        anomaly["anomaly_status"]
        == "INSUFFICIENT_REFERENCE_DATA"
    ):

        final_status = "INSUFFICIENT_REFERENCE_DATA"

    elif anomaly["anomaly_status"] == "REVIEW_REQUIRED":

        final_status = "REVIEW_REQUIRED"

    elif anomaly["anomaly_status"] == "HIGH_DEVIATION":

        final_status = SUSPICIOUS

    else:

        final_status = "REVIEW_REQUIRED"

    # 8. Generate SHAP explanation
    shap_explanation, shap_summary = (
        explain_classification_with_shap(
            df=df,
            classifier=classifier,
            predicted_class_index=classification[
                "predicted_class_index"
            ],
            predicted_medicine=medicine,
        )
    )

    # 9. Generate narrative
    narrative = build_explanation(
        classification,
        anomaly,
    )

    # 10. Return JSON-compatible result
    return {
        "medicine": medicine,

        "classification_confidence": classification[
            "classification_confidence"
        ],

        "classification_status": classification[
            "classification_status"
        ],

        "classification_accepted": classification[
            "classification_accepted"
        ],

        "classification_probabilities": classification[
            "classification_probabilities"
        ],

        "anomaly_status": anomaly[
            "anomaly_status"
        ],

        "anomaly_score": anomaly[
            "anomaly_score"
        ],

        "anomaly_percentage": anomaly[
            "anomaly_percentage"
        ],

        "genuine_threshold": anomaly[
            "genuine_threshold"
        ],

        "counterfeit_threshold": anomaly[
            "counterfeit_threshold"
        ],

        "review_threshold": anomaly[
            "counterfeit_threshold"
        ],

        "final_status": final_status,

        "explainability": {
            "summary": shap_summary,

            "narrative": narrative,

            "classification": shap_explanation,

            "anomaly": {
                "method": "Mahalanobis distance",
                "explains": "distance_from_genuine_reference",
                "status": "NOT_EXPLAINED_BY_SHAP",
                "anomaly_percentage_type": (
                    "NORMALIZED_ANOMALY_INDEX"
                ),
                "interpretation": (
                    "The anomaly index is a normalized reference "
                    "distance, not a counterfeit probability."
                ),
            },
        },

        "input_type": "single_aggregated_reading",
    }


# ============================================================
# LOCAL TEST
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO
    )

    example_reading = {
        channel: 500.0
        for channel in CHANNELS
    }

    try:

        result = authenticate_scan(
            example_reading
        )

        print("\nAuthentication result:")

        print(
            pd.Series(result).to_string()
        )

    except Exception:

        logger.exception(
            "Inference test failed."
        )
