
import warnings
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    precision_score,
    recall_score,
)
# Make src directory available to Python
SRC_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Support the module name stored in the existing joblib model
import ml.src.preprocessing as preprocessing

sys.modules["preprocessing"] = preprocessing

from .config import (
    CHANNELS,
    TEST_PATH,
    CLASSIFIER_PATH,
    MODEL_DIR,
    RESULTS_DIR,
    TARGET,
    GROUP,
)

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

ANOMALY_MODEL_PATH = MODEL_DIR / "anomaly_model.joblib"
ANOMALY_THRESHOLD_PATH = MODEL_DIR / "anomaly_thresholds.joblib"

SAMPLE_RESULTS_PATH = RESULTS_DIR / "sample_level_evaluation.csv"
CLASSIFICATION_REPORT_PATH = RESULTS_DIR / "classification_report.csv"
ANOMALY_RESULTS_PATH = RESULTS_DIR / "anomaly_evaluation.csv"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"


# ============================================================
# DATA PREPARATION
# ============================================================

def load_test_data():
    """Load the held-out test measurements."""

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_PATH}\n"
            "Run split_data.py first."
        )

    df = pd.read_csv(TEST_PATH)

    required_columns = CHANNELS + [TARGET, GROUP]
    missing = [column for column in required_columns if column not in df.columns]

    if missing:
        raise ValueError(
            f"Test dataset is missing required columns: {missing}"
        )

    df = df.copy()

    for column in CHANNELS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=[TARGET, GROUP])

    if df.empty:
        raise ValueError("No valid test measurements were found.")

    return df


def aggregate_test_samples(df):
    """
    Convert individual measurements into one median-aggregated
    row per physical sample.

    All measurements belonging to a sample_id are aggregated
    together. No measurements from different samples are mixed.
    """

    aggregated = (
        df.groupby(GROUP, as_index=False)
        .agg(
            {
                **{channel: "median" for channel in CHANNELS},
                TARGET: "first",
            }
        )
    )

    # Check that every physical sample has only one medicine label.
    medicine_counts = df.groupby(GROUP)[TARGET].nunique()

    inconsistent = medicine_counts[medicine_counts > 1]

    if not inconsistent.empty:
        raise ValueError(
            "Some sample_id values contain multiple medicine labels: "
            f"{inconsistent.index.tolist()}"
        )

    aggregated = aggregated.dropna(subset=CHANNELS)

    if aggregated.empty:
        raise ValueError("No valid aggregated samples remain.")

    return aggregated


# ============================================================
# MODEL LOADING
# ============================================================

def load_models():

    required_files = [
        CLASSIFIER_PATH,
        ANOMALY_MODEL_PATH,
        ANOMALY_THRESHOLD_PATH,
    ]

    for path in required_files:
        if not Path(path).exists():
            raise FileNotFoundError(
                f"Required model artifact not found: {path}"
            )

    classifier = joblib.load(CLASSIFIER_PATH)
    anomaly_package = joblib.load(ANOMALY_MODEL_PATH)
    threshold_package = joblib.load(ANOMALY_THRESHOLD_PATH)

    return classifier, anomaly_package, threshold_package


# ============================================================
# ANOMALY SCORING
# ============================================================

def calculate_anomaly_score(reading, medicine, anomaly_package):
    """
    Calculate the Mahalanobis anomaly score for one aggregated
    reading using the selected medicine's genuine reference profile.
    """

    profiles = anomaly_package.get("medicine_profiles", {})

    if medicine not in profiles:
        return np.nan, "INSUFFICIENT_REFERENCE_DATA"

    profile = profiles[medicine]

    preprocessor = anomaly_package["preprocessor"]
    imputer = anomaly_package["imputer"]

    # Same feature transformation used during anomaly training.
    transformed = preprocessor.transform(reading[CHANNELS])

    transformed = imputer.transform(transformed)

    scaler = profile["scaler"]
    covariance = profile["covariance"]

    scaled = scaler.transform(transformed)

    score = float(covariance.mahalanobis(scaled)[0])

    if not np.isfinite(score):
        return np.nan, "INVALID_SCORE"

    return score, "SCORED"


def get_anomaly_status(score, medicine, threshold_package):

    if not np.isfinite(score):
        return "INSUFFICIENT_REFERENCE_DATA"

    thresholds = threshold_package.get("profiles", {})

    if medicine not in thresholds:
        return "INSUFFICIENT_REFERENCE_DATA"

    profile_thresholds = thresholds[medicine]

    genuine_threshold = profile_thresholds.get("genuine_threshold")
    counterfeit_threshold = profile_thresholds.get("counterfeit_threshold")

    if genuine_threshold is None or counterfeit_threshold is None:
        return "INSUFFICIENT_REFERENCE_DATA"

    if score <= genuine_threshold:
        return "GENUINE_RANGE"

    if score <= counterfeit_threshold:
        return "SUSPICIOUS_RANGE"

    return "OUTSIDE_GENUINE_RANGE"


# ============================================================
# CLASSIFICATION EVALUATION
# ============================================================

def evaluate_classifier(classifier, samples):

    X = samples[CHANNELS]
    y_true = samples[TARGET].astype(str)

    y_pred = classifier.predict(X)
    y_pred = np.asarray(y_pred).astype(str)

    probabilities = classifier.predict_proba(X)

    classes = np.asarray(classifier.classes_).astype(str)

    confidence = probabilities.max(axis=1)

    results = samples[[GROUP, TARGET]].copy()

    results["predicted_medicine"] = y_pred
    results["classification_confidence"] = confidence

    for index, medicine in enumerate(classes):
        results[f"probability_{medicine}"] = probabilities[:, index]

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "precision_weighted": precision_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "recall_weighted": recall_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "f1_weighted": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
    }

    report = classification_report(
        y_true,
        y_pred,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    return results, metrics, report_df, y_true, y_pred


# ============================================================
# ANOMALY EVALUATION
# ============================================================

def evaluate_anomaly(
    classifier,
    samples,
    anomaly_package,
    threshold_package,
):
    """
    Score each aggregated sample using the anomaly profile
    corresponding to the classifier's predicted medicine.

    This mirrors the medicine-selection approach used by inference.
    """

    X = samples[CHANNELS]

    predicted_medicines = np.asarray(
        classifier.predict(X)
    ).astype(str)

    rows = []

    for index, (_, sample) in enumerate(samples.iterrows()):

        medicine = predicted_medicines[index]

        reading = pd.DataFrame(
            [sample[CHANNELS].to_dict()],
            columns=CHANNELS,
        )

        score, score_status = calculate_anomaly_score(
            reading,
            medicine,
            anomaly_package,
        )

        anomaly_status = get_anomaly_status(
            score,
            medicine,
            threshold_package,
        )

        threshold_profile = threshold_package.get(
            "profiles", {}
        ).get(medicine, {})

        rows.append(
            {
                GROUP: sample[GROUP],
                "actual_medicine": sample[TARGET],
                "predicted_medicine": medicine,
                "anomaly_score": score,
                "score_status": score_status,
                "anomaly_status": anomaly_status,
                "genuine_threshold": threshold_profile.get(
                    "genuine_threshold", np.nan
                ),
                "counterfeit_threshold": threshold_profile.get(
                    "counterfeit_threshold", np.nan
                ),
            }
        )

    return pd.DataFrame(rows)


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(y_true, y_pred):

    labels = sorted(set(y_true) | set(y_pred))

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    figure, axis = plt.subplots(figsize=(10, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=labels,
    )

    display.plot(
        ax=axis,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=False,
    )

    axis.set_title("Sample-Level Medicine Classification")
    axis.set_xlabel("Predicted Medicine")
    axis.set_ylabel("Actual Medicine")

    figure.tight_layout()
    figure.savefig(CONFUSION_MATRIX_PATH, dpi=300)
    plt.close(figure)


# ============================================================
# MAIN
# ============================================================

def main():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\nLoading test dataset...")

    test_df = load_test_data()

    print(f"Individual test measurements: {len(test_df)}")
    print(f"Physical test samples: {test_df[GROUP].nunique()}")

    print("\nAggregating measurements by physical sample...")

    samples = aggregate_test_samples(test_df)

    print(f"Aggregated test samples: {len(samples)}")

    classifier, anomaly_package, threshold_package = load_models()

    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    print("\nEvaluating classifier...")

    classification_results, metrics, report_df, y_true, y_pred = (
        evaluate_classifier(classifier, samples)
    )

    classification_results.to_csv(
        SAMPLE_RESULTS_PATH,
        index=False,
    )

    report_df.to_csv(
        CLASSIFICATION_REPORT_PATH
    )

    save_confusion_matrix(y_true, y_pred)

    print("\nClassification metrics:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    # --------------------------------------------------------
    # Anomaly detection
    # --------------------------------------------------------

    print("\nEvaluating anomaly detector...")

    anomaly_results = evaluate_anomaly(
        classifier,
        samples,
        anomaly_package,
        threshold_package,
    )

    anomaly_results.to_csv(
        ANOMALY_RESULTS_PATH,
        index=False,
    )

    print("\nAnomaly status distribution:")

    print(
        anomaly_results["anomaly_status"].value_counts(
            dropna=False
        )
    )

    # --------------------------------------------------------
    # Final summary
    # --------------------------------------------------------

    print("\nEvaluation completed.")

    print(f"Sample predictions: {SAMPLE_RESULTS_PATH}")
    print(f"Classification report: {CLASSIFICATION_REPORT_PATH}")
    print(f"Anomaly results: {ANOMALY_RESULTS_PATH}")
    print(f"Confusion matrix: {CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
