
import warnings
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
# Make src directory available to Python
SRC_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

# Support the module name stored in the existing joblib model
import ml.src.preprocessing as preprocessing

sys.modules["preprocessing"] = preprocessing
from src.config import (
    CHANNELS,
    TEST_PATH,
    CLASSIFIER_PATH,
    RESULTS_DIR,
    TARGET,
    GROUP,
)

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

# Maximum number of test samples to explain.
# Set to None to explain all samples.
MAX_EXPLANATION_SAMPLES = 100

# Number of background samples used by SHAP.
BACKGROUND_SIZE = 30

# Permutation explainer requires at least 2 * features + 1.
SHAP_MAX_EVALS = 100


# ============================================================
# OUTPUT PATHS
# ============================================================

SHAP_DIR = RESULTS_DIR / "shap"

SHAP_VALUES_PATH = SHAP_DIR / "shap_values.csv"
SHAP_IMPORTANCE_PATH = SHAP_DIR / "shap_feature_importance.csv"

SHAP_SUMMARY_PATH = SHAP_DIR / "shap_summary.png"
SHAP_IMPORTANCE_PLOT_PATH = SHAP_DIR / "shap_feature_importance.png"


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():
    """
    Load held-out test measurements and validate required columns.
    """

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_PATH}"
        )

    df = pd.read_csv(TEST_PATH)

    required_columns = CHANNELS + [TARGET, GROUP]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns in test dataset: "
            f"{missing_columns}"
        )

    df = df.copy()

    for channel in CHANNELS:
        df[channel] = pd.to_numeric(
            df[channel],
            errors="coerce",
        )

    df = df.dropna(
        subset=[TARGET, GROUP]
    )

    if df.empty:
        raise ValueError(
            "Test dataset contains no valid measurements."
        )

    return df


# ============================================================
# SAMPLE-LEVEL AGGREGATION
# ============================================================

def aggregate_samples(df):
    """
    Convert individual sensor measurements into one median
    reading per physical medicine sample.

    Each sample_id represents one physical medicine sample.
    """

    # Ensure that one physical sample has only one medicine label.
    medicine_counts = (
        df.groupby(GROUP)[TARGET]
        .nunique()
    )

    inconsistent_samples = medicine_counts[
        medicine_counts > 1
    ]

    if not inconsistent_samples.empty:
        raise ValueError(
            "The following sample_id values have multiple "
            "medicine labels: "
            f"{inconsistent_samples.index.tolist()}"
        )

    aggregation_rules = {
        channel: "median"
        for channel in CHANNELS
    }

    aggregation_rules[TARGET] = "first"

    samples = (
        df.groupby(GROUP, as_index=False)
        .agg(aggregation_rules)
    )

    samples = samples.dropna(
        subset=CHANNELS
    )

    if samples.empty:
        raise ValueError(
            "No valid aggregated physical samples found."
        )

    return samples


# ============================================================
# LOAD CLASSIFIER
# ============================================================

def load_classifier():
    """
    Load the trained classification pipeline.
    """

    if not Path(CLASSIFIER_PATH).exists():
        raise FileNotFoundError(
            f"Classifier not found: {CLASSIFIER_PATH}"
        )

    classifier = joblib.load(
        CLASSIFIER_PATH
    )

    if not hasattr(classifier, "predict_proba"):
        raise AttributeError(
            "The trained classifier must support predict_proba()."
        )

    if not hasattr(classifier, "classes_"):
        raise AttributeError(
            "The classifier does not expose classes_."
        )

    return classifier


# ============================================================
# SELECT SAMPLES FOR EXPLANATION
# ============================================================

def select_explanation_samples(samples):
    """
    Select test samples to explain.

    Sampling is deterministic so repeated runs select the
    same physical samples.
    """

    if MAX_EXPLANATION_SAMPLES is None:
        selected = samples.copy()

    elif len(samples) > MAX_EXPLANATION_SAMPLES:
        selected = samples.sample(
            n=MAX_EXPLANATION_SAMPLES,
            random_state=RANDOM_STATE,
        )

    else:
        selected = samples.copy()

    return selected.reset_index(drop=True)


# ============================================================
# SHAP EXPLAINER
# ============================================================

def create_shap_explainer(classifier, X):
    """
    Create a SHAP permutation explainer.

    The classifier is the complete sklearn pipeline, including
    AS7343 preprocessing and the classification algorithm.

    Therefore, SHAP receives the original AS7343 channel values.
    """

    background_size = min(
        BACKGROUND_SIZE,
        len(X),
    )

    background = X.sample(
        n=background_size,
        random_state=RANDOM_STATE,
    )

    # SHAP calls this function with different feature combinations.
    # It must return predicted class probabilities.
    def predict_function(data):

        input_df = pd.DataFrame(
            data,
            columns=CHANNELS,
        )

        probabilities = classifier.predict_proba(
            input_df
        )

        return probabilities

    masker = shap.maskers.Independent(
        background
    )

    explainer = shap.Explainer(
        predict_function,
        masker,
        algorithm="permutation",
        output_names=np.asarray(
            classifier.classes_
        ).astype(str).tolist(),
    )

    return explainer


# ============================================================
# CALCULATE SHAP VALUES
# ============================================================

def calculate_shap_values(
    explainer,
    X,
):
    """
    Calculate SHAP values for the selected aggregated samples.
    """

    minimum_evaluations = (
        2 * len(CHANNELS) + 1
    )

    max_evaluations = max(
        SHAP_MAX_EVALS,
        minimum_evaluations,
    )

    print(
        f"\nCalculating SHAP values for {len(X)} samples..."
    )

    print(
        f"Number of AS7343 features: {len(CHANNELS)}"
    )

    print(
        f"SHAP evaluations per sample: {max_evaluations}"
    )

    shap_output = explainer(
        X,
        max_evals=max_evaluations,
    )

    return shap_output


# ============================================================
# NORMALIZE SHAP OUTPUT
# ============================================================

def normalize_shap_values(
    shap_output,
    number_of_samples,
    number_of_features,
    number_of_classes,
):
    """
    Normalize SHAP output to:

        samples x features x classes

    SHAP versions may expose different output layouts.
    """

    values = np.asarray(
        shap_output.values
    )

    if values.ndim == 2:

        # Single-output explanation.
        if number_of_classes != 1:
            raise ValueError(
                "SHAP returned a single-output explanation "
                "for a multi-class classifier."
            )

        values = values[:, :, np.newaxis]

    elif values.ndim != 3:
        raise ValueError(
            f"Unexpected SHAP output dimensions: {values.shape}"
        )

    expected_shape = (
        number_of_samples,
        number_of_features,
        number_of_classes,
    )

    if values.shape != expected_shape:

        # Support the alternate layout:
        # samples x classes x features.
        alternate_shape = (
            number_of_samples,
            number_of_classes,
            number_of_features,
        )

        if values.shape == alternate_shape:
            values = np.transpose(
                values,
                (0, 2, 1),
            )

        else:
            raise ValueError(
                "SHAP output shape does not match the expected "
                f"dimensions.\nExpected: {expected_shape}\n"
                f"Received: {values.shape}"
            )

    return values


# ============================================================
# EXTRACT BASE VALUES
# ============================================================

def normalize_base_values(
    shap_output,
    number_of_samples,
    number_of_classes,
):
    """
    Normalize base values to:

        samples x classes
    """

    base_values = np.asarray(
        shap_output.base_values
    )

    if base_values.ndim == 0:

        base_values = np.full(
            (number_of_samples, number_of_classes),
            float(base_values),
        )

    elif base_values.ndim == 1:

        if len(base_values) == number_of_samples:
            base_values = np.repeat(
                base_values[:, np.newaxis],
                number_of_classes,
                axis=1,
            )

        elif len(base_values) == number_of_classes:
            base_values = np.repeat(
                base_values[np.newaxis, :],
                number_of_samples,
                axis=0,
            )

        else:
            raise ValueError(
                "Unexpected SHAP base value shape."
            )

    elif base_values.ndim == 2:

        if base_values.shape != (
            number_of_samples,
            number_of_classes,
        ):
            raise ValueError(
                f"Unexpected SHAP base value shape: "
                f"{base_values.shape}"
            )

    else:
        raise ValueError(
            "Unsupported SHAP base value dimensions."
        )

    return base_values


# ============================================================
# PREDICTION METADATA
# ============================================================

def generate_prediction_metadata(
    classifier,
    X,
    samples,
):
    """
    Generate actual and predicted medicine labels,
    predicted probabilities, and confidence values.
    """

    probabilities = classifier.predict_proba(
        X
    )

    classes = np.asarray(
        classifier.classes_
    ).astype(str)

    predicted_indices = np.argmax(
        probabilities,
        axis=1,
    )

    predicted_medicines = classes[
        predicted_indices
    ]

    confidence = probabilities.max(
        axis=1
    )

    metadata = pd.DataFrame(
        {
            GROUP: samples[GROUP].values,
            "actual_medicine": samples[TARGET].astype(str).values,
            "predicted_medicine": predicted_medicines,
            "classification_confidence": confidence,
        }
    )

    for index, medicine in enumerate(classes):

        metadata[
            f"probability_{medicine}"
        ] = probabilities[:, index]

    return metadata, classes


# ============================================================
# SAVE PER-SAMPLE SHAP VALUES
# ============================================================

def save_sample_shap_values(
    shap_values,
    metadata,
    classes,
):
    """
    Save SHAP values for the class predicted for each sample.

    Positive values push the prediction towards the predicted
    medicine class. Negative values push it away.
    """

    rows = []

    for sample_index in range(
        len(metadata)
    ):

        predicted_medicine = metadata.iloc[
            sample_index
        ]["predicted_medicine"]

        matching_indices = np.where(
            classes == predicted_medicine
        )[0]

        if len(matching_indices) == 0:
            continue

        class_index = int(
            matching_indices[0]
        )

        row = metadata.iloc[
            sample_index
        ].to_dict()

        for feature_index, channel in enumerate(CHANNELS):

            row[
                f"SHAP_{channel}"
            ] = shap_values[
                sample_index,
                feature_index,
                class_index,
            ]

        rows.append(row)

    results = pd.DataFrame(
        rows
    )

    results.to_csv(
        SHAP_VALUES_PATH,
        index=False,
    )

    return results


# ============================================================
# GLOBAL SHAP FEATURE IMPORTANCE
# ============================================================

def calculate_feature_importance(
    shap_values,
    classes,
):
    """
    Calculate global mean absolute SHAP importance.

    Importance is calculated:
      1. Across all classes.
      2. Separately for each class.
    """

    # Mean absolute SHAP across samples and classes.
    overall_importance = np.mean(
        np.abs(shap_values),
        axis=(0, 2),
    )

    importance_df = pd.DataFrame(
        {
            "channel": CHANNELS,
            "mean_absolute_shap": overall_importance,
        }
    )

    importance_df = importance_df.sort_values(
        "mean_absolute_shap",
        ascending=False,
    )

    # Add class-specific importance columns.
    for class_index, medicine in enumerate(classes):

        class_importance = np.mean(
            np.abs(
                shap_values[:, :, class_index]
            ),
            axis=0,
        )

        importance_df[
            f"importance_{medicine}"
        ] = [
            class_importance[
                CHANNELS.index(channel)
            ]
            for channel in importance_df["channel"]
        ]

    importance_df.to_csv(
        SHAP_IMPORTANCE_PATH,
        index=False,
    )

    return importance_df


# ============================================================
# SHAP SUMMARY PLOT
# ============================================================

def save_summary_plot(
    X,
    shap_values,
    base_values,
    classes,
    metadata,
):
    """
    Save one beeswarm summary plot for each medicine class.

    This allows you to understand which spectral channels
    influence each medicine classification.
    """

    for class_index, medicine in enumerate(classes):

        explanation = shap.Explanation(
            values=shap_values[:, :, class_index],
            base_values=base_values[:, class_index],
            data=X.to_numpy(),
            feature_names=CHANNELS,
        )

        plt.figure(
            figsize=(10, 7)
        )

        shap.plots.beeswarm(
            explanation,
            max_display=len(CHANNELS),
            show=False,
        )

        plt.title(
            f"SHAP Summary - {medicine}"
        )

        plt.tight_layout()

        output_path = (
            SHAP_DIR /
            f"shap_summary_{class_index}.png"
        )

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close()

        print(
            f"Saved SHAP summary: {output_path}"
        )


# ============================================================
# SHAP IMPORTANCE PLOT
# ============================================================

def save_importance_plot(
    importance_df,
):
    """
    Plot overall mean absolute SHAP importance.
    """

    plot_df = importance_df.sort_values(
        "mean_absolute_shap",
        ascending=True,
    )

    plt.figure(
        figsize=(10, 7)
    )

    plt.barh(
        plot_df["channel"],
        plot_df["mean_absolute_shap"],
    )

    plt.xlabel(
        "Mean Absolute SHAP Value"
    )

    plt.ylabel(
        "AS7343 Spectral Channel"
    )

    plt.title(
        "Global AS7343 Feature Importance"
    )

    plt.tight_layout()

    plt.savefig(
        SHAP_IMPORTANCE_PLOT_PATH,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Saved SHAP importance plot: "
        f"{SHAP_IMPORTANCE_PLOT_PATH}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    SHAP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load classifier
    # --------------------------------------------------------

    print("\nLoading trained classifier...")

    classifier = load_classifier()

    # --------------------------------------------------------
    # Load and aggregate test samples
    # --------------------------------------------------------

    print("\nLoading test measurements...")

    test_df = load_test_data()

    print(
        f"Individual measurements: {len(test_df)}"
    )

    print(
        f"Physical samples: {test_df[GROUP].nunique()}"
    )

    print("\nAggregating measurements by sample_id...")

    samples = aggregate_samples(
        test_df
    )

    print(
        f"Aggregated physical samples: {len(samples)}"
    )

    # --------------------------------------------------------
    # Select samples
    # --------------------------------------------------------

    selected_samples = select_explanation_samples(
        samples
    )

    X = selected_samples[
        CHANNELS
    ].astype(float)

    # --------------------------------------------------------
    # Generate prediction metadata
    # --------------------------------------------------------

    metadata, classes = generate_prediction_metadata(
        classifier,
        X,
        selected_samples,
    )

    # --------------------------------------------------------
    # Create SHAP explainer
    # --------------------------------------------------------

    print("\nCreating SHAP explainer...")

    explainer = create_shap_explainer(
        classifier,
        X,
    )

    # --------------------------------------------------------
    # Calculate SHAP values
    # --------------------------------------------------------

    shap_output = calculate_shap_values(
        explainer,
        X,
    )

    shap_values = normalize_shap_values(
        shap_output,
        number_of_samples=len(X),
        number_of_features=len(CHANNELS),
        number_of_classes=len(classes),
    )

    base_values = normalize_base_values(
        shap_output,
        number_of_samples=len(X),
        number_of_classes=len(classes),
    )

    # --------------------------------------------------------
    # Save individual sample explanations
    # --------------------------------------------------------

    print("\nSaving per-sample SHAP values...")

    sample_shap_df = save_sample_shap_values(
        shap_values,
        metadata,
        classes,
    )

    # --------------------------------------------------------
    # Calculate global importance
    # --------------------------------------------------------

    print("\nCalculating global feature importance...")

    importance_df = calculate_feature_importance(
        shap_values,
        classes,
    )

    # --------------------------------------------------------
    # Generate plots
    # --------------------------------------------------------

    print("\nGenerating SHAP summary plots...")

    save_summary_plot(
        X,
        shap_values,
        base_values,
        classes,
        metadata,
    )

    print("\nGenerating global importance plot...")

    save_importance_plot(
        importance_df
    )

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\nTop AS7343 channels by global SHAP importance:")

    print(
        importance_df[
            ["channel", "mean_absolute_shap"]
        ].to_string(index=False)
    )

    print("\nExplainability completed successfully.")

    print(f"\nSHAP values: {SHAP_VALUES_PATH}")
    print(f"SHAP importance: {SHAP_IMPORTANCE_PATH}")
    print(f"SHAP plots directory: {SHAP_DIR}")


if __name__ == "__main__":
    main()
