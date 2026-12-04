import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from .config import (
    CHANNELS,
    TARGET,
    GROUP,
    TRAIN_PATH,
    TEST_PATH,
    CLASSIFIER_PATH,
    RESULTS_DIR,
    RANDOM_STATE,
    N_CV_SPLITS
)

from .preprocessing import (
    AS7343Preprocessor,
    aggregate_samples
)


MODEL_VERSION = "5.0"
FEATURE_VERSION = "AS7343_ENGINEERED_V1"


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    return pd.read_csv(path)


# ============================================================
# CHECK TRAIN/TEST SAMPLE LEAKAGE
# ============================================================

def validate_train_test_split(
    train_df,
    test_df
):

    train_ids = set(
        train_df[GROUP].astype(str)
    )

    test_ids = set(
        test_df[GROUP].astype(str)
    )

    overlap = train_ids.intersection(
        test_ids
    )

    if overlap:
        raise ValueError(
            "Data leakage detected. Physical samples appear "
            "in both train and test datasets: "
            f"{list(overlap)[:10]}"
        )


# ============================================================
# BUILD CLASSIFIER
# ============================================================

def build_classifier():

    return Pipeline(
        steps=[
            (
                "preprocessor",
                AS7343Preprocessor()
            ),

            (
                "scaler",
                StandardScaler()
            ),

            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=10,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                )
            )
        ]
    )


# ============================================================
# TRAIN CLASSIFIER
# ============================================================

def train_classifier():

    print("\nLoading datasets...")

    raw_train = load_dataset(TRAIN_PATH)
    raw_test = load_dataset(TEST_PATH)

    # --------------------------------------------------------
    # AGGREGATE BY PHYSICAL SAMPLE
    # --------------------------------------------------------

    print("\nAggregating training samples...")

    train_df = aggregate_samples(
        raw_train
    )

    test_df = aggregate_samples(
        raw_test
    )

    validate_train_test_split(
        train_df,
        test_df
    )

    print(
        f"Training physical samples: {len(train_df)}"
    )

    print(
        f"Testing physical samples: {len(test_df)}"
    )

    # --------------------------------------------------------
    # PREPARE FEATURES
    # --------------------------------------------------------

    X_train = train_df[
        CHANNELS
    ]

    y_train = train_df[
        TARGET
    ].astype(str)

    X_test = test_df[
        CHANNELS
    ]

    y_test = test_df[
        TARGET
    ].astype(str)

    if y_train.nunique() < 2:
        raise ValueError(
            "At least two medicine classes are required."
        )

    # --------------------------------------------------------
    # BUILD AND TRAIN MODEL
    # --------------------------------------------------------

    model = build_classifier()

    print("\nTraining RBF SVM classifier...")

    model.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # CROSS VALIDATION
    # --------------------------------------------------------

    class_counts = y_train.value_counts()

    min_class_count = int(
        class_counts.min()
    )

    cv_report = {}

    if min_class_count >= 2:

        n_splits = min(
            N_CV_SPLITS,
            min_class_count
        )

        cv = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=RANDOM_STATE
        )

        print(
            f"\nRunning {n_splits}-fold cross-validation..."
        )

        cv_results = cross_validate(
            build_classifier(),
            X_train,
            y_train,
            cv=cv,
            scoring=[
                "accuracy",
                "precision_macro",
                "recall_macro",
                "f1_macro"
            ],
            n_jobs=-1,
            error_score="raise"
        )

        for metric in [
            "accuracy",
            "precision_macro",
            "recall_macro",
            "f1_macro"
        ]:

            values = cv_results[
                f"test_{metric}"
            ]

            cv_report[metric] = {
                "mean": float(
                    np.mean(values)
                ),

                "std": float(
                    np.std(values)
                )
            }

    else:

        cv_report["warning"] = (
            "Cross-validation skipped because at least one "
            "medicine class has fewer than two training samples."
        )

    # --------------------------------------------------------
    # TEST EVALUATION
    # --------------------------------------------------------

    print("\nEvaluating test dataset...")

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    labels = sorted(
        set(y_test.astype(str))
        |
        set(pd.Series(predictions).astype(str))
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    print("\nClassification results")
    print("-" * 50)

    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print(
        f"Macro F1: {macro_f1:.4f}"
    )

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("\nConfusion matrix:")

    print(matrix)

    # --------------------------------------------------------
    # SAVE CLASSIFIER
    # --------------------------------------------------------

    artifact = {
        "model": model,
        "channels": tuple(CHANNELS),
        "classes": list(
            model.named_steps["classifier"].classes_
        ),
        "version": MODEL_VERSION,
        "feature_version": FEATURE_VERSION,
        "training_unit": "physical_sample_median"
    }

    Path(CLASSIFIER_PATH).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        artifact,
        CLASSIFIER_PATH
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    Path(RESULTS_DIR).mkdir(
        parents=True,
        exist_ok=True
    )

    results = {
        "test_accuracy": float(accuracy),

        "test_macro_f1": float(macro_f1),

        "classification_report": report,

        "confusion_matrix": matrix.tolist(),

        "confusion_matrix_labels": labels,

        "cross_validation": cv_report,

        "training_physical_samples": int(
            len(train_df)
        ),

        "testing_physical_samples": int(
            len(test_df)
        )
    }

    results_path = (
        Path(RESULTS_DIR)
        / "classification_results.json"
    )

    with open(
        results_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print(
        f"\nClassifier saved: {CLASSIFIER_PATH}"
    )

    print(
        f"Results saved: {results_path}"
    )

    return artifact


if __name__ == "__main__":

    train_classifier()