
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedGroupKFold,
    cross_validate,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

try:
    from .config import (
        CHANNELS,
        TARGET,
        GROUP,
        RANDOM_STATE,
        N_CV_SPLITS,
        TRAIN_PATH,
        TEST_PATH,
        MODEL_DIR,
        RESULTS_DIR,
    )
    from .preprocessing import AS7343Preprocessor

except ImportError:
    from config import (
        CHANNELS,
        TARGET,
        GROUP,
        RANDOM_STATE,
        N_CV_SPLITS,
        TRAIN_PATH,
        TEST_PATH,
        MODEL_DIR,
        RESULTS_DIR,
    )
    from ml.src.preprocessing import AS7343Preprocessor


# ============================================================
# DIRECTORIES
# ============================================================

MODEL_DIR = Path(MODEL_DIR)
RESULTS_DIR = Path(RESULTS_DIR)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    required_columns = CHANNELS + [TARGET, GROUP]

    for name, df in [
        ("train.csv", train_df),
        ("test.csv", test_df),
    ]:

        missing = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns in {name}: {missing}"
            )

        if df[required_columns].isnull().any().any():
            raise ValueError(
                f"Missing values found in {name}."
            )

        df[CHANNELS] = df[CHANNELS].apply(
            pd.to_numeric,
            errors="coerce",
        )

        if not np.isfinite(
            df[CHANNELS].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Invalid sensor values found in {name}."
            )

    # Ensure no physical sample occurs in both sets.
    train_groups = set(train_df[GROUP])
    test_groups = set(test_df[GROUP])

    overlap = train_groups.intersection(test_groups)

    if overlap:
        raise ValueError(
            "Data leakage detected. Samples occur in both "
            f"train and test: {sorted(overlap)}"
        )

    print("\n" + "=" * 60)
    print("CLASSIFICATION DATA")
    print("=" * 60)

    print("\nTraining measurements:", len(train_df))
    print("Testing measurements:", len(test_df))

    print(
        "\nTraining physical samples:",
        train_df[GROUP].nunique()
    )

    print(
        "Testing physical samples:",
        test_df[GROUP].nunique()
    )

    print("\nTraining medicines:")
    print(
        train_df.groupby(GROUP)[TARGET]
        .first()
        .value_counts()
    )

    print("\nTesting medicines:")
    print(
        test_df.groupby(GROUP)[TARGET]
        .first()
        .value_counts()
    )

    return train_df, test_df


# ============================================================
# FEATURE CONFIGURATIONS
# ============================================================

def create_feature_configs():

    return {

        "normalized": {
            "use_normalized": True,
            "use_ratios": False,
            "use_differences": False,
            "use_slopes": False,
        },

        "normalized_ratios": {
            "use_normalized": True,
            "use_ratios": True,
            "use_differences": False,
            "use_slopes": False,
        },

        "normalized_ratios_differences": {
            "use_normalized": True,
            "use_ratios": True,
            "use_differences": True,
            "use_slopes": False,
        },

        "all_features": {
            "use_normalized": True,
            "use_ratios": True,
            "use_differences": True,
            "use_slopes": True,
        },
    }


# ============================================================
# CLASSIFICATION MODELS
# ============================================================

def create_models():

    return {

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "SVM": SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


# ============================================================
# CREATE ML PIPELINE
# ============================================================

def create_pipeline(feature_config, model):

    preprocessor = AS7343Preprocessor(
        use_normalized=feature_config["use_normalized"],
        use_ratios=feature_config["use_ratios"],
        use_differences=feature_config["use_differences"],
        use_slopes=feature_config["use_slopes"],
        use_standard_scaling=True,
    )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])


# ============================================================
# DETERMINE CROSS-VALIDATION SPLITS
# ============================================================

def determine_cv_splits(train_df):

    group_counts = (
        train_df.groupby(TARGET)[GROUP].nunique()
    )

    print("\nPhysical samples per medicine:")
    print(group_counts)

    min_groups = int(group_counts.min())

    n_splits = min(
        N_CV_SPLITS,
        min_groups,
    )

    if n_splits < 2:
        raise ValueError(
            "At least two physical samples per medicine "
            "are required for group cross-validation."
        )

    print(
        f"\nUsing {n_splits}-fold StratifiedGroupKFold."
    )

    return n_splits


# ============================================================
# MODEL COMPARISON
# ============================================================

def compare_models(train_df):

    # Each row represents one individual measurement.
    X = train_df[CHANNELS]
    y = train_df[TARGET]
    groups = train_df[GROUP]

    feature_configs = create_feature_configs()
    models = create_models()

    n_splits = determine_cv_splits(train_df)

    cv = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []

    scoring = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]

    for feature_name, feature_config in feature_configs.items():

        print("\n" + "=" * 60)
        print("FEATURE SET:", feature_name)
        print("=" * 60)

        for model_name, model in models.items():

            print(
                f"\nTesting: {feature_name} + {model_name}"
            )

            pipeline = create_pipeline(
                feature_config,
                model,
            )

            scores = cross_validate(
                pipeline,
                X,
                y,
                groups=groups,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                error_score="raise",
            )

            accuracy = scores["test_accuracy"].mean()
            precision = scores["test_precision_macro"].mean()
            recall = scores["test_recall_macro"].mean()
            f1 = scores["test_f1_macro"].mean()

            print(f"Accuracy : {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall   : {recall:.4f}")
            print(f"F1       : {f1:.4f}")

            results.append({
                "feature_set": feature_name,
                "model": model_name,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            })

    return pd.DataFrame(results)


# ============================================================
# SAVE MODEL COMPARISON RESULTS
# ============================================================

def save_results(results):

    results = results.sort_values(
        by="f1",
        ascending=False,
    )

    output_path = (
        RESULTS_DIR / "classification_results.csv"
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print("\n" + "=" * 60)
    print("CLASSIFICATION MODEL RANKING")
    print("=" * 60)

    print(results.to_string(index=False))

    print("\nResults saved to:", output_path)

    return results


# ============================================================
# TRAIN BEST CLASSIFIER
# ============================================================

def train_best_model(
    train_df,
    best_feature_set,
    best_model_name,
):

    feature_config = create_feature_configs()[
        best_feature_set
    ]

    model = create_models()[best_model_name]

    pipeline = create_pipeline(
        feature_config,
        model,
    )

    X_train = train_df[CHANNELS]
    y_train = train_df[TARGET]

    print("\nTraining final classifier...")
    print("Training measurements:", len(X_train))
    print(
        "Training physical samples:",
        train_df[GROUP].nunique()
    )

    pipeline.fit(
        X_train,
        y_train,
    )

    model_path = (
        MODEL_DIR / "best_classifier.joblib"
    )

    joblib.dump(
        pipeline,
        model_path,
    )

    print("\nBest classifier saved to:", model_path)

    return pipeline


# ============================================================
# EVALUATE ON HELD-OUT TEST SET
# ============================================================

def evaluate_model(pipeline, test_df):

    X_test = test_df[CHANNELS]
    y_test = test_df[TARGET]

    # Predict every individual measurement.
    predictions = pipeline.predict(X_test)

    measurement_accuracy = accuracy_score(
        y_test,
        predictions,
    )

    print("\n" + "=" * 60)
    print("INDIVIDUAL MEASUREMENT TEST RESULTS")
    print("=" * 60)

    print(
        "Measurement accuracy:",
        f"{measurement_accuracy:.4f}"
    )

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    # --------------------------------------------------------
    # Aggregate predictions by physical sample.
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({
        GROUP: test_df[GROUP].values,
        "actual": y_test.values,
        "predicted": predictions,
    })

    sample_predictions = (
        prediction_df.groupby(GROUP)
        .agg(
            actual=("actual", "first"),
            predicted=(
                "predicted",
                lambda values: values.mode().iloc[0],
            ),
        )
        .reset_index()
    )

    sample_accuracy = accuracy_score(
        sample_predictions["actual"],
        sample_predictions["predicted"],
    )

    sample_precision = precision_score(
        sample_predictions["actual"],
        sample_predictions["predicted"],
        average="macro",
        zero_division=0,
    )

    sample_recall = recall_score(
        sample_predictions["actual"],
        sample_predictions["predicted"],
        average="macro",
        zero_division=0,
    )

    sample_f1 = f1_score(
        sample_predictions["actual"],
        sample_predictions["predicted"],
        average="macro",
        zero_division=0,
    )

    print("\n" + "=" * 60)
    print("PHYSICAL SAMPLE-LEVEL TEST RESULTS")
    print("=" * 60)

    print(f"Accuracy : {sample_accuracy:.4f}")
    print(f"Precision: {sample_precision:.4f}")
    print(f"Recall   : {sample_recall:.4f}")
    print(f"F1       : {sample_f1:.4f}")

    print("\nSample-level classification report:")
    print(
        classification_report(
            sample_predictions["actual"],
            sample_predictions["predicted"],
            zero_division=0,
        )
    )

    # Save individual measurement predictions.
    prediction_df.to_csv(
        RESULTS_DIR / "measurement_test_predictions.csv",
        index=False,
    )

    # Save physical sample predictions.
    sample_predictions.to_csv(
        RESULTS_DIR / "sample_test_predictions.csv",
        index=False,
    )

    # Save sample-level confusion matrix.
    labels = sorted(test_df[TARGET].unique())

    matrix = confusion_matrix(
        sample_predictions["actual"],
        sample_predictions["predicted"],
        labels=labels,
    )

    pd.DataFrame(
        matrix,
        index=labels,
        columns=labels,
    ).to_csv(
        RESULTS_DIR / "confusion_matrix.csv"
    )

    return sample_predictions


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    # 1. Load already split measurement-level datasets.
    train_df, test_df = load_data()

    # 2. Compare models using group-aware CV.
    results = compare_models(train_df)

    # 3. Save model comparison.
    results = save_results(results)

    # 4. Select the best configuration.
    best_row = results.iloc[0]

    best_feature_set = best_row["feature_set"]
    best_model_name = best_row["model"]

    print("\n" + "=" * 60)
    print("BEST CLASSIFICATION MODEL")
    print("=" * 60)

    print("Feature set:", best_feature_set)
    print("Model:", best_model_name)
    print(f"CV F1: {best_row['f1']:.4f}")

    # 5. Train final model on all training measurements.
    best_pipeline = train_best_model(
        train_df,
        best_feature_set,
        best_model_name,
    )

    # 6. Evaluate once on held-out physical samples.
    evaluate_model(
        best_pipeline,
        test_df,
    )

    print("\nClassification training completed.")
