
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.covariance import LedoitWolf
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

try:
    from .config import (
        CHANNELS,
        TARGET,
        GROUP,
        TRAIN_PATH,
        MODEL_DIR,
    )
    from .preprocessing import AS7343Preprocessor

except ImportError:
    from config import (
        CHANNELS,
        TARGET,
        GROUP,
        TRAIN_PATH,
        MODEL_DIR,
    )
    from ml.src.preprocessing import AS7343Preprocessor


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_DIR = Path(MODEL_DIR)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

ANOMALY_MODEL_PATH = MODEL_DIR / "anomaly_model.joblib"

SENSOR_NAME = "AS7343"
MODEL_VERSION = "4.0"

MIN_PHYSICAL_SAMPLES_PER_MEDICINE = 3

# The current dataset contains only genuine medicines.
# This model therefore learns genuine reference distributions.
#
# Use normalized spectral channels only. With very few physical
# samples, the original 47-feature representation was too large.
#
# The frontend sends one median-aggregated spectrum, so training
# also uses one median-aggregated spectrum per physical sample.


# ============================================================
# LOAD AND VALIDATE TRAINING DATA
# ============================================================

def load_training_data():

    train_path = Path(TRAIN_PATH)

    if not train_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found:\n{train_path}"
        )

    df = pd.read_csv(train_path)

    required_columns = CHANNELS + [TARGET, GROUP]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Training dataset is empty.")

    if df[TARGET].isna().any():
        raise ValueError(
            f"Missing values in target column '{TARGET}'."
        )

    if df[GROUP].isna().any():
        raise ValueError(
            f"Missing values in sample identifier '{GROUP}'."
        )

    df[TARGET] = df[TARGET].astype(str).str.strip()
    df[GROUP] = df[GROUP].astype(str).str.strip()

    if (df[TARGET] == "").any():
        raise ValueError("Empty medicine labels found.")

    if (df[GROUP] == "").any():
        raise ValueError("Empty sample IDs found.")

    for channel in CHANNELS:
        df[channel] = pd.to_numeric(
            df[channel],
            errors="coerce",
        )

    spectral_data = df[CHANNELS].to_numpy(dtype=float)

    if not np.isfinite(spectral_data).all():

        invalid_counts = df[CHANNELS].isna().sum()
        invalid_counts = invalid_counts[invalid_counts > 0]

        raise ValueError(
            "Missing or non-finite spectral values found:\n"
            f"{invalid_counts.to_dict()}"
        )

    if (spectral_data < 0).any():
        raise ValueError(
            "Negative spectral readings found."
        )

    print("\n" + "=" * 65)
    print("AS7343 ANOMALY TRAINING DATA")
    print("=" * 65)

    print(f"\nIndividual measurements: {len(df)}")

    print(
        "Physical samples:",
        df[[TARGET, GROUP]].drop_duplicates().shape[0],
    )

    print("\nMeasurements per medicine:")
    print(df[TARGET].value_counts())

    print("\nPhysical samples per medicine:")
    print(
        df.groupby(TARGET)[GROUP].nunique()
    )

    return df


# ============================================================
# AGGREGATE RAW MEASUREMENTS BY PHYSICAL SAMPLE
# ============================================================

def aggregate_physical_samples(df):

    print("\n" + "=" * 65)
    print("AGGREGATING PHYSICAL SAMPLES")
    print("=" * 65)

    # IMPORTANT:
    # Aggregate raw channel values before feature engineering.
    #
    # Grouping by both medicine and sample_id prevents accidental
    # merging of samples if IDs are reused between medicines.

    aggregated = (
        df.groupby(
            [TARGET, GROUP],
            as_index=False,
            sort=True,
        )[CHANNELS]
        .median()
    )

    if aggregated.empty:
        raise ValueError(
            "No physical samples were produced during aggregation."
        )

    if aggregated.duplicated([TARGET, GROUP]).any():
        raise ValueError(
            "Duplicate medicine/sample_id combinations remain "
            "after aggregation."
        )

    values = aggregated[CHANNELS].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Aggregated data contains non-finite values."
        )

    print(
        f"\nOriginal individual measurements: {len(df)}"
    )

    print(
        f"Aggregated physical samples: {len(aggregated)}"
    )

    print("\nPhysical samples per medicine:")
    print(
        aggregated.groupby(TARGET)[GROUP].nunique()
    )

    return aggregated


# ============================================================
# CREATE PREPROCESSOR
# ============================================================

def create_preprocessor():

    return AS7343Preprocessor(
        use_raw=False,
        use_normalized=True,
        use_ratios=False,
        use_differences=False,
        use_slopes=False,
        use_standard_scaling=False,
    )


# ============================================================
# CREATE ENGINEERED FEATURES
# ============================================================

def create_engineered_features(
    sample_df,
    preprocessor,
):

    X = sample_df[CHANNELS].copy()

    print("\n" + "=" * 65)
    print("FEATURE ENGINEERING")
    print("=" * 65)

    transformed = preprocessor.fit_transform(X)

    feature_names = list(
        preprocessor.get_feature_names_out()
    )

    X_features = pd.DataFrame(
        np.asarray(transformed, dtype=float),
        columns=feature_names,
        index=sample_df.index,
    )

    X_features = X_features.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if X_features.isna().all().any():
        bad_features = X_features.columns[
            X_features.isna().all()
        ].tolist()

        raise ValueError(
            f"Entirely missing engineered features: {bad_features}"
        )

    print(f"\nPhysical samples: {len(X_features)}")
    print(f"Engineered features: {X_features.shape[1]}")

    print("\nFeature names:")
    for name in feature_names:
        print(f"  - {name}")

    return X_features


# ============================================================
# FIT SHARED IMPUTER
# ============================================================

def fit_feature_imputer(X_features):

    imputer = SimpleImputer(strategy="median")

    X_imputed = imputer.fit_transform(X_features)

    X_imputed = np.asarray(
        X_imputed,
        dtype=float,
    )

    if not np.isfinite(X_imputed).all():
        raise ValueError(
            "Non-finite values remain after imputation."
        )

    if X_imputed.shape[1] != X_features.shape[1]:
        raise ValueError(
            "Imputer changed the feature count. "
            "Check for entirely missing features."
        )

    return imputer, X_imputed


# ============================================================
# FIT A MEDICINE-SPECIFIC MODEL
# ============================================================

def fit_profile_model(X):

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    covariance = LedoitWolf(
        assume_centered=False
    )

    covariance.fit(X_scaled)

    return scaler, covariance


# ============================================================
# CALCULATE LEAVE-ONE-PHYSICAL-SAMPLE-OUT SCORES
# ============================================================

def calculate_leave_one_out_scores(X, medicine):

    n_samples = len(X)

    if n_samples < 3:
        raise ValueError(
            f"{medicine} has only {n_samples} physical samples. "
            "At least 3 are required for leave-one-out scoring."
        )

    scores = np.zeros(n_samples, dtype=float)

    for held_out_index in range(n_samples):

        train_mask = np.ones(
            n_samples,
            dtype=bool,
        )

        train_mask[held_out_index] = False

        X_fold_train = X[train_mask]
        X_fold_test = X[[held_out_index]]

        # Fit scaler and covariance without the held-out sample.
        fold_scaler, fold_covariance = fit_profile_model(
            X_fold_train
        )

        X_test_scaled = fold_scaler.transform(
            X_fold_test
        )

        score = fold_covariance.mahalanobis(
            X_test_scaled
        )[0]

        if not np.isfinite(score):
            raise ValueError(
                f"Invalid leave-one-out score for {medicine}, "
                f"sample index {held_out_index}."
            )

        scores[held_out_index] = float(score)

    return scores


# ============================================================
# BUILD MEDICINE-SPECIFIC REFERENCE PROFILE
# ============================================================

def build_medicine_profile(
    X_medicine,
    medicine,
    sample_ids,
    n_measurements,
    feature_names,
):

    n_samples = len(X_medicine)

    print("\n" + "-" * 65)
    print(f"Building profile: {medicine}")
    print("-" * 65)

    print(f"Individual measurements: {n_measurements}")
    print(f"Physical samples: {n_samples}")
    print(f"Features: {X_medicine.shape[1]}")

    if n_samples < MIN_PHYSICAL_SAMPLES_PER_MEDICINE:
        raise ValueError(
            f"{medicine} has {n_samples} physical samples. "
            f"At least {MIN_PHYSICAL_SAMPLES_PER_MEDICINE} "
            "are required."
        )

    # --------------------------------------------------------
    # Final model: fit on all physical-sample rows
    # --------------------------------------------------------

    scaler, covariance = fit_profile_model(
        X_medicine
    )

    # --------------------------------------------------------
    # Calibration reference scores: leave one sample out
    # --------------------------------------------------------

    reference_scores = calculate_leave_one_out_scores(
        X_medicine,
        medicine,
    )

    # Scores from the final full-data model are retained for
    # diagnostics only. Do not use these for calibration.

    X_scaled_full = scaler.transform(X_medicine)

    in_sample_scores = covariance.mahalanobis(
        X_scaled_full
    )

    sample_ids = [
        str(sample_id)
        for sample_id in sample_ids
    ]

    profile = {
        "medicine": medicine,

        "scaler": scaler,
        "covariance": covariance,

        # Out-of-fold scores used by anomaly_calibration.py.
        "training_sample_scores": reference_scores,

        "training_sample_ids": sample_ids,

        # Full-model in-sample scores are diagnostic only.
        "in_sample_training_scores": np.asarray(
            in_sample_scores,
            dtype=float,
        ),

        "n_measurements": int(n_measurements),
        "n_reference_samples": int(n_samples),

        "feature_names": list(feature_names),

        "scoring_method": "leave_one_physical_sample_out",
    }

    print(
        "\nLeave-one-out score range:",
        f"{np.min(reference_scores):.4f}",
        "to",
        f"{np.max(reference_scores):.4f}",
    )

    print(
        "Leave-one-out score median:",
        f"{np.median(reference_scores):.4f}",
    )

    return profile


# ============================================================
# TRAIN MEDICINE-AWARE ANOMALY MODEL
# ============================================================

def train_medicine_aware_model(
    raw_df,
    sample_df,
    X_features,
):

    profiles = {}

    imputer, X_imputed = fit_feature_imputer(
        X_features
    )

    X_imputed_df = pd.DataFrame(
        X_imputed,
        columns=X_features.columns,
        index=sample_df.index,
    )

    medicines = sorted(
        sample_df[TARGET].unique()
    )

    for medicine in medicines:

        sample_mask = (
            sample_df[TARGET] == medicine
        )

        medicine_samples = sample_df.loc[
            sample_mask
        ]

        X_medicine = X_imputed_df.loc[
            sample_mask
        ].to_numpy(dtype=float)

        sample_ids = (
            medicine_samples[GROUP]
            .astype(str)
            .tolist()
        )

        n_physical_samples = len(medicine_samples)

        raw_medicine = raw_df[
            raw_df[TARGET] == medicine
        ]

        n_measurements = len(raw_medicine)

        print("\n" + "-" * 65)
        print(f"Medicine: {medicine}")
        print(f"Measurements: {n_measurements}")
        print(f"Physical samples: {n_physical_samples}")

        if n_physical_samples < MIN_PHYSICAL_SAMPLES_PER_MEDICINE:
            print(
                f"Skipping {medicine}: only "
                f"{n_physical_samples} physical samples."
            )
            continue

        profile = build_medicine_profile(
            X_medicine=X_medicine,
            medicine=medicine,
            sample_ids=sample_ids,
            n_measurements=n_measurements,
            feature_names=X_features.columns,
        )

        profiles[medicine] = profile

    if not profiles:
        raise ValueError(
            "No medicine profiles could be trained."
        )

    return profiles, imputer


# ============================================================
# SAVE MODEL
# ============================================================

def save_model(
    profiles,
    preprocessor,
    imputer,
    feature_names,
):

    model_package = {
        "model_type": "medicine_aware_mahalanobis",
        "version": MODEL_VERSION,
        "sensor": SENSOR_NAME,

        "training_unit": "physical_sample_median",
        "calibration_unit": "physical_sample_leave_one_out",
        "scoring_method": "leave_one_physical_sample_out",

        "channels": list(CHANNELS),
        "target": TARGET,
        "group": GROUP,

        "genuine_label": "GENUINE",

        "preprocessor": preprocessor,
        "imputer": imputer,

        "feature_names": list(feature_names),

        "medicine_profiles": profiles,
    }

    joblib.dump(
        model_package,
        ANOMALY_MODEL_PATH,
    )

    print("\n" + "=" * 65)
    print("ANOMALY MODEL SAVED")
    print("=" * 65)

    print(f"\nModel path:\n{ANOMALY_MODEL_PATH}")

    print("\nMedicines included:")

    for medicine, profile in profiles.items():
        print(
            f"  - {medicine}: "
            f"{profile['n_measurements']} readings, "
            f"{profile['n_reference_samples']} physical samples"
        )


# ============================================================
# PRINT SUMMARY
# ============================================================

def print_model_summary(profiles):

    rows = []

    for medicine, profile in profiles.items():

        scores = profile["training_sample_scores"]

        rows.append({
            "medicine": medicine,
            "measurements": profile["n_measurements"],
            "physical_samples": profile["n_reference_samples"],
            "features": len(profile["feature_names"]),
            "loo_score_min": float(np.min(scores)),
            "loo_score_median": float(np.median(scores)),
            "loo_score_max": float(np.max(scores)),
        })

    print("\n" + "=" * 65)
    print("ANOMALY MODEL SUMMARY")
    print("=" * 65)

    print(
        pd.DataFrame(rows).to_string(index=False)
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 65)
    print("STARTING AS7343 COVARIANCE ANOMALY TRAINING (v4.0)")
    print("=" * 65)

    # 1. Load individual training readings.
    raw_df = load_training_data()

    # 2. Aggregate raw channel values by physical sample.
    sample_df = aggregate_physical_samples(raw_df)

    # 3. Create the preprocessor.
    preprocessor = create_preprocessor()

    # 4. Engineer features from physical-sample medians.
    X_features = create_engineered_features(
        sample_df,
        preprocessor,
    )

    # 5. Train medicine-specific models.
    profiles, imputer = train_medicine_aware_model(
        raw_df=raw_df,
        sample_df=sample_df,
        X_features=X_features,
    )

    # 6. Print summary.
    print_model_summary(profiles)

    # 7. Save the model package.
    save_model(
        profiles=profiles,
        preprocessor=preprocessor,
        imputer=imputer,
        feature_names=X_features.columns,
    )

    print("\n" + "=" * 65)
    print("AS7343 ANOMALY TRAINING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
