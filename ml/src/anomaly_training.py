from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.covariance import LedoitWolf
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


# ============================================================
# IMPORT CONFIGURATION AND PREPROCESSOR
# ============================================================

try:
    from .config import (
        CHANNELS,
        TARGET,
        GROUP,
        TRAIN_PATH,
        MODEL_DIR,
    )

    from .preprocessing import AS7343Preprocessor

except ImportError:  # pragma: no cover
    from config import (
        CHANNELS,
        TARGET,
        GROUP,
        TRAIN_PATH,
        MODEL_DIR,
    )

    from preprocessing import AS7343Preprocessor


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_DIR = Path(MODEL_DIR)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

ANOMALY_MODEL_PATH = MODEL_DIR / "anomaly_model.joblib"

SENSOR_NAME = "AS7343"

MODEL_VERSION = "2.0"

# Minimum number of independent physical samples required
# for building a medicine-specific reference profile.
MIN_PHYSICAL_SAMPLES_PER_MEDICINE = 3

# The current dataset contains only genuine medicine.
# Therefore, every training measurement is treated as a
# genuine reference measurement.


# ============================================================
# LOAD TRAINING DATA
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
            "Missing required columns in train.csv: "
            f"{missing_columns}"
        )

    if df.empty:
        raise ValueError(
            "The training dataset is empty."
        )

    # --------------------------------------------------------
    # Validate medicine labels
    # --------------------------------------------------------

    if df[TARGET].isna().any():
        raise ValueError(
            f"Missing values found in target column '{TARGET}'."
        )

    df[TARGET] = df[TARGET].astype(str).str.strip()

    if (df[TARGET] == "").any():
        raise ValueError(
            "Empty medicine labels found in the dataset."
        )

    # --------------------------------------------------------
    # Validate physical sample identifiers
    # --------------------------------------------------------

    if df[GROUP].isna().any():
        raise ValueError(
            f"Missing values found in '{GROUP}'. "
            "Every measurement must belong to a physical sample."
        )

    df[GROUP] = df[GROUP].astype(str).str.strip()

    if (df[GROUP] == "").any():
        raise ValueError(
            "Empty sample_id values found in the dataset."
        )

    # --------------------------------------------------------
    # Validate spectral measurements
    # --------------------------------------------------------

    for channel in CHANNELS:

        df[channel] = pd.to_numeric(
            df[channel],
            errors="coerce"
        )

    spectral_data = df[CHANNELS].to_numpy(dtype=float)

    if not np.isfinite(spectral_data).all():

        invalid_counts = (
            df[CHANNELS]
            .isna()
            .sum()
        )

        invalid_counts = invalid_counts[
            invalid_counts > 0
        ]

        raise ValueError(
            "Missing or non-finite spectral measurements found.\n"
            f"{invalid_counts.to_dict()}"
        )

    # --------------------------------------------------------
    # Current dataset contains only genuine medicines
    # --------------------------------------------------------

    genuine_df = df.copy()

    print("\n" + "=" * 65)
    print("AS7343 ANOMALY TRAINING DATA")
    print("=" * 65)

    print(
        f"\nDataset shape: {genuine_df.shape}"
    )

    print(
        "\nTraining unit: Individual measurement"
    )

    print(
        "Reference type: Genuine medicine"
    )

    print(
        f"Total measurements: {len(genuine_df)}"
    )

    print(
        f"Total physical samples: "
        f"{genuine_df[GROUP].nunique()}"
    )

    print(
        "\nMeasurements per medicine:"
    )

    print(
        genuine_df[TARGET].value_counts()
    )

    print(
        "\nPhysical samples per medicine:"
    )

    physical_sample_counts = (
        genuine_df.groupby(TARGET)[GROUP]
        .nunique()
    )

    print(physical_sample_counts)

    return genuine_df


# ============================================================
# CREATE AS7343 PREPROCESSOR
# ============================================================

def create_preprocessor():

    return AS7343Preprocessor(
        use_normalized=True,
        use_ratios=True,
        use_differences=True,
        use_slopes=True,
        use_standard_scaling=False,
    )


# ============================================================
# CREATE ENGINEERED FEATURES
# ============================================================

def create_engineered_features(
    df,
    preprocessor,
):

    X = df[CHANNELS].copy()

    print("\n" + "=" * 65)
    print("FEATURE ENGINEERING")
    print("=" * 65)

    # Fit preprocessing on the genuine training measurements.
    # The same fitted preprocessor must be reused during inference.

    transformed = preprocessor.fit_transform(X)

    feature_names = list(
        preprocessor.get_feature_names_out()
    )

    X_features = pd.DataFrame(
        np.asarray(transformed),
        columns=feature_names,
        index=df.index,
    )

    # --------------------------------------------------------
    # Handle invalid engineered values
    # --------------------------------------------------------

    X_features = X_features.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Remove features that are entirely missing.
    all_missing_features = [
        column
        for column in X_features.columns
        if X_features[column].isna().all()
    ]

    if all_missing_features:
        raise ValueError(
            "The preprocessor generated entirely missing features: "
            f"{all_missing_features}"
        )

    if X_features.empty or X_features.shape[1] == 0:
        raise ValueError(
            "No usable features were generated."
        )

    print(
        f"\nNumber of measurements: {len(X_features)}"
    )

    print(
        f"Number of engineered features: "
        f"{X_features.shape[1]}"
    )

    print("\nEngineered feature names:")

    for feature in X_features.columns:
        print(f"  - {feature}")

    return X_features


# ============================================================
# FIT FEATURE IMPUTER
# ============================================================

def fit_feature_imputer(X_features):

    print("\n" + "=" * 65)
    print("FEATURE IMPUTATION")
    print("=" * 65)

    imputer = SimpleImputer(
        strategy="median"
    )

    X_imputed = imputer.fit_transform(
        X_features
    )

    X_imputed = np.asarray(
        X_imputed,
        dtype=float,
    )

    if not np.isfinite(X_imputed).all():
        raise ValueError(
            "Non-finite values remain after feature imputation."
        )

    print(
        f"\nFeature count after imputation: "
        f"{X_imputed.shape[1]}"
    )

    return imputer, X_imputed


# ============================================================
# BUILD MEDICINE-SPECIFIC REFERENCE PROFILE
# ============================================================

def build_medicine_profile(
    X_medicine,
    medicine,
    sample_ids,
    feature_names,
):

    print("\n" + "-" * 65)
    print(f"Building reference profile: {medicine}")
    print("-" * 65)

    n_measurements = len(X_medicine)

    n_physical_samples = len(
        np.unique(sample_ids)
    )

    print(
        f"Individual measurements: {n_measurements}"
    )

    print(
        f"Independent physical samples: "
        f"{n_physical_samples}"
    )

    # --------------------------------------------------------
    # Standardize features for this medicine
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        X_medicine
    )

    # --------------------------------------------------------
    # Estimate covariance
    # --------------------------------------------------------

    # LedoitWolf applies covariance shrinkage.
    # This is generally more stable than ordinary empirical
    # covariance when the number of features is relatively
    # large compared with the number of training observations.

    covariance = LedoitWolf(
        assume_centered=False
    )

    covariance.fit(X_scaled)

    # --------------------------------------------------------
    # Calculate individual measurement anomaly scores
    # --------------------------------------------------------

    measurement_scores = covariance.mahalanobis(
        X_scaled
    )

    measurement_scores = np.asarray(
        measurement_scores,
        dtype=float,
    )

    if not np.isfinite(measurement_scores).all():
        raise ValueError(
            f"Invalid anomaly scores generated for {medicine}."
        )

    # --------------------------------------------------------
    # Calculate physical-sample-level scores
    # --------------------------------------------------------

    # Multiple measurements from one physical sample are
    # correlated. Therefore, they must not be treated as
    # independent physical samples during calibration.

    score_df = pd.DataFrame({
        "sample_id": sample_ids,
        "anomaly_score": measurement_scores,
    })

    sample_score_df = (
        score_df.groupby("sample_id")["anomaly_score"]
        .median()
        .reset_index()
    )

    training_sample_scores = (
        sample_score_df["anomaly_score"]
        .to_numpy(dtype=float)
    )

    training_sample_ids = (
        sample_score_df["sample_id"]
        .astype(str)
        .to_list()
    )

    # --------------------------------------------------------
    # Print profile statistics
    # --------------------------------------------------------

    print(
        f"\nMean measurement score: "
        f"{np.mean(measurement_scores):.4f}"
    )

    print(
        f"Median measurement score: "
        f"{np.median(measurement_scores):.4f}"
    )

    print(
        f"Mean physical-sample score: "
        f"{np.mean(training_sample_scores):.4f}"
    )

    print(
        f"Median physical-sample score: "
        f"{np.median(training_sample_scores):.4f}"
    )

    # --------------------------------------------------------
    # Store medicine-specific profile
    # --------------------------------------------------------

    profile = {

        "medicine": medicine,

        "scaler": scaler,

        "covariance": covariance,

        # Scores for individual measurements.
        "training_scores": measurement_scores,

        # Scores aggregated by physical sample.
        "training_sample_scores": training_sample_scores,

        "training_sample_ids": training_sample_ids,

        "n_measurements": n_measurements,

        "n_reference_samples": n_physical_samples,

        "feature_names": list(feature_names),
    }

    return profile


# ============================================================
# TRAIN MEDICINE-AWARE ANOMALY MODEL
# ============================================================

def train_medicine_aware_model(
    df,
    X_features,
):

    profiles = {}

    medicines = sorted(
        df[TARGET].unique()
    )

    print("\n" + "=" * 65)
    print("BUILDING MEDICINE-AWARE ANOMALY MODEL")
    print("=" * 65)

    # --------------------------------------------------------
    # Fit one shared imputer on all genuine training rows
    # --------------------------------------------------------

    imputer, X_imputed = fit_feature_imputer(
        X_features
    )

    # Map the imputed array back to measurement indices.
    X_imputed_df = pd.DataFrame(
        X_imputed,
        index=df.index,
    )

    # --------------------------------------------------------
    # Build a separate profile for each medicine
    # --------------------------------------------------------

    for medicine in medicines:

        mask = (
            df[TARGET] == medicine
        )

        medicine_df = df.loc[mask]

        X_medicine = (
            X_imputed_df.loc[mask]
            .to_numpy(dtype=float)
        )

        sample_ids = (
            medicine_df[GROUP]
            .astype(str)
            .to_numpy()
        )

        physical_sample_count = len(
            np.unique(sample_ids)
        )

        print("\n" + "-" * 65)
        print(f"Medicine: {medicine}")
        print(
            f"Measurements: {len(medicine_df)}"
        )
        print(
            f"Physical samples: {physical_sample_count}"
        )

        # ----------------------------------------------------
        # Require enough independent physical samples
        # ----------------------------------------------------

        if (
            physical_sample_count
            < MIN_PHYSICAL_SAMPLES_PER_MEDICINE
        ):

            print(
                f"Skipping {medicine}: requires at least "
                f"{MIN_PHYSICAL_SAMPLES_PER_MEDICINE} "
                "physical samples in the training split."
            )

            continue

        # ----------------------------------------------------
        # Build profile
        # ----------------------------------------------------

        profile = build_medicine_profile(
            X_medicine=X_medicine,
            medicine=medicine,
            sample_ids=sample_ids,
            feature_names=X_features.columns,
        )

        profiles[medicine] = profile

    if not profiles:
        raise ValueError(
            "No medicine has enough physical samples to "
            "build an anomaly reference profile."
        )

    return profiles, imputer


# ============================================================
# SAVE ANOMALY MODEL
# ============================================================

def save_model(
    profiles,
    preprocessor,
    imputer,
    feature_names,
):

    model_package = {

        # ----------------------------------------------------
        # Model information
        # ----------------------------------------------------

        "model_type": "medicine_aware_mahalanobis",

        "version": MODEL_VERSION,

        "sensor": SENSOR_NAME,

        "training_unit": "individual_measurement",

        "calibration_unit": "physical_sample",

        # ----------------------------------------------------
        # Dataset information
        # ----------------------------------------------------

        "channels": list(CHANNELS),

        "target": TARGET,

        "group": GROUP,

        # All current training observations are genuine.
        "genuine_label": "GENUINE",

        # ----------------------------------------------------
        # Preprocessing objects
        # ----------------------------------------------------

        "preprocessor": preprocessor,

        "imputer": imputer,

        "feature_names": list(feature_names),

        # ----------------------------------------------------
        # Medicine-specific profiles
        # ----------------------------------------------------

        "medicine_profiles": profiles,
    }

    joblib.dump(
        model_package,
        ANOMALY_MODEL_PATH,
    )

    print("\n" + "=" * 65)
    print("ANOMALY MODEL SAVED")
    print("=" * 65)

    print(
        f"\nModel path:\n{ANOMALY_MODEL_PATH}"
    )

    print("\nMedicines included:")

    for medicine, profile in profiles.items():

        print(
            f"  - {medicine}: "
            f"{profile['n_measurements']} measurements, "
            f"{profile['n_reference_samples']} physical samples"
        )


# ============================================================
# PRINT MODEL SUMMARY
# ============================================================

def print_model_summary(profiles):

    print("\n" + "=" * 65)
    print("ANOMALY MODEL SUMMARY")
    print("=" * 65)

    summary_rows = []

    for medicine, profile in profiles.items():

        measurement_scores = profile[
            "training_scores"
        ]

        sample_scores = profile[
            "training_sample_scores"
        ]

        summary_rows.append({

            "medicine": medicine,

            "measurements": profile[
                "n_measurements"
            ],

            "physical_samples": profile[
                "n_reference_samples"
            ],

            "mean_measurement_score": np.mean(
                measurement_scores
            ),

            "median_measurement_score": np.median(
                measurement_scores
            ),

            "mean_sample_score": np.mean(
                sample_scores
            ),

            "median_sample_score": np.median(
                sample_scores
            ),

        })

    summary_df = pd.DataFrame(
        summary_rows
    )

    print(
        summary_df.to_string(
            index=False
        )
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 65)
    print("STARTING AS7343 MEDICINE-AWARE ANOMALY TRAINING")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Load training data
    # --------------------------------------------------------

    df = load_training_data()

    # --------------------------------------------------------
    # 2. Create preprocessor
    # --------------------------------------------------------

    preprocessor = create_preprocessor()

    # --------------------------------------------------------
    # 3. Generate engineered features
    # --------------------------------------------------------

    X_features = create_engineered_features(
        df,
        preprocessor,
    )

    # --------------------------------------------------------
    # 4. Train medicine-specific anomaly profiles
    # --------------------------------------------------------

    profiles, imputer = train_medicine_aware_model(
        df,
        X_features,
    )

    # --------------------------------------------------------
    # 5. Print summary
    # --------------------------------------------------------

    print_model_summary(
        profiles
    )

    # --------------------------------------------------------
    # 6. Save complete model package
    # --------------------------------------------------------

    save_model(
        profiles=profiles,
        preprocessor=preprocessor,
        imputer=imputer,
        feature_names=X_features.columns,
    )

    print("\n" + "=" * 65)
    print("AS7343 ANOMALY TRAINING COMPLETED")
    print("=" * 65)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()