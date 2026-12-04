
import pandas as pd
import numpy as np
from pathlib import Path

from .config import (
    DATA_DIR,
    CHANNELS,
    READINGS_PER_SCAN,
    TARGET,
    GROUP,
)

# Raw dataset location
RAW_DATASET_PATH = DATA_DIR / "raw" / "medicine_spectral_as7343.csv"


def load_data(path=None):
    """
    Load and validate the AS7343 medicine spectral dataset.

    Expected dataset:
    - 11 AS7343 sensor channels (as defined in config.py)
    - 100 measurements per physical sample
    - Medicine label for each measurement
    - Unique measurement_id within each physical sample
    """

    file_path = Path(path) if path else RAW_DATASET_PATH

    # Check whether dataset exists
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # Load CSV
    df = pd.read_csv(file_path)

    print(f"\nLoaded dataset: {file_path}")
    print(f"Dataset shape: {df.shape}")

    # Check required columns
    required_columns = [
        GROUP,
        TARGET,
        "batch_id",
        "manufacturer",
        "measurement_id",
        "millis",
        *CHANNELS,
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Check missing values in important columns
    if df[[GROUP, TARGET]].isnull().any().any():
        raise ValueError(
            "Missing sample_id or medicine values found."
        )

    # Check metadata columns
    metadata_columns = [
        "batch_id",
        "manufacturer",
        "measurement_id",
        "millis",
    ]

    if df[metadata_columns].isnull().any().any():
        raise ValueError(
            "Missing values found in metadata columns."
        )

    # Convert sensor readings to numeric
    df[CHANNELS] = df[CHANNELS].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Check missing or non-numeric sensor readings
    if df[CHANNELS].isnull().any().any():
        raise ValueError(
            "Missing or non-numeric sensor readings found."
        )

    # Check infinite values
    if not np.isfinite(df[CHANNELS].to_numpy()).all():
        raise ValueError(
            "Infinite sensor values found."
        )

    # Check that each physical sample has one medicine label
    labels_per_sample = df.groupby(GROUP)[TARGET].nunique()

    if (labels_per_sample > 1).any():
        invalid_samples = labels_per_sample[
            labels_per_sample > 1
        ].index.tolist()

        raise ValueError(
            f"A sample_id has multiple medicine labels: "
            f"{invalid_samples}"
        )

    # Check number of measurements per physical sample
    readings_per_sample = df.groupby(GROUP).size()

    invalid_samples = readings_per_sample[
        readings_per_sample != READINGS_PER_SCAN
    ]

    if not invalid_samples.empty:
        raise ValueError(
            f"Expected {READINGS_PER_SCAN} readings per sample. "
            f"Invalid samples: {invalid_samples.to_dict()}"
        )

    # Check duplicate measurement IDs within a sample
    if df.duplicated([GROUP, "measurement_id"]).any():
        raise ValueError(
            "Duplicate measurement_id found within a sample."
        )

    # Dataset summary
    print("\nDataset validation successful!")
    print(f"Total measurements: {len(df)}")
    print(f"Unique samples: {df[GROUP].nunique()}")
    print(f"Measurements per sample: {READINGS_PER_SCAN}")
    print(f"Medicine classes: {df[TARGET].nunique()}")

    print("\nMedicine distribution:")
    print(
        df.groupby(GROUP)[TARGET]
        .first()
        .value_counts()
    )

    print("\nSensor channels:")
    print(CHANNELS)

    return df


if __name__ == "__main__":

    df = load_data()

    print("\nFirst five rows:")
    print(df.head())

    print("\nSensor readings:")
    print(df[CHANNELS].head())
