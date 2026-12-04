import pandas as pd
import numpy as np
from pathlib import Path

try:
    from .config import (
        DATASET_PATH,
        SENSOR_CHANNELS,
        READINGS_PER_SCAN,
        TARGET,
        GROUP,
    )
except ImportError:
    from config import (
        DATASET_PATH,
        SENSOR_CHANNELS,
        READINGS_PER_SCAN,
        TARGET,
        GROUP,
    )


def load_data(path=None):
    """
    Load and validate the AS7343 medicine spectral dataset.

    Expected dataset:
    - 13 AS7343 sensor channels
    - 100 measurements per physical sample
    - Medicine label for each sample
    """

    file_path = Path(path) if path else Path(DATASET_PATH)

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
        *SENSOR_CHANNELS,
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

    # Convert sensor readings to numeric
    df[SENSOR_CHANNELS] = df[SENSOR_CHANNELS].apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Check missing or non-numeric sensor readings
    if df[SENSOR_CHANNELS].isnull().any().any():
        raise ValueError(
            "Missing or non-numeric sensor readings found."
        )

    # Check infinite values
    if not np.isfinite(df[SENSOR_CHANNELS].to_numpy()).all():
        raise ValueError(
            "Infinite sensor values found."
        )

    # Check that each physical sample has one medicine label
    labels_per_sample = df.groupby(GROUP)[TARGET].nunique()

    if (labels_per_sample > 1).any():
        raise ValueError(
            "A sample_id has multiple medicine labels."
        )

    # Check number of measurements per sample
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

    return df


if __name__ == "__main__":

    df = load_data()

    print("\nFirst five rows:")
    print(df.head())

    print("\nSensor channels:")
    print(df[SENSOR_CHANNELS].head())