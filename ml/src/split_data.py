
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split

try:
    from .config import (
        DATASET_PATH,
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
        TARGET,
        GROUP,
        RANDOM_STATE,
    )
except ImportError:
    from config import (
        DATASET_PATH,
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
        TARGET,
        GROUP,
        RANDOM_STATE,
    )


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not Path(DATASET_PATH).exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    print("\nDataset loaded.")
    print("Dataset shape:", df.shape)

    return df


# ============================================================
# VALIDATE SAMPLE INFORMATION
# ============================================================

def create_sample_table(df):

    required_columns = [
        GROUP,
        TARGET,
    ]

    for column in required_columns:

        if column not in df.columns:
            raise ValueError(
                f"{column} column not found in dataset."
            )

    # Each physical sample must have exactly one label.
    label_counts = df.groupby(GROUP)[TARGET].nunique()

    if (label_counts != 1).any():
        raise ValueError(
            "A sample_id has multiple medicine labels."
        )

    # One row per physical sample.
    sample_table = (
        df[[GROUP, TARGET]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    print("\nUnique physical samples:", len(sample_table))

    print("\nPhysical sample distribution:")
    print(sample_table[TARGET].value_counts())

    return sample_table


# ============================================================
# GROUP-LEVEL STRATIFIED SPLIT
# ============================================================

def split_data(df):

    sample_table = create_sample_table(df)

    labels = sample_table[TARGET]

    # --------------------------------------------------------
    # First split: 80% remaining, 20% test
    # --------------------------------------------------------

    train_validation_samples, test_samples = train_test_split(
        sample_table,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=labels,
    )

    # --------------------------------------------------------
    # Second split: 75% train, 25% validation
    # of the remaining 80%.
    #
    # Final approximate proportions:
    # Train      = 60%
    # Validation = 20%
    # Test       = 20%
    # --------------------------------------------------------

    train_samples, validation_samples = train_test_split(
        train_validation_samples,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=train_validation_samples[TARGET],
    )

    # --------------------------------------------------------
    # Extract sample IDs
    # --------------------------------------------------------

    train_ids = set(train_samples[GROUP])
    validation_ids = set(validation_samples[GROUP])
    test_ids = set(test_samples[GROUP])

    # --------------------------------------------------------
    # Check for sample leakage
    # --------------------------------------------------------

    if train_ids & validation_ids:
        raise ValueError(
            "Sample leakage between training and validation."
        )

    if train_ids & test_ids:
        raise ValueError(
            "Sample leakage between training and test."
        )

    if validation_ids & test_ids:
        raise ValueError(
            "Sample leakage between validation and test."
        )

    # --------------------------------------------------------
    # Retrieve ALL measurement rows for each sample
    # --------------------------------------------------------

    train_df = df[
        df[GROUP].isin(train_ids)
    ].copy()

    validation_df = df[
        df[GROUP].isin(validation_ids)
    ].copy()

    test_df = df[
        df[GROUP].isin(test_ids)
    ].copy()

    return (
        train_df.reset_index(drop=True),
        validation_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


# ============================================================
# SAVE DATA
# ============================================================

def save_data(train_df, validation_df, test_df):

    # Ensure output directories exist.
    for path in [
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
    ]:
        Path(path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

    train_df.to_csv(TRAIN_PATH, index=False)

    validation_df.to_csv(
        VALIDATION_PATH,
        index=False
    )

    test_df.to_csv(TEST_PATH, index=False)

    print("\n" + "=" * 60)
    print("DATASET SPLIT SUMMARY")
    print("=" * 60)

    datasets = {
        "TRAIN": train_df,
        "VALIDATION": validation_df,
        "TEST": test_df,
    }

    for name, data in datasets.items():

        print(f"\n{name}")

        print("Measurement rows:", len(data))

        print("Unique physical samples:", data[GROUP].nunique())

        print("\nMedicine distribution by physical sample:")

        print(
            data[[GROUP, TARGET]]
            .drop_duplicates()[TARGET]
            .value_counts()
        )

        print("\nMedicine distribution by measurement rows:")

        print(data[TARGET].value_counts())

    # --------------------------------------------------------
    # Verify that all rows are accounted for
    # --------------------------------------------------------

    total_rows = (
        len(train_df)
        + len(validation_df)
        + len(test_df)
    )

    if total_rows == 0:
        raise ValueError("No data was assigned to the splits.")

    # --------------------------------------------------------
    # Verify no group leakage
    # --------------------------------------------------------

    train_ids = set(train_df[GROUP])
    validation_ids = set(validation_df[GROUP])
    test_ids = set(test_df[GROUP])

    assert not (train_ids & validation_ids)
    assert not (train_ids & test_ids)
    assert not (validation_ids & test_ids)

    print("\nSample overlap verification: PASSED")

    print("\nFiles saved:")
    print("Train:", TRAIN_PATH)
    print("Validation:", VALIDATION_PATH)
    print("Test:", TEST_PATH)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    df = load_data()

    train_df, validation_df, test_df = split_data(df)

    save_data(
        train_df,
        validation_df,
        test_df
    )
