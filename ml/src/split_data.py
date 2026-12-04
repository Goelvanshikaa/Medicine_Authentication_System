
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

from .config import (
    DATA_DIR,
    PROCESSED_DIR,
    TRAIN_PATH,
    TEST_PATH,
    TARGET,
    GROUP,
    RANDOM_STATE,
)

# Raw dataset path
DATASET_PATH = DATA_DIR / "raw" / "medicine_spectral_as7343.csv"

# Validation path (not currently defined in config.py)
VALIDATION_PATH = PROCESSED_DIR / "validation.csv"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    print("\nDataset loaded.")
    print("Dataset shape:", df.shape)

    return df


# ============================================================
# CREATE ONE ROW PER PHYSICAL SAMPLE
# ============================================================

def create_sample_table(df):

    required_columns = [GROUP, TARGET]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"{column} column not found in dataset."
            )

    if df[[GROUP, TARGET]].isnull().any().any():
        raise ValueError(
            "Missing sample_id or medicine values found."
        )

    # Every physical sample must have exactly one medicine label.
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

    if sample_table[GROUP].duplicated().any():
        raise ValueError(
            "Duplicate physical sample IDs found."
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

    # Ensure every class has enough samples for stratification.
    class_counts = sample_table[TARGET].value_counts()

    insufficient_classes = class_counts[class_counts < 3]

    if not insufficient_classes.empty:
        raise ValueError(
            "At least 3 physical samples per medicine class "
            "are required for this three-way split. "
            f"Insufficient classes: {insufficient_classes.to_dict()}"
        )

    # --------------------------------------------------------
    # First split: 80% train + validation, 20% test
    # --------------------------------------------------------

    train_validation_samples, test_samples = train_test_split(
        sample_table,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=sample_table[TARGET],
    )

    # --------------------------------------------------------
    # Second split: 75% train, 25% validation
    # of remaining 80%.
    #
    # Final proportions:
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
    # Extract physical sample IDs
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

    # Check that all samples have been assigned.
    all_ids = set(sample_table[GROUP])

    if train_ids | validation_ids | test_ids != all_ids:
        raise ValueError(
            "Some physical samples are missing from the splits."
        )

    # --------------------------------------------------------
    # Retrieve ALL measurement rows for each sample
    # --------------------------------------------------------

    train_df = df[df[GROUP].isin(train_ids)].copy()

    validation_df = df[
        df[GROUP].isin(validation_ids)
    ].copy()

    test_df = df[df[GROUP].isin(test_ids)].copy()

    # Check that all original measurement rows are preserved.
    total_split_rows = (
        len(train_df)
        + len(validation_df)
        + len(test_df)
    )

    if total_split_rows != len(df):
        raise ValueError(
            "Some measurement rows were lost during splitting."
        )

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
    for path in (
        TRAIN_PATH,
        VALIDATION_PATH,
        TEST_PATH,
    ):
        Path(path).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    train_df.to_csv(TRAIN_PATH, index=False)

    validation_df.to_csv(
        VALIDATION_PATH,
        index=False,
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
        test_df,
    )
