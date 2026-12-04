
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import f_oneway
from sklearn.feature_selection import mutual_info_classif

try:
    from .config import (
        DATASET_PATH,
        CHANNELS,
        TARGET,
        GROUP,
    )

    from .data_loader import load_data

    from .preprocessing import (
        AS7343Preprocessor,
        SPECTRAL_CHANNELS,
        WAVELENGTHS,
    )

except ImportError:

    from config import (
        DATASET_PATH,
        CHANNELS,
        TARGET,
        GROUP,
    )

    from data_loader import load_data

    from ml.src.preprocessing import (
        AS7343Preprocessor,
        SPECTRAL_CHANNELS,
        WAVELENGTHS,
    )


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "eda_results"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# BASIC DATASET SUMMARY
# ============================================================

def dataset_summary(df):

    print("\n" + "=" * 60)
    print("AS7343 DATASET SUMMARY")
    print("=" * 60)

    print("Dataset path:", DATASET_PATH)

    print("Rows:", len(df))

    print("Columns:", len(df.columns))

    print("Unique physical samples:", df[GROUP].nunique())

    print("Medicine classes:", df[TARGET].nunique())

    print("\nMedicine distribution by physical sample:")

    sample_table = df[
        [GROUP, TARGET]
    ].drop_duplicates()

    print(
        sample_table[TARGET].value_counts()
    )

    print("\nMedicine distribution by measurement:")

    print(
        df[TARGET].value_counts()
    )

    print("\nMeasurements per physical sample:")

    print(
        df.groupby(GROUP).size().value_counts()
    )

    print("\nMissing channel values:")

    print(
        df[CHANNELS].isna().sum()
    )

    print("\nChannel statistics:")

    print(
        df[CHANNELS].describe().round(3)
    )

    print("\nConstant channels:")

    constant_channels = [
        channel
        for channel in CHANNELS
        if df[channel].nunique() <= 1
    ]

    print(constant_channels)


# ============================================================
# RAW CHANNEL DISTRIBUTIONS
# ============================================================

def plot_channel_distributions(df):

    for channel in CHANNELS:

        plt.figure(figsize=(8, 5))

        for medicine in sorted(df[TARGET].unique()):

            values = df.loc[
                df[TARGET] == medicine,
                channel
            ]

            plt.hist(
                values,
                bins=20,
                alpha=0.5,
                label=medicine
            )

        plt.xlabel(channel)

        plt.ylabel("Frequency")

        plt.title(
            f"AS7343 Distribution: {channel}"
        )

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / f"{channel}_distribution.png"
        )

        plt.close()


# ============================================================
# MEAN SPECTRAL PROFILES
# ============================================================

def plot_mean_spectral_profiles(df):

    # First calculate mean spectrum for each physical sample.
    sample_means = (
        df.groupby([GROUP, TARGET])[SPECTRAL_CHANNELS]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(10, 6))

    for medicine in sorted(df[TARGET].unique()):

        subset = sample_means[
            sample_means[TARGET] == medicine
        ]

        means = subset[SPECTRAL_CHANNELS].mean().values

        stds = subset[SPECTRAL_CHANNELS].std().fillna(0).values

        plt.plot(
            WAVELENGTHS,
            means,
            marker="o",
            label=medicine
        )

        plt.fill_between(
            WAVELENGTHS,
            means - stds,
            means + stds,
            alpha=0.15
        )

    plt.xlabel("Wavelength (nm)")

    plt.ylabel("Mean sensor response")

    plt.title(
        "AS7343 Mean Spectral Profiles by Medicine"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "mean_spectral_profiles.png"
    )

    plt.close()


# ============================================================
# NORMALIZED SPECTRAL PROFILES
# ============================================================

def plot_normalized_profiles(df):

    X = df[SPECTRAL_CHANNELS].to_numpy(dtype=float)

    totals = X.sum(axis=1)

    if np.any(totals <= 0):
        raise ValueError(
            "Cannot normalize spectra with non-positive totals."
        )

    normalized = X / totals[:, None]

    normalized_df = pd.DataFrame(
        normalized,
        columns=SPECTRAL_CHANNELS,
        index=df.index
    )

    normalized_df[GROUP] = df[GROUP].values

    normalized_df[TARGET] = df[TARGET].values

    # Average normalized measurements per physical sample.
    sample_means = (
        normalized_df
        .groupby([GROUP, TARGET])[SPECTRAL_CHANNELS]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(10, 6))

    for medicine in sorted(df[TARGET].unique()):

        subset = sample_means[
            sample_means[TARGET] == medicine
        ]

        means = subset[SPECTRAL_CHANNELS].mean().values

        plt.plot(
            WAVELENGTHS,
            means,
            marker="o",
            label=medicine
        )

    plt.xlabel("Wavelength (nm)")

    plt.ylabel("Normalized spectral response")

    plt.title(
        "Normalized AS7343 Spectral Profiles"
    )

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "normalized_spectral_profiles.png"
    )

    plt.close()


# ============================================================
# CHANNEL CORRELATION
# ============================================================

def calculate_correlation(df):

    # Use physical-sample means to avoid treating repeated
    # measurements as independent samples.
    sample_data = (
        df.groupby(GROUP)[CHANNELS]
        .mean()
    )

    correlation = sample_data.corr()

    print("\nChannel correlation:")

    print(correlation.round(3))

    correlation.to_csv(
        OUTPUT_DIR / "channel_correlation.csv"
    )

    return correlation


def plot_correlation(correlation):

    plt.figure(figsize=(10, 8))

    plt.imshow(
        correlation,
        interpolation="nearest",
        aspect="auto"
    )

    plt.colorbar()

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=45,
        ha="right"
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("AS7343 Channel Correlation")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "channel_correlation.png"
    )

    plt.close()


# ============================================================
# CREATE ENGINEERED FEATURES
# ============================================================

def create_engineered_features(df):

    X = df[CHANNELS]

    # No scaling is applied during EDA.
    preprocessor = AS7343Preprocessor(
        use_raw=True,
        use_normalized=True,
        use_ratios=True,
        use_differences=True,
        use_slopes=True,
        use_standard_scaling=False
    )

    engineered = preprocessor.fit_transform(X)

    feature_names = preprocessor.get_feature_names_out()

    engineered_df = pd.DataFrame(
        engineered,
        columns=feature_names,
        index=df.index
    )

    engineered_df[GROUP] = df[GROUP].values

    engineered_df[TARGET] = df[TARGET].values

    return engineered_df, preprocessor


# ============================================================
# SAMPLE-LEVEL FEATURE DATA
# ============================================================

def get_sample_level_features(engineered_df):

    feature_names = [
        column
        for column in engineered_df.columns
        if column not in [GROUP, TARGET]
    ]

    # One feature row per physical sample.
    sample_features = (
        engineered_df
        .groupby([GROUP, TARGET])[feature_names]
        .mean()
        .reset_index()
    )

    return sample_features, feature_names


# ============================================================
# FEATURE STATISTICS
# ============================================================

def calculate_feature_statistics(sample_features, feature_names):

    results = []

    medicines = sample_features[TARGET].unique()

    for feature in feature_names:

        groups = []

        for medicine in medicines:

            values = sample_features.loc[
                sample_features[TARGET] == medicine,
                feature
            ].dropna()

            groups.append(values)

        if len(groups) >= 2 and all(len(g) >= 2 for g in groups):

            try:
                statistic, p_value = f_oneway(*groups)

            except Exception:
                statistic = np.nan
                p_value = np.nan

        else:
            statistic = np.nan
            p_value = np.nan

        results.append({
            "feature": feature,
            "anova_f": statistic,
            "anova_p": p_value,
            "variance": sample_features[feature].var()
        })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "anova_p",
        ascending=True,
        na_position="last"
    )

    results_df.to_csv(
        OUTPUT_DIR / "feature_statistics.csv",
        index=False
    )

    print("\nFeature statistics:")

    print(results_df.to_string(index=False))

    return results_df


# ============================================================
# MUTUAL INFORMATION
# ============================================================

def calculate_mutual_information(sample_features, feature_names):

    X = sample_features[feature_names].copy()

    y = pd.factorize(sample_features[TARGET])[0]

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    X = X.fillna(X.median())

    scores = mutual_info_classif(
        X,
        y,
        random_state=42,
        n_neighbors=3
    )

    results = pd.DataFrame({
        "feature": feature_names,
        "mutual_information": scores
    })

    results = results.sort_values(
        "mutual_information",
        ascending=False
    )

    results.to_csv(
        OUTPUT_DIR / "mutual_information.csv",
        index=False
    )

    print("\nMutual information:")

    print(results.to_string(index=False))

    return results


# ============================================================
# ENGINEERED FEATURE CORRELATION
# ============================================================

def calculate_feature_correlation(sample_features, feature_names):

    correlation = sample_features[
        feature_names
    ].corr()

    correlation.to_csv(
        OUTPUT_DIR / "engineered_feature_correlation.csv"
    )

    return correlation


# ============================================================
# FEATURE RANKING
# ============================================================

def generate_feature_recommendation(
    statistics_df,
    mutual_information_df
):

    merged = pd.merge(
        statistics_df,
        mutual_information_df,
        on="feature"
    )

    merged["anova_rank"] = merged[
        "anova_p"
    ].rank(
        ascending=True,
        na_option="bottom"
    )

    merged["mi_rank"] = merged[
        "mutual_information"
    ].rank(
        ascending=False
    )

    merged["combined_rank"] = (
        merged["anova_rank"]
        + merged["mi_rank"]
    )

    merged = merged.sort_values(
        "combined_rank"
    )

    merged.to_csv(
        OUTPUT_DIR / "feature_ranking.csv",
        index=False
    )

    print("\nFeature ranking:")

    print(
        merged[
            [
                "feature",
                "anova_p",
                "mutual_information",
                "combined_rank"
            ]
        ].to_string(index=False)
    )

    return merged


# ============================================================
# MAIN EDA PIPELINE
# ============================================================

def run_eda():

    print("\nStarting AS7343 EDA...")

    df = load_data(DATASET_PATH)

    # 1. Dataset summary
    dataset_summary(df)

    # 2. Raw channel distributions
    plot_channel_distributions(df)

    # 3. Spectral profiles
    plot_mean_spectral_profiles(df)

    # 4. Normalized profiles
    plot_normalized_profiles(df)

    # 5. Channel correlation
    correlation = calculate_correlation(df)

    plot_correlation(correlation)

    # 6. Engineer features for individual measurements
    engineered_df, _ = create_engineered_features(df)

    print("\nNumber of engineered features:")

    print(
        len([
            c for c in engineered_df.columns
            if c not in [GROUP, TARGET]
        ])
    )

    # 7. Convert to sample-level summaries for feature analysis
    sample_features, feature_names = (
        get_sample_level_features(engineered_df)
    )

    print("\nIndependent physical samples used for feature analysis:")

    print(len(sample_features))

    # 8. Feature statistics
    statistics = calculate_feature_statistics(
        sample_features,
        feature_names
    )

    # 9. Mutual information
    mutual_information = calculate_mutual_information(
        sample_features,
        feature_names
    )

    # 10. Feature correlation
    calculate_feature_correlation(
        sample_features,
        feature_names
    )

    # 11. Feature ranking
    ranking = generate_feature_recommendation(
        statistics,
        mutual_information
    )

    print("\nEDA completed.")

    print("Results saved to:", OUTPUT_DIR)

    return (
        df,
        engineered_df,
        ranking
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    run_eda()
