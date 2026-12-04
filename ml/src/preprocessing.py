import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin

from .config import (
    CHANNELS,
    SPECTRAL_CHANNELS,
    WAVELENGTHS,
    GROUP,
    TARGET
)


EPSILON = 1e-8


# ============================================================
# PHYSICAL SAMPLE AGGREGATION
# ============================================================

def aggregate_samples(
    df,
    channels=CHANNELS,
    group_col=GROUP,
    target_col=TARGET
):
    """
    Aggregate multiple sensor readings belonging to the same
    physical medicine sample.

    Uses the median of every sensor channel.

    Input:
        sample_id, medicine, sensor channels...

    Output:
        One row per physical sample.
    """

    required_columns = (
        [group_col, target_col] + list(channels)
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = df[required_columns].copy()

    if data[group_col].isna().any():
        raise ValueError(
            f"{group_col} contains missing values."
        )

    if data[target_col].isna().any():
        raise ValueError(
            f"{target_col} contains missing values."
        )

    # Convert channel values to numeric.
    for channel in channels:
        data[channel] = pd.to_numeric(
            data[channel],
            errors="coerce"
        )

    if data[list(channels)].isna().any().any():
        raise ValueError(
            "Sensor data contains missing or non-numeric values."
        )

    sensor_values = data[list(channels)].to_numpy(
        dtype=float
    )

    if not np.isfinite(sensor_values).all():
        raise ValueError(
            "Sensor data contains infinite values."
        )

    # Each physical sample must have one medicine label.
    label_counts = (
        data.groupby(group_col)[target_col]
        .nunique()
    )

    invalid_samples = label_counts[
        label_counts != 1
    ]

    if not invalid_samples.empty:
        raise ValueError(
            "Some sample IDs have multiple medicine labels: "
            f"{invalid_samples.index.tolist()[:10]}"
        )

    aggregation = {
        channel: "median"
        for channel in channels
    }

    aggregation[target_col] = "first"

    aggregated = (
        data.groupby(group_col, as_index=False)
        .agg(aggregation)
    )

    aggregated = aggregated[
        [group_col, target_col] + list(channels)
    ]

    return aggregated


# ============================================================
# AS7343 FEATURE ENGINEERING
# ============================================================

class AS7343Preprocessor(BaseEstimator, TransformerMixin):
    """
    Feature engineering for AS7343 spectral readings.

    Input:
        One or more raw aggregated AS7343 readings.

    Features:
        1. Normalized spectral channels
        2. Adjacent-channel ratios
        3. Adjacent-channel differences
        4. Spectral slopes
        5. Log-transformed VIS channel

    The same transformation is used by classification
    and anomaly detection.
    """

    def __init__(
        self,
        channels=tuple(CHANNELS),
        spectral_channels=tuple(SPECTRAL_CHANNELS),
        wavelengths=tuple(WAVELENGTHS)
    ):
        self.channels = channels
        self.spectral_channels = spectral_channels
        self.wavelengths = wavelengths

    def _validate_input(self, X):

        if isinstance(X, pd.DataFrame):

            missing = [
                channel
                for channel in self.channels
                if channel not in X.columns
            ]

            if missing:
                raise ValueError(
                    f"Missing AS7343 channels: {missing}"
                )

            values = X[
                list(self.channels)
            ].to_numpy(dtype=float)

        else:
            values = np.asarray(
                X,
                dtype=float
            )

        if values.ndim == 1:
            values = values.reshape(1, -1)

        if values.ndim != 2:
            raise ValueError(
                "Input must be a 2-dimensional array."
            )

        if values.shape[1] != len(self.channels):
            raise ValueError(
                f"Expected {len(self.channels)} channels, "
                f"received {values.shape[1]}."
            )

        if not np.isfinite(values).all():
            raise ValueError(
                "Input contains NaN or infinite values."
            )

        return values

    def fit(self, X, y=None):

        self._validate_input(X)

        self.spectral_indices_ = [
            self.channels.index(channel)
            for channel in self.spectral_channels
        ]

        if len(self.spectral_indices_) != len(self.wavelengths):
            raise ValueError(
                "Spectral channel count and wavelength count differ."
            )

        if len(self.spectral_indices_) < 2:
            raise ValueError(
                "At least two spectral channels are required."
            )

        if any(
            gap <= 0
            for gap in np.diff(
                np.asarray(self.wavelengths, dtype=float)
            )
        ):
            raise ValueError(
                "Wavelengths must be in strictly increasing order."
            )

        self.vis_index_ = (
            self.channels.index("VIS")
            if "VIS" in self.channels
            else None
        )

        self.n_features_in_ = len(self.channels)

        return self

    def transform(self, X):

        values = self._validate_input(X)

        if not hasattr(self, "spectral_indices_"):
            raise RuntimeError(
                "Preprocessor must be fitted before transform()."
            )

        spectral = values[
            :,
            self.spectral_indices_
        ]

        # ----------------------------------------------------
        # 1. NORMALIZATION
        # ----------------------------------------------------

        spectral_sum = np.sum(
            spectral,
            axis=1,
            keepdims=True
        )

        normalized = spectral / (
            spectral_sum + EPSILON
        )

        # ----------------------------------------------------
        # 2. ADJACENT CHANNEL RATIOS
        # ----------------------------------------------------

        ratios = (
            normalized[:, 1:] + EPSILON
        ) / (
            normalized[:, :-1] + EPSILON
        )

        # ----------------------------------------------------
        # 3. ADJACENT CHANNEL DIFFERENCES
        # ----------------------------------------------------

        differences = np.diff(
            normalized,
            axis=1
        )

        # ----------------------------------------------------
        # 4. SPECTRAL SLOPES
        # ----------------------------------------------------

        wavelength_gaps = np.diff(
            np.asarray(
                self.wavelengths,
                dtype=float
            )
        )

        slopes = differences / (
            wavelength_gaps.reshape(1, -1)
        )

        # ----------------------------------------------------
        # 5. VIS FEATURE
        # ----------------------------------------------------

        if self.vis_index_ is not None:

            vis = np.log1p(
                np.maximum(
                    values[:, self.vis_index_],
                    0
                )
            ).reshape(-1, 1)

        else:

            vis = np.zeros(
                (len(values), 1)
            )

        # ----------------------------------------------------
        # COMBINE FEATURES
        # ----------------------------------------------------

        features = np.concatenate(
            [
                normalized,
                ratios,
                differences,
                slopes,
                vis
            ],
            axis=1
        )

        return features

    def get_feature_names_out(self, input_features=None):

        names = []

        names.extend(
            [
                f"normalized_{channel}"
                for channel in self.spectral_channels
            ]
        )

        names.extend(
            [
                f"ratio_{self.spectral_channels[i + 1]}_"
                f"{self.spectral_channels[i]}"
                for i in range(
                    len(self.spectral_channels) - 1
                )
            ]
        )

        names.extend(
            [
                f"difference_{self.spectral_channels[i + 1]}_"
                f"{self.spectral_channels[i]}"
                for i in range(
                    len(self.spectral_channels) - 1
                )
            ]
        )

        names.extend(
            [
                f"slope_{self.spectral_channels[i + 1]}_"
                f"{self.spectral_channels[i]}"
                for i in range(
                    len(self.spectral_channels) - 1
                )
            ]
        )

        names.append("log_VIS")

        return np.asarray(
            names,
            dtype=object
        )