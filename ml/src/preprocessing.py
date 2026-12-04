
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

try:
    from .config import CHANNELS
except ImportError:
    from config import CHANNELS


# ============================================================
# AS7343 CONFIGURATION
# ============================================================

# Channels used by the current dataset.
# F1_405 and F8_745 are excluded because they are constant zero.

SPECTRAL_CHANNELS = [
    "F2_425",
    "FZ_450",
    "F3_475",
    "F4_515",
    "F5_550",
    "FY_555",
    "FXL_600",
    "F6_640",
    "F7_690",
    "NIR_855",
]

VIS_CHANNEL = "VIS"

# Wavelengths corresponding to SPECTRAL_CHANNELS.
WAVELENGTHS = np.array([
    425,
    450,
    475,
    515,
    550,
    555,
    600,
    640,
    690,
    855,
], dtype=float)


# ============================================================
# AS7343 PREPROCESSOR
# ============================================================

class AS7343Preprocessor(
    BaseEstimator,
    TransformerMixin
):
    """
    Preprocess individual AS7343 measurements.

    Each input row represents one sensor measurement.

    No aggregation across sample_id is performed here.
    """

    def __init__(
        self,
        use_raw=True,
        use_normalized=True,
        use_ratios=True,
        use_differences=True,
        use_slopes=True,
        use_standard_scaling=True,
    ):

        self.use_raw = use_raw
        self.use_normalized = use_normalized
        self.use_ratios = use_ratios
        self.use_differences = use_differences
        self.use_slopes = use_slopes
        self.use_standard_scaling = use_standard_scaling

        self.scaler = StandardScaler()

        self.feature_names_ = None
        self.fitted_ = False

    # ========================================================
    # INPUT VALIDATION
    # ========================================================

    def _validate_input(self, X):

        if isinstance(X, pd.DataFrame):

            missing = [
                channel
                for channel in CHANNELS
                if channel not in X.columns
            ]

            if missing:
                raise ValueError(
                    f"Missing AS7343 channels: {missing}"
                )

            values = X[CHANNELS].to_numpy(dtype=float)

        else:

            values = np.asarray(X, dtype=float)

            if values.ndim == 1:
                values = values.reshape(1, -1)

            if values.ndim != 2 or values.shape[1] != len(CHANNELS):
                raise ValueError(
                    f"AS7343 input must contain exactly "
                    f"{len(CHANNELS)} channels: {CHANNELS}"
                )

        if not np.isfinite(values).all():
            raise ValueError(
                "Input contains NaN or infinite values."
            )

        return values

    # ========================================================
    # SPLIT SPECTRAL CHANNELS AND VIS
    # ========================================================

    def _get_spectral_values(self, X):

        spectral_indices = [
            CHANNELS.index(channel)
            for channel in SPECTRAL_CHANNELS
        ]

        return X[:, spectral_indices]

    def _get_vis_values(self, X):

        vis_index = CHANNELS.index(VIS_CHANNEL)

        return X[:, [vis_index]]

    # ========================================================
    # NORMALIZED SPECTRUM
    # ========================================================

    def _normalized_spectrum(self, X):

        totals = X.sum(axis=1)

        if np.any(totals <= 0):
            raise ValueError(
                "Spectral intensity sum must be greater than zero."
            )

        return X / totals[:, None]

    # ========================================================
    # SPECTRAL RATIOS
    # ========================================================

    def _spectral_ratios(self, X):

        numerator = X[:, :-1]
        denominator = X[:, 1:]

        epsilon = 1e-10

        safe_denominator = np.where(
            np.abs(denominator) < epsilon,
            epsilon,
            denominator
        )

        return numerator / safe_denominator

    # ========================================================
    # ADJACENT DIFFERENCES
    # ========================================================

    def _spectral_differences(self, X):

        return np.diff(X, axis=1)

    # ========================================================
    # SPECTRAL SLOPES
    # ========================================================

    def _spectral_slopes(self, X):

        wavelength_differences = np.diff(WAVELENGTHS)

        intensity_differences = np.diff(
            X,
            axis=1
        )

        return (
            intensity_differences
            / wavelength_differences
        )

    # ========================================================
    # FEATURE GENERATION
    # ========================================================

    def _create_features(self, X):

        feature_blocks = []
        feature_names = []

        spectral = self._get_spectral_values(X)
        vis = self._get_vis_values(X)

        normalized = self._normalized_spectrum(spectral)

        # ----------------------------------------------------
        # 1. RAW INTENSITIES
        # ----------------------------------------------------

        if self.use_raw:

            feature_blocks.append(X)

            feature_names.extend(CHANNELS)

        # ----------------------------------------------------
        # 2. NORMALIZED SPECTRAL INTENSITIES
        # ----------------------------------------------------

        if self.use_normalized:

            feature_blocks.append(normalized)

            feature_names.extend([
                f"norm_{channel}"
                for channel in SPECTRAL_CHANNELS
            ])

        # ----------------------------------------------------
        # 3. SPECTRAL RATIOS
        # ----------------------------------------------------

        if self.use_ratios:

            ratios = self._spectral_ratios(normalized)

            feature_blocks.append(ratios)

            feature_names.extend([
                f"ratio_{SPECTRAL_CHANNELS[i]}_"
                f"{SPECTRAL_CHANNELS[i + 1]}"
                for i in range(len(SPECTRAL_CHANNELS) - 1)
            ])

        # ----------------------------------------------------
        # 4. ADJACENT DIFFERENCES
        # ----------------------------------------------------

        if self.use_differences:

            differences = self._spectral_differences(
                normalized
            )

            feature_blocks.append(differences)

            feature_names.extend([
                f"diff_{SPECTRAL_CHANNELS[i]}_"
                f"{SPECTRAL_CHANNELS[i + 1]}"
                for i in range(len(SPECTRAL_CHANNELS) - 1)
            ])

        # ----------------------------------------------------
        # 5. SPECTRAL SLOPES
        # ----------------------------------------------------

        if self.use_slopes:

            slopes = self._spectral_slopes(normalized)

            feature_blocks.append(slopes)

            feature_names.extend([
                f"slope_{SPECTRAL_CHANNELS[i]}_"
                f"{SPECTRAL_CHANNELS[i + 1]}"
                for i in range(len(SPECTRAL_CHANNELS) - 1)
            ])

        if not feature_blocks:
            raise ValueError(
                "At least one feature-generation option must be enabled."
            )

        features = np.column_stack(feature_blocks)

        self.feature_names_ = feature_names

        return features

    # ========================================================
    # FIT
    # ========================================================

    def fit(self, X, y=None):

        values = self._validate_input(X)

        features = self._create_features(values)

        if self.use_standard_scaling:

            self.scaler.fit(features)

        self.fitted_ = True

        return self

    # ========================================================
    # TRANSFORM
    # ========================================================

    def transform(self, X):

        if not self.fitted_:
            raise RuntimeError(
                "AS7343Preprocessor must be fitted before transform()."
            )

        values = self._validate_input(X)

        features = self._create_features(values)

        if self.use_standard_scaling:

            features = self.scaler.transform(features)

        return features

    # ========================================================
    # FIT + TRANSFORM
    # ========================================================

    def fit_transform(self, X, y=None, **fit_params):

        return self.fit(X, y).transform(X)

    # ========================================================
    # FEATURE NAMES
    # ========================================================

    def get_feature_names_out(self, input_features=None):

        if self.feature_names_ is None:
            raise RuntimeError(
                "Preprocessor has not been fitted."
            )

        return np.array(self.feature_names_)
