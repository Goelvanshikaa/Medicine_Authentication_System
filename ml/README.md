# Medicine Authentication ML

This module trains and serves the spectral classification and reference-based
anomaly pipeline used by the medicine authentication system. The current
implementation uses AS7343 readings; older AS7262 descriptions in previous
documentation no longer apply.

## What the model does

The pipeline first predicts a medicine class, then compares the reading with
that medicine's learned reference profile:

```text
100 AS7343 readings per physical sample
    -> median aggregation by sample_id
    -> engineered spectral features
    -> RBF SVM medicine classification
    -> medicine-specific Mahalanobis anomaly score
    -> GENUINE_REFERENCE_MATCH, SUSPICIOUS, or UNCERTAIN
```

This is a screening prototype, not a chemical analyzer or a validated
counterfeit detector. The available data does not establish a supervised
genuine-versus-counterfeit model. `COUNTERFEIT` must not be inferred from a
suspicious result.

## Sensor and data contract

The model expects these 11 AS7343 channels in this order:

```text
F2_425, FZ_450, F3_475, F4_515, F5_550, FY_555,
FXL_600, F6_640, F7_690, NIR_855, VIS
```

`F1_405` and `F8_745` are not model inputs because they were constant zero in
the supplied dataset. Confirm that exclusion against the deployed sensor and
firmware before relying on it.

The raw training dataset is `data/raw/medicine_spectral_as7343.csv`. It has
one row per measurement and must include `sample_id`, `medicine`, `batch_id`,
`manufacturer`, `measurement_id`, `millis`, and all model channels. The data
loader checks numeric finite sensor values, one medicine label per sample,
unique measurement IDs within each sample, and exactly 100 measurements per
sample.

All measurements belonging to one physical sample are kept in the same data
split. Training and anomaly calibration then reduce each sample to one row by
taking the median of each channel. Metadata is used for validation and
grouping, not as classifier features.

## Feature engineering

`src/preprocessing.py` applies the same deterministic transformation in
classifier and anomaly training/inference:

- Normalize the ten spectral channels to their per-reading sum.
- Calculate nine adjacent-channel ratios, nine differences, and nine slopes.
- Add `log1p(max(VIS, 0))`.

This produces 38 features. The classifier pipeline fits its own
`StandardScaler` on training samples. The anomaly model fits a shared feature
preprocessor and scaler on training samples, then learns a separate Ledoit-Wolf
mean/covariance reference profile for each medicine.

## Training workflow

Run commands from the `ml` directory after creating/activating an environment
and installing `requirements.txt`:

```powershell
python -m src.data_loader
python -m src.split_data
python -m src.classification
python -m src.anomaly_training
python -m src.anomaly_calibration
```

The steps are:

1. Validate the raw AS7343 dataset.
2. Create stratified train/validation/test splits by physical `sample_id`
   (approximately 60/20/20) and save them under `data/processed/`.
3. Train the medicine classifier from `train.csv`. The RBF SVM uses
   class-balanced weights and reports stratified cross-validation and held-out
   test metrics.
4. Train medicine-specific anomaly reference profiles from `train.csv`.
5. Calibrate per-medicine thresholds from the samples in `test.csv`.

The current classifier uses only the training and test files; it does not yet
use `validation.csv`. Anomaly thresholds are calibrated using the held-out
test split, so that split is not an independent final evaluation set for
anomaly performance. Treat current metrics and thresholds as development
results, not deployment validation.

## Inference

The public entry point is `src.ml_inference.authenticate_scan(reading)`.
Provide one already-aggregated reading as a dictionary containing all 11
channels. The function rejects lists of individual readings; median
aggregation is performed by the capture workflow before the backend calls ML.

The response includes the predicted `medicine`, classification confidence
and status, class probabilities, anomaly score/status/severity, threshold
values, `final_status`, the original channel values, and method metadata.
Low classification confidence/margin or missing reference data yields
`UNCERTAIN`. A reading above the genuine reference limit is `SUSPICIOUS`;
neither result proves that a medicine is counterfeit. The response explicitly
sets `counterfeit_detection` to `NOT_ESTABLISHED_WITH_CURRENT_DATASET`.

For a local inference smoke test after all three model artifacts have been
created:

```powershell
python -m src.ml_inference
```

## Model artifacts and outputs

Training writes these versioned artifacts under `models/`:

- `best_classifier.joblib` — fitted preprocessing/scaling/SVM pipeline and
  model metadata.
- `anomaly_model.joblib` — fitted feature transform, scaler, and
  medicine-specific mean/covariance/precision profiles.
- `anomaly_thresholds.joblib` — medicine-specific thresholds calibrated at
  the configured 95th and 99th percentiles.

The current model and feature versions are `5.0` and
`AS7343_ENGINEERED_V1`. Inference validates artifact versions, feature
version, channel order, and training/calibration units. Retrain all dependent
artifacts together when the feature contract or model code changes.

`results/classification_results.json` contains the latest classification
metrics, per-class report, confusion matrix, cross-validation summary, and
physical-sample counts. `results/anomaly_calibration_scores.csv` contains the
scores used to derive the thresholds.

`src/evaluation.py` and `src/explainability.py` still contain assumptions from
an earlier artifact format. Align those utilities with the current versioned
artifacts before using them as evaluation or SHAP results for this pipeline.

## Important limitations

- The classes are medicine identities, not genuine/counterfeit labels.
- Reference profiles describe the supplied training samples; they do not
  demonstrate generalization to new batches, manufacturers, or counterfeit
  products.
- The test set is currently used for anomaly threshold calibration.
- The channel exclusion and feature behavior must be confirmed on the target
  AS7343 hardware.
- Collect representative hardware measurements and independently validate
  the complete pipeline before operational use.
