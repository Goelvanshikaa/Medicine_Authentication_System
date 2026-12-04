# ML Pipeline Handoff

## Current implementation

The ML module now targets the AS7343 sensor and implements an end-to-end
medicine classification plus reference-based anomaly pipeline. This document
describes the current code, not the earlier AS7262 planning notes.

### Input data

- Raw measurements: `data/raw/medicine_spectral_as7343.csv`
- Required metadata: `sample_id`, `medicine`, `batch_id`, `manufacturer`,
  `measurement_id`, `millis`
- Model channels, in required order:
  `F2_425`, `FZ_450`, `F3_475`, `F4_515`, `F5_550`, `FY_555`,
  `FXL_600`, `F6_640`, `F7_690`, `NIR_855`, `VIS`
- `F1_405` and `F8_745` are omitted because they were constant zero in the
  supplied data. Verify this against the current hardware.
- `src.data_loader` validates channel values, sample labels, metadata,
  measurement uniqueness, and exactly 100 readings per physical sample.

The target classes come from the dataset's `medicine` column; do not hardcode
the older paracetamol/aspirin/vitamin-C class list.

## Processing and training

`src.preprocessing.aggregate_samples` checks the group and labels, then takes
the channel-wise median of repeated measurements for each physical `sample_id`.
The train/validation/test splitter assigns entire samples to one split,
stratified by medicine, with intended proportions of 60/20/20. Files are
written to `data/processed/train.csv`, `validation.csv`, and `test.csv`.

The classifier in `src.classification`:

1. Aggregates the training and test measurements to physical-sample medians.
2. Checks there is no `sample_id` overlap between train and test.
3. Fits a pipeline of `AS7343Preprocessor`, `StandardScaler`, and a
   class-balanced RBF `SVC(probability=True)`.
4. Runs stratified cross-validation on the aggregated training samples when
   each class has enough examples.
5. Reports test accuracy, macro F1, per-class metrics, and confusion matrix.
6. Saves `models/best_classifier.joblib` and
   `results/classification_results.json`.

The shared feature transform creates 38 values from the ten spectral channels:
ten normalized intensities, nine adjacent ratios, nine adjacent differences,
nine wavelength-adjusted slopes, and `log_VIS`. The fitted scaler is part of
the classifier pipeline.

The anomaly model in `src.anomaly_training` fits its own `AS7343Preprocessor`
and `StandardScaler` on training physical-sample medians. For each medicine,
it fits a Ledoit-Wolf covariance estimator and saves the mean, covariance,
precision matrix, and sample count in `models/anomaly_model.joblib`.

`src.anomaly_calibration` scores samples from `test.csv` against the
corresponding true-medicine reference profile and saves the 95th percentile as
the genuine limit and the 99th percentile as the review limit in
`models/anomaly_thresholds.joblib`. It also saves the per-sample scores in
`results/anomaly_calibration_scores.csv`.

### Rebuild command sequence

Run from `ml` after installing `requirements.txt`:

```powershell
python -m src.data_loader
python -m src.split_data
python -m src.classification
python -m src.anomaly_training
python -m src.anomaly_calibration
```

The classifier currently does not consume `validation.csv`, and anomaly
threshold calibration uses `test.csv`. Consequently, the test set is not an
independent final evaluation set for anomaly results. The latest saved
classification report in `results/classification_results.json` records 0.80
test accuracy and 0.7333 macro F1 over only five physical test samples; these
small-sample results are exploratory and should not be presented as reliable
deployment performance.

## Inference contract

`src.ml_inference.authenticate_scan(reading)` accepts exactly one
already-aggregated reading as a dictionary (or a one-row DataFrame), with all
11 configured channels represented by finite numeric values. It rejects a
list of individual readings. The capture/application layer must collect and
median-aggregate the sensor readings before calling this function.

Inference loads and validates the three artifact bundles. Required metadata:

- Model version: `5.0`
- Feature version: `AS7343_ENGINEERED_V1`
- Channel order: exactly `CHANNELS` from `src/config.py`
- Anomaly training unit: `physical_sample_median`
- Threshold calibration unit: `held_out_physical_sample`

The classifier is considered accepted only when confidence is at least `0.60`
and the margin over the second-best class is at least `0.10`. Otherwise the
final result is `UNCERTAIN`. The predicted medicine selects the anomaly
reference. A score at or below its genuine limit is
`GENUINE_REFERENCE_MATCH`; above that limit it is `SUSPICIOUS`, with severity
`ELEVATED` or `HIGH` according to the review limit. Missing reference data
also results in `UNCERTAIN`.

The response includes medicine, confidence/margin, class probabilities,
anomaly score and thresholds, final status, input scan data, and method
metadata. `counterfeit_detection` is explicitly
`NOT_ESTABLISHED_WITH_CURRENT_DATASET`; no status in this pipeline proves a
product is counterfeit.

## Current modules and artifacts

- `src/config.py` — channel list, data/model paths, grouping fields, model
  thresholds, and output labels.
- `src/data_loader.py` — raw-data validation.
- `src/split_data.py` — stratified physical-sample split and leakage checks.
- `src/preprocessing.py` — sample aggregation and AS7343 feature engineering.
- `src/classification.py` — SVM training and classification metrics.
- `src/anomaly_training.py` — medicine-specific Ledoit-Wolf reference profiles.
- `src/anomaly_calibration.py` — percentile threshold calibration.
- `src/ml_inference.py` — artifact validation and inference decision logic.
- `src/evaluation.py`, `src/explainability.py` — older utilities that still
  expect a previous model/artifact schema; update and test these against
  version 5.0 artifacts before relying on their output.

Trained artifacts:

- `models/best_classifier.joblib`
- `models/anomaly_model.joblib`
- `models/anomaly_thresholds.joblib`

Generated outputs include classification metrics under `results/` and
threshold calibration scores under `results/`. Rebuild all three artifacts
when the channel order, feature transform, class set, or model version changes.

## Scientific and deployment cautions

- This is optical pattern matching, not chemical composition analysis.
- The dataset labels medicine identity; it does not supply ground-truth
  counterfeit labels.
- Current medicine profiles and thresholds are learned from a small supplied
  dataset and are not evidence of batch/manufacturer generalization.
- Validate the split and calibration strategy on additional data; reserve an
  independent dataset for final performance estimates.
- Confirm sensor channel availability, physical units, illumination setup,
  and repeatability on the deployed AS7343 hardware.
- Keep training and inference preprocessing identical; do not retrain the
  scaler or feature transform independently at inference.
- The backend owns API handling and persistence. ML inference returns a
  result; it does not write to the database.
