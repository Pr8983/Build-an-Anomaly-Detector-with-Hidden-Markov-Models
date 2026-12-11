# HMM Industrial Sensor Anomaly Detector

A reproducible anomaly-detection project using `hmmlearn` Gaussian Hidden Markov Models.

## Requirements implemented
- Gaussian emissions with `hmmlearn.hmm.GaussianHMM`.
- Model fitting uses normal-only simulated sensor data.
- Hidden-state selection compares 2, 3, 4 and 5 states using BIC; the lowest BIC wins.
- Per-window sequence log-likelihood is normalized by window length.
- Anomaly threshold is the 1st percentile of normal training-window likelihoods.
- Sliding-window detection on a continuous test stream.
- Plot overlays vibration, temperature and pressure with detected anomaly regions.
- Precision, recall, F1 and confusion matrix reported against synthetic test labels.

## Setup (Windows CMD)
```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts\generate_data.py
python -m src.run_pipeline
pytest -q
```

## Outputs
- `models/gaussian_hmm.joblib`
- `outputs/anomaly_detection.png`
- `outputs/metrics.json`
- `outputs/test_window_scores.csv`
- `outputs/anomaly_regions.csv`

## Real-time stream demo
```cmd
python -m src.detector --model models/gaussian_hmm.joblib --input data/test_stream.csv
```

## Model selection rationale
The simulated machine has multiple normal operating regimes. Candidate state counts 2–5 are fit to the normal training sequence. BIC balances goodness of fit with model complexity; choosing the minimum-BIC model discourages adding hidden states that do not sufficiently improve fit. The selected count and all candidate BIC values are recorded in `outputs/metrics.json`.

## Threshold rationale
For each overlapping window, the detector computes `model.score(window) / window_length`. The anomaly threshold is the 1st percentile of these scores from the normal training stream. Test windows below the threshold are flagged. Test labels are not used for fitting or threshold selection; they are used only for evaluation.

## Dataset
The scripts generate simulated vibration, temperature and pressure streams with three persistent normal regimes and three injected test-only anomaly episodes (spike, drift, and abnormal vibration). This is synthetic demonstration data, not real factory telemetry.
