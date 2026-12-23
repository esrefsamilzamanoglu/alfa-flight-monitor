# From Attitude Forecasts to Fault Alarms in Fixed-Wing Flight Telemetry

Research code and saved, held-out scores for the IEEE Sensors Journal manuscript by Eşref Şamil Zamanoğlu. The study evaluates whether predicting a short change in aircraft attitude helps a detector distinguish ordinary maneuvers from faults. The unit of evaluation is a decision at a particular second in a flight sequence.

## Reproduce the reported statistics and figures

Use Python 3.12 and a fresh virtual environment. Run these commands from the repository root on Linux or WSL.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python replay.py
```

After installation the replay runs offline on a CPU. It reads [Supplementary_Data.zip](Supplementary_Data.zip), verifies its checksum and compares the decision grid against the scored rows. It recomputes average precision and ROC area for 27 models on five held-out days and three seeds, counts alarm transitions, repeats the CPU threshold sweep and checks the paired comparisons. It writes CSV summaries, four LaTeX table fragments and ten vector PDF figures under `replay/`. This path takes the saved predictions and training histories as inputs.

The 4,625 one-second decisions include 766 positive decisions during 36 events across 46 ALFA sequences. The expected mean daily average precision is 0.5984 for the external encoder with a Kumo forecast and 0.6049 for the same encoder with an MLP forecast. Alarm estimates come from separate fits with a calibration day. For example, the Kumo variant detects a mean of nine events within three seconds and produces 26.43 false alarm transitions per negative hour. These are retrospective estimates on the available dates.

See [Data_Guide.md](Data_Guide.md) for the score fields and aggregation rules. The offline replay compares values to the archived summaries at 1e-8 tolerance, with 1e-5 for the residual calculation from decimal attitude records. Plots use the saved ALFA-relative track coordinates and one gyroscope trace.

## Refit the models

[TRAINING.md](TRAINING.md) walks through the raw data, original Jetson runs, CPU comparisons and a fresh analysis. The `article/alfa`, `article/ardulogs` and `article/arducrash` directories contain ingestion and validation code. The training, inference and alarm scripts live in `article/src`. The audit, plotting and table scripts live in `article/journal/code`.

The full training route requires upstream data and a CUDA-compatible installation for the Kumo steps. Raw archives, learned weights and vendor source trees must be obtained or generated separately. The included data consist of derived results and limited ALFA material for reproducing the evaluation. Hardware-dependent timing and stochastic fits may vary.

## Data sources and attribution

* A. Keipour, M. Mousaei and S. Scherer (2020). [ALFA, a dataset for UAV fault and anomaly detection, version 1](https://doi.org/10.1184/R1/12707963.v1). Carnegie Mellon University, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The study aligns telemetry to a 10 Hz grid, transforms axes and selects one-second decisions. The derived files include flight and fault metadata, a decision grid, a short gyroscope example, tracks relative to their starting points, attitude changes, forecasts and model scores. The dataset authors have no implied endorsement of these adaptations.
* E. Zibaei (2024). [ArduEvents_ArduLogs](https://doi.org/10.5281/zenodo.11525490), Zenodo. [Dataset for diagnosing UAVs using NLP, version 2](https://doi.org/10.6084/m9.figshare.21711608.v2), Figshare. These archives supply external pretraining data. The pipeline excludes eight overlapping logs from the ArduLogs portion.
* NVIDIA, [Kumo-Tabular](https://huggingface.co/nvidia/Kumo-Tabular/tree/42d43f72723557a6efef7c52318a3833a8c99452), large regression checkpoint. The recorded revision, size and SHA-256 digest are in [article/regressor.json](article/regressor.json).

The original sources retain their own terms. This repository documents an offline analysis and provides no flight-control or operational safety guarantees.
