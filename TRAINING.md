# Repeat the experiments

Use a fresh working copy for refitting. The fitting scripts reuse cached checkpoints, overwrite results, and expect the working directories shown below. Keep Python assertions enabled. If only checking the published measurements, use `replay.py` as described in the [README](README.md).

## 1. Reconstruct the inputs

Use the Python 3.12 environment in the README. The archive checks in the decoders rely on the original versions. Download [ALFA, file 24095870](https://ndownloader.figshare.com/files/24095870) and [ArduCrash v2, file 44205362](https://ndownloader.figshare.com/files/44205362) to the paths below. The ArduLogs script fetches its two archives directly from the [Zenodo record](https://doi.org/10.5281/zenodo.11525490) and checks their digests. If range requests are unavailable, download `ArduLogs.zip` and `ArduEvents.csv` from that record into `article/ardulogs` and rerun the same script.

```bash
set -e
mkdir -p feasibility
curl -fL https://ndownloader.figshare.com/files/24095870 -o feasibility/processed.zip
curl -fL https://ndownloader.figshare.com/files/44205362 -o feasibility/ArduCrash.tar.gz
cd article
python alfa/grid.py
python alfa/build_alfa.py
python alfa/verify_alfa.py
python src/windows.py
python src/tracks.py
python arducrash/extract.py
python arducrash/verify.py
(cd ardulogs && python download.py && python decode.py && python validate.py && python quality.py)
python arducrash/check_overlap.py
python src/external.py
cd ..
```

The original grids and relative flight paths are included to support offline figure generation. The grid script verifies every sequence, timestamp and target against the raw archive. The track script uses the cache when present. To regenerate the tracks separately, run it in a copy without `article/input/izler.json`. The gyroscope trace used in the protocol illustration is channel 0 of example 100 in `input/alfa.npz`, indexed from zero.

The expected outputs are `article/input/alfa.npz` with 4,625 decisions from 46 sequences and `article/input/external.npz` with 34,766 ArduLogs and 275 ArduCrash non-overlapping five-second blocks. ArduCrash is decoded first to identify duplicated records before building the external pool.

## 2. Original Jetson fits

The archived run used Jetson AGX Orin, Python 3.10.20, CUDA 12.6 and CUDA-enabled PyTorch 2.10.0. Use a compatible platform build of PyTorch. The recorded environment used NumPy 2.2.6, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, CatBoost 1.2.10, threadpoolctl 3.6.0 and huggingface-hub 2.8.0. This is separate from the Python 3.12 CPU environment.

Install the dependencies of [structured-data-models 0.4.0](https://pypi.org/project/structured-data-models/0.4.0/) along with StrEnum and typing_extensions. The helper checks the SDM wheel digest and unpacks its Python source under `vendor/sdm`. It redirects imports of StrEnum and newer typing features for the Python 3.10 environment. The original fit used these local import adaptations. Review the upstream terms before retrieving the model.

```bash
set -e
python jetson/uyumluluk.py
weights=weights/nvidia/Kumo-Tabular/large
mkdir -p "$weights"
curl -fL https://huggingface.co/nvidia/Kumo-Tabular/resolve/42d43f72723557a6efef7c52318a3833a8c99452/large/regressor.pt -o "$weights/regressor.pt"
echo "745e0e5d97e4256d8a24cb61c2eecbd1128da6c83938c196b7589ea6f62e7421  $weights/regressor.pt" | sha256sum -c -
cd article
mkdir -p results
python src/models.py
python src/local_ssl.py 240
python src/local_ssl.py 720
python src/context.py
python src/embedding.py
python src/context.py --calibrate
python src/evaluate.py base alfa ext equal cal
python src/metrics.py
python src/alarms.py
python src/controls.py
python src/controls_audit.py
python src/bench.py
cd ..
```

The three seeds are 17, 41 and 83. The ranking experiment trains on four days. The independent alarm experiment trains on three days and sets each threshold from the next day in cyclic order after the test day. Use `cal_oof.csv`, `cal_events.csv` and `cal_metrics.csv` for alarms. The development thresholds in `predictions.csv` were estimated on training data. The timing script measures one invocation at a time and records six warm-up calls per model.

## 3. CPU controls and fresh summaries

Use the Python 3.12 environment in the README with CPU PyTorch 2.10.0. Carry forward the `article/input`, `article/alfa` and `article/results` directories from the preceding steps. The script for CPU controls loads the saved out-of-day context forecasts, embedding arrays and encoder checkpoints.

```bash
set -e
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=2
cd article
mkdir -p journal/analysis journal/build
python journal/code/fit_audit.py
python journal/code/matched.py
cd journal
python code/aggregate.py
python code/exhibits.py
```

The analysis writes the refit summaries to `article/journal/analysis` and generated tables and figures to `article/journal/manuscript`. The preliminary `negative_controls.csv` is superseded by the matched experiment. The alarm sweep in `matched.py` uses calibration-day scores. Its additional seeds 101–117 apply only to the ranking analysis of the random encoder with an MLP forecast. The original paper's recorded traces remain in the separate score archive. CPU and device random streams, numerical libraries and timing may differ across systems.
