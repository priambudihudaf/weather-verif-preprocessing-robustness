# How Robust Is Weather Forecast Verification to Observational Data Preprocessing? A Controlled Reproduction Study

Research in progress. We reproduce the published precipitation verification experiment of Loveday & Hertneky (2026) before varying observational preprocessing. Forecasts, verification metrics and study domain remain fixed. No final scientific results are claimed yet.

## Reference
- [Original paper](https://doi.org/10.5194/gmd-19-10651-2026)
- [Original code (Apache-2.0)](https://github.com/nicholasloveday/threshold-weighted-spatial-code)
- [Original data, Zenodo record 19672887](https://zenodo.org/records/19672887)
- [ASOS one-minute source](https://mesonet.agron.iastate.edu/request/asos/1min.phtml)

## Start here
1. Open [01_data_validation.ipynb in Colab](https://colab.research.google.com/github/priambudihudaf/weather-verif-preprocessing-robustness/blob/main/notebooks/01_data_validation.ipynb).
2. Run all cells. By default, the notebook downloads all eight files directly from the fixed Zenodo record to runtime storage. No manual upload, local download, or Google Drive mount is needed. See [data guide](data/README.md).
3. For a smaller smoke test, set `PROFILE = "point"`. Existing archives are verified against published checksums and reused; a new Colab runtime may require another download. Save the small CSV and JSON provenance reports before disconnecting.
4. Review the validation output. Validation does not establish numerical reproduction; the next stage will reproduce the original verification with matched samples, neighbourhoods, station weights and statistical tests.

## Project layout
- data/archives/ — original archives and thresholds (local or Drive, not tracked)
- data/extracted/ — extracted NetCDF files (not tracked)
- data/raw_asos/ — optional one-minute observations for later experiments
- notebooks/ — reproducible research stages
- src/ — reusable code
- results/ — baseline and scenario outputs
- manuscript/ — manuscript drafts

Large data must not be committed to GitHub. Retain original filenames and keep source data immutable. The original code and data retain their respective licenses.

## Stage 02 — Alignment
Open [02_data_alignment.ipynb in Colab](https://colab.research.google.com/github/priambudihudaf/weather-verif-preprocessing-robustness/blob/main/notebooks/02_data_alignment.ipynb). Defaults to the optional Drive archive cache, with extraction on runtime disk. Set `USE_DRIVE_CACHE=False` to run independently. This stage audits data alignment, not verification scores; historical station metadata still needs validation.

## Stage 03 — Baseline reproduction
Open [03_baseline_reproduction.ipynb in Colab](https://colab.research.google.com/github/priambudihudaf/weather-verif-preprocessing-robustness/blob/main/notebooks/03_baseline_reproduction.ipynb). The notebook reuses the archive cache, computes CRPS and both twCRPS thresholds using the original forecast configurations, density weighting and 99% Diebold–Mariano intervals. A fast ECDF implementation must pass parity checks against the original scores API. Outputs remain provisional until historical metadata and published numerical results are checked. Brier and potential CRPS are not reproduced by this stage.

## Stage 04 — Raw observation reconstruction
Open [04_raw_observation_reconstruction.ipynb in Colab](https://colab.research.google.com/github/priambudihudaf/weather-verif-preprocessing-robustness/blob/main/notebooks/04_raw_observation_reconstruction.ipynb). Start with the diagnostic pilot, inspect the observation match and download audit, then use MODE=full. Raw IEM responses are cached with SHA-256 manifests, and station-level checkpoints allow resumption. The original six-hour aggregation is reproduced before alternate QC or completeness policies. Current source coordinates are not independently verified historical metadata; raw archive vintage differences are reported rather than repaired.
