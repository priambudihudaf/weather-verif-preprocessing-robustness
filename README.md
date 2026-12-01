# How Robust Is Weather Forecast Verification to Observational Data Preprocessing? A Controlled Reproduction Study

Research in progress. We reproduce the published precipitation verification experiment of Loveday & Hertneky (2026) before varying observational preprocessing. Forecasts, verification metrics and study domain remain fixed. No final scientific results are claimed yet.

## Reference
- [Original paper](https://doi.org/10.5194/gmd-19-10651-2026)
- [Original code (Apache-2.0)](https://github.com/nicholasloveday/threshold-weighted-spatial-code)
- [Original data, Zenodo record 19672887](https://zenodo.org/records/19672887)
- [ASOS one-minute source](https://mesonet.agron.iastate.edu/request/asos/1min.phtml)

## Start here
1. Open [01_data_validation.ipynb in Colab](https://colab.research.google.com/github/priambudihudaf/weather-verif-preprocessing-robustness/blob/main/notebooks/01_data_validation.ipynb).
2. Set DATA_ROOT to a persistent folder on Google Drive or a local folder named data. See [data guide](data/README.md).
3. Choose point-only (4 files) or full (8 files), then execute all cells. Missing archives can be downloaded automatically; existing files are verified against Zenodo's checksums before extraction.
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
