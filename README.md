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

### Observation interval convention
The four successfully retrieved pilot stations (TVL, 12N, LEX, ZZV) matched the archived six-hour observations at every cell (absolute tolerance 1e-6 mm) using right-labelled, right-closed intervals; mean station MAE was approximately 2.37e-17 mm. The public download notebook omits explicit interval settings, which default to left/left for six-hour pandas resampling. The archive-matched convention is used in stage 04, with versioned checkpoints. PBI retrieval returned HTTP 422 in the initial pilot; the DJT alias fallback is now attempted for this response. Full station equivalence and the alias remain to be verified.

## Stage 05 — Controlled preprocessing scenarios
[Open notebook 05 in Colab](https://colab.research.google.com/github/priambudihudaf/weather-verif-preprocessing-robustness/blob/main/notebooks/05_preprocessing_scenarios.ipynb). Uses stage-04 sufficient statistics, not new raw downloads. Eight policies (B1, Q1–Q3, C240/C270/C330/C360) plus published B0. QC alternatives are exploratory six-hour range and neighbor screens inspired by [Ośródka et al. (2025)](https://doi.org/10.5194/amt-18-3229-2025), not their full radar-informed QC. Explicit parameters and units audit are recorded; forecast outcomes are not used to select QC. Stage 06 must compare B0 and B1 and hold scoring choices fixed across scenarios.

## Stage 06 — Forecast verification robustness
[Open in Colab](https://colab.research.google.com/github/priambudihudaf/weather-verif-preprocessing-robustness/blob/main/notebooks/06_forecast_verification_robustness.ipynb). Run smoke mode before full mode. Reuses stage 03 scoring and frozen thresholds, stage 05 observation masks, and verified forecast cache. B0 parity against saved stage 03 components is a gate. Checkpoints are keyed by input and code hashes. Policy-specific density weights reproduce the operational estimand; on shared observation cells with fixed weights all reconstructed policies coincide. DM 99% intervals and exploratory paired 7/14-day block bootstrap assess ranking and changes relative to B1. B0–B1 is source-vintage sensitivity, not a QC treatment.

## Stage 07 — Final scientific analysis
[Open in Colab](https://colab.research.google.com/github/priambudihudaf/weather-verif-preprocessing-robustness/blob/main/notebooks/07_final_scientific_analysis.ipynb). Reads the full stage-06 time-level table and earlier summaries only. Rechecks aggregation and B0 parity, audits threshold mapping, and constructs approximate simultaneous 99% max-standardized calendar-block bootstrap bands over a joint family of 1,080 model and policy contrasts (B0 excluded), with 7/14-day sensitivity. Post-hoc analysis, not preregistered confirmation. Exports tables and vector PDF/300 dpi figures. Historical metadata, physical units and independent publication parity remain open until separately verified.
