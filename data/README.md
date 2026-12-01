# Data placement

Choose a persistent data root, e.g. Google Drive `MyDrive/weather-verif-preprocessing-robustness/data/`, or the local cloned repository's `data/` folder.

Place ALL eight original files, unchanged and without unzipping, in `archives/`:

| Filename | Profile |
|---|---|
| obs.zip | point and full |
| graphcast-gfs_1.zip | point and full |
| hrrr_1.zip | point and full |
| clim_0.99.nc | point and full |
| graphcast-gfs_3.zip | full |
| hrrr_7_9.zip | full |
| hrrr_21_27.zip | full |
| clim_0.999.nc | full |

Source: https://zenodo.org/records/19672887 (CC BY 4.0). The first four are sufficient for a preliminary point-only experiment; the full profile is needed for original neighbourhood comparisons. The notebook can fetch missing files and verify their published checksums. Keep the archives unchanged. The code extracts NetCDF files to separate directories within `extracted/` and leaves threshold files in `archives/`.

`raw_asos/` is reserved for later acquisition of one-minute station observations. Do not manually upload them yet. Six-hour observations are already processed; they cannot recover deleted minute-level observations.

Do not commit large data or credentials to GitHub. All these paths are ignored by Git; the placeholder files are tracked only to document the structure.
