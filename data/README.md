# Data placement

The validation notebook automatically downloads all eight original files into `data/archives/` on the runtime disk by default. No manual placement or Google Drive is required. This folder is a temporary cache on Colab; optionally configure a persistent data root to avoid re-downloading after runtime resets.

Files managed by the script:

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

Source: https://zenodo.org/records/19672887 (CC BY 4.0). The first four are sufficient for a preliminary point-only experiment; the full profile is needed for original neighbourhood comparisons. The notebook fetches missing files and verifies their published checksums against the fixed record (not a latest-version alias). Save the generated JSON manifest with the source record and checksums as research provenance. The archive may occasionally be unavailable; a failed download must not silently substitute a different dataset. Keep the archives unchanged. The code extracts NetCDF files to separate directories within `extracted/` and leaves threshold files in `archives/`.

`raw_asos/` is reserved for later acquisition of one-minute station observations. Do not manually upload them yet. Six-hour observations are already processed; they cannot recover deleted minute-level observations.

Do not commit large data or credentials to GitHub. All these paths are ignored by Git; the placeholder files are tracked only to document the structure.
