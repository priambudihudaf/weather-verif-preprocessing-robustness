"""Acquire immutable original files and inspect the reproduction inputs."""
from pathlib import Path
from urllib.request import urlopen, Request
import hashlib
import json
import shutil
import zipfile
import time
import xarray as xr

RECORD = "https://zenodo.org/api/records/19672887"
POINT = ("obs.zip", "graphcast-gfs_1.zip", "hrrr_1.zip", "clim_0.99.nc")
FULL = POINT + ("graphcast-gfs_3.zip", "hrrr_7_9.zip", "hrrr_21_27.zip", "clim_0.999.nc")
VARIABLES = {"obs.zip": "precip", "graphcast-gfs_1.zip": "apcp",
             "graphcast-gfs_3.zip": "apcp", "hrrr_1.zip": "APCP_6hr_acc_fcst",
             "hrrr_7_9.zip": "APCP_6hr_acc_fcst", "hrrr_21_27.zip": "APCP_6hr_acc_fcst",
             "clim_0.99.nc": "total_precipitation_6hr",
             "clim_0.999.nc": "total_precipitation_6hr"}

def digest(path, algorithm):
    h = hashlib.new(algorithm)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def prepare(data_root, profile="point", download_missing=True, archive_root=None):
    if profile not in ("point", "full"):
        raise ValueError("profile must be point or full")
    root = Path(data_root)
    archive = Path(archive_root) if archive_root is not None else root / "archives"
    extracted = root / "extracted"
    archive.mkdir(parents=True, exist_ok=True)
    extracted.mkdir(parents=True, exist_ok=True)
    with urlopen(Request(RECORD, headers={"User-Agent": "weather-verif-reproduction/1.0"}), timeout=60) as r:
        record = json.load(r)
    metadata = {f["key"]: f for f in record["files"]}
    output = []
    for name in POINT if profile == "point" else FULL:
        meta = metadata[name]
        path = archive / name
        algo, expected = meta["checksum"].split(":", 1)
        if not path.exists():
            if not download_missing:
                raise FileNotFoundError(path)
            print("Downloading", name, flush=True)
            temporary = path.with_suffix(path.suffix + ".part")
            # Retry transient network errors; never accept partial or altered files.
            for attempt in range(3):
                try:
                    with urlopen(Request(meta["links"]["self"], headers={"User-Agent": "weather-verif-reproduction/1.0"}), timeout=120) as response, temporary.open("wb") as f:
                        shutil.copyfileobj(response, f, length=1024 * 1024)
                    if temporary.stat().st_size != meta["size"] or digest(temporary, algo) != expected:
                        raise ValueError(f"Downloaded file failed checksum/size: {name}")
                    temporary.replace(path)
                    break
                except (OSError, ValueError) as exc:
                    temporary.unlink(missing_ok=True)
                    if attempt == 2:
                        raise
                    print(f"Download attempt {attempt + 1} failed for {name}: {exc}", flush=True)
                    time.sleep(2 ** attempt)
        if path.stat().st_size != meta["size"] or digest(path, algo) != expected:
            raise ValueError(f"Existing file failed published checksum/size: {path}")
        if name.endswith(".zip"):
            target = extracted / path.stem
            target.mkdir(exist_ok=True)
            with zipfile.ZipFile(path) as z:
                members = [m for m in z.infolist() if not m.is_dir() and m.filename.lower().endswith(".nc")]
                if not members:
                    raise ValueError(f"No NetCDF members in {name}")
                basenames = [Path(m.filename).name for m in members]
                if len(set(basenames)) != len(basenames):
                    raise ValueError(f"Duplicate NetCDF basenames in {name}")
                marker = target / ".verified_archive"
                cached = (marker.exists() and marker.read_text() == meta["checksum"]
                          and all((target / b).is_file() and (target / b).stat().st_size == m.file_size
                                  for m, b in zip(members, basenames)))
                for m, basename in ([] if cached else zip(members, basenames)):
                    dest = target / basename
                    # Always extract from the verified archive; reading to EOF verifies CRC.
                    temporary = dest.with_suffix(".nc.part")
                    with z.open(m) as src, temporary.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    temporary.replace(dest)
                marker.write_text(meta["checksum"])
            paths = [target / n for n in sorted(basenames)]
        else:
            paths = [path]
        # Inspect one representative member per archive, including variable and dimensions.
        # Full per-file timestamp and coordinate alignment is a separate baseline step.
        with xr.open_dataset(paths[0]) as ds:
            var = VARIABLES[name]
            if var not in ds:
                raise ValueError(f"{var} missing in {paths[0]}")
            row = {"archive": name, "checksum": meta["checksum"], "bytes": meta["size"],
                   "netcdf_files": len(paths), "sample_file": paths[0].name,
                   "variable": var, "sample_dimensions": dict(ds[var].sizes),
                   "units_attribute": str(ds[var].attrs.get("units", "not set"))}
        output.append(row)
        print("Verified", name, row["sample_dimensions"], flush=True)
    return output
