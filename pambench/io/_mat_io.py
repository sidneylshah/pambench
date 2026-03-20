"""MATLAB file I/O helpers — format detection, key discovery, inspection."""

from __future__ import annotations

import numpy as np

_SENSOR_DATA_KEYS = ["sensor_data", "rfData", "rf_data", "rf", "rfdata", "sensorData"]


def load_mat_file(path: str) -> dict:
    """Load a .mat file regardless of format version.

    Supports MATLAB v5 (scipy) and v7.3 / HDF5 (h5py).
    Returns a plain dict with numpy arrays in the same layout convention as scipy.
    """
    import scipy.io
    try:
        return scipy.io.loadmat(str(path))
    except NotImplementedError:
        pass  # v7.3 HDF5 — fall through to h5py

    try:
        import mat73
    except ImportError:
        raise ImportError(
            "This .mat file is in MATLAB v7.3 (HDF5) format. "
            "Install mat73 to read it:  pip install mat73"
        )

    return mat73.loadmat(str(path))


def inspect_mat(path: str) -> None:
    """Print all variables in a .mat file."""
    mat = load_mat_file(path)
    print(f"Contents of '{path}':")
    for k, v in mat.items():
        if k.startswith("_"):
            continue
        v = np.squeeze(v)
        if v.ndim == 0:
            print(f"  {k:30s}  scalar = {float(v):.6g}")
        else:
            print(f"  {k:30s}  shape={v.shape}  dtype={v.dtype}")
    print()


def find_sensor_data_key(mat: dict, override: str | None = None) -> str:
    """Return the dict key for sensor/RF channel data in mat.
    Tries override first, then common aliases. Raises KeyError if nothing matches.
    """
    candidates = ([override] if override else []) + _SENSOR_DATA_KEYS
    for key in candidates:
        if key in mat:
            return key
    data_keys = [k for k in mat if not k.startswith("_")]
    raise KeyError(
        f"Could not find sensor data. Tried: {candidates}.\n"
        f"Available keys: {data_keys}.\n"
        "Pass channel_data_key='<name>' to specify the correct key."
    )
