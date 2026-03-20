"""Load RF channel data into PamData."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import jax
import numpy as np

from ..data.recording import PamData
from ._mat_io import find_sensor_data_key, load_mat_file


@dataclass
class LoadOptions:
    """Optional overrides and metadata for :func:`load`.

    All fields default to None / False, meaning values are read from the file
    wherever possible.  Caller-supplied values always take precedence.
    """
    fs:               Optional[float]                     = None   # sampling frequency [Hz]
    c:                Optional[float]                     = None   # speed of sound [m/s]
    element_positions: Optional[np.ndarray | jax.Array]    = None   # [n_elem, 2] array or None
    channel_data_key: Optional[str]                       = None   # override auto-detected RF data key
    transpose:        bool                                = False  # set True if data is [n_time, n_elem]
    units:            Optional[dict]                      = None   # scale factors, e.g. {"channel_data": 1e3}
    ground_truth:     Optional[dict]                      = None   # {"positions": [...]}
    metadata:         Optional[dict]                      = None


def load(
    path_or_dict: str | Path | dict,
    options: Optional[LoadOptions] = None,
) -> PamData:
    """Load RF channel data from a .mat/.npy file or pre-loaded dict into a PamData object.

    Parameters
    ----------
    path_or_dict : str, Path, or dict
        Path to a .mat or .npy file, or an already-loaded dict (bypasses disk I/O).
    options : LoadOptions, optional
        Optional overrides for fs, c, element_positions, and other settings.
        Values supplied here take precedence over anything found in the file.
        Defaults to LoadOptions() (all fields auto-detected from the file).
    """
    if options is None:
        options = LoadOptions()

    file_fs = file_c = file_ep = None

    if isinstance(path_or_dict, dict):
        cd_raw, file_fs, file_c, file_ep = _extract_mat(path_or_dict, options.channel_data_key)
    else:
        path = Path(path_or_dict)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.suffix.lower() == ".mat":
            cd_raw, file_fs, file_c, file_ep = _load_mat(path, options.channel_data_key)
        elif path.suffix.lower() == ".npy":
            cd_raw = np.load(path)
        else:
            raise ValueError(f"Unsupported format '{path.suffix}'. Supported: .mat, .npy")

    # caller overrides take precedence over file values
    resolved_fs = float(options.fs) if options.fs is not None else (float(file_fs) if file_fs is not None else None)
    resolved_c = float(options.c) if options.c is not None else (float(file_c) if file_c is not None else None)
    resolved_ep = (
        np.asarray(options.element_positions, dtype=np.float32) if options.element_positions is not None
        else (np.asarray(file_ep, dtype=np.float32) if file_ep is not None else None)
    )

    if resolved_fs is None:
        raise ValueError("fs not found in file and not provided. Set LoadOptions(fs=<value>).")
    if resolved_c is None:
        raise ValueError("c not found in file and not provided. Set LoadOptions(c=<value>) in m/s.")
    if resolved_ep is None:
        raise ValueError(
            "element_positions not found in file and not provided. "
            "Set LoadOptions(element_positions=<array [n_elem, 2]>)."
        )

    cd_raw = np.asarray(cd_raw, dtype=np.float32)
    if options.transpose:
        cd_raw = cd_raw.T

    if options.units:
        if "channel_data" in options.units:
            cd_raw = cd_raw * float(options.units["channel_data"])
        if "element_positions" in options.units:
            resolved_ep = resolved_ep * float(options.units["element_positions"])

    _validate(cd_raw, resolved_ep, resolved_fs, resolved_c)

    import jax.numpy as jnp
    return PamData(
        channel_data=jnp.array(cd_raw),
        element_positions=jnp.array(resolved_ep),
        fs=resolved_fs,
        c=resolved_c,
        ground_truth=options.ground_truth,
        metadata=options.metadata,
    )


def _load_mat(path: Path, key: Optional[str]):
    """Return (channel_data, fs, c, element_positions) from a MATLAB .mat file."""
    mat = load_mat_file(str(path))
    return _extract_mat(mat, key)


def _extract_mat(mat: dict, key: Optional[str]):
    """Return (channel_data, fs, c, element_positions) from a pre-loaded mat dict."""
    cd_key = find_sensor_data_key(mat, override=key)
    cd = np.squeeze(mat[cd_key])
    print(f"  Sensor data:  key='{cd_key}'  shape={cd.shape}  dtype={cd.dtype}")

    # fs: prefer dt, then fs field
    file_fs = None
    if "dt" in mat:
        file_fs = 1.0 / float(np.squeeze(mat["dt"]))
        print(f"  fs:           from 'dt'  →  {file_fs/1e6:.4f} MHz")
    elif "fs" in mat:
        file_fs = float(np.squeeze(mat["fs"]))
        print(f"  fs:           from 'fs'  →  {file_fs/1e6:.4f} MHz")

    file_c = None
    if "c" in mat:
        file_c = float(np.squeeze(mat["c"]))
        print(f"  c:            from 'c'   →  {file_c:.0f} m/s")

    file_ep = None
    if "element_positions" in mat:
        file_ep = np.asarray(mat["element_positions"])
        print(f"  elem pos:     from 'element_positions'  shape={file_ep.shape}")

    print()

    return cd, file_fs, file_c, file_ep


def _validate(channel_data, element_positions, fs, c):
    """Raise informative errors if inputs are malformed."""
    if channel_data.ndim != 2:
        raise ValueError(
            f"channel_data must be 2-D [n_elem, n_time], got shape {channel_data.shape}. "
            "Try LoadOptions(transpose=True) if stored as [n_time, n_elem]."
        )
    if element_positions.ndim != 2 or element_positions.shape[1] != 2:
        raise ValueError(
            f"element_positions must be [n_elem, 2], got shape {element_positions.shape}."
        )
    n_cd, n_ep = channel_data.shape[0], element_positions.shape[0]
    if n_cd != n_ep:
        raise ValueError(
            f"channel_data has {n_cd} rows but element_positions has {n_ep} rows. "
            "Try LoadOptions(transpose=True) if channel_data is [n_time, n_elem]."
        )
    if not np.isfinite(channel_data).all():
        raise ValueError("channel_data contains NaN or Inf.")
    if not np.isfinite(element_positions).all():
        raise ValueError("element_positions contains NaN or Inf.")
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}.")
    if not (1000.0 <= c <= 2000.0):
        raise ValueError(
            f"c={c} m/s is outside the expected range [1000, 2000]. "
            "Check units or set LoadOptions(c=<value>) explicitly."
        )
