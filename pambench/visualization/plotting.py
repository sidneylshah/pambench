"""PAM image visualization utilities."""

from __future__ import annotations
from typing import Literal, Optional

import numpy as np
import numpy.typing as npt
import matplotlib.axes
import matplotlib.figure

from ..data.grid import Grid

_PROFILE_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple",
                   "tab:brown", "tab:pink", "tab:gray"]

# Values below this floor are clipped before taking log10 to avoid log(0).
_LOG_FLOOR = 1e-12

# Maximum number of element tick marks drawn on the transducer indicator line.
_MAX_TRANSDUCER_TICKS = 32


def _apply_db_scale(arr: np.ndarray, ref: float) -> np.ndarray:
    """Normalize arr to ref and convert to dB (10 log10 scale).
    ref=0 is guarded: a zero-energy image returns all-floor dB.
    """
    if ref <= 0:
        return np.full_like(arr, 10.0 * np.log10(_LOG_FLOOR))
    return 10.0 * np.log10(np.clip(arr / ref, a_min=_LOG_FLOOR, a_max=None))


def _draw_transducer(
    ax: matplotlib.axes.Axes,
    element_positions: np.ndarray,
    grid: Grid,
) -> None:
    """Draw the transducer array indicator line with element tick marks."""
    ep = np.asarray(element_positions)
    ex = ep[:, 0] * 1e3               # lateral positions → mm
    y_top = float(ep[:, 1].mean()) * 1e3
    ax.hlines(y_top, ex.min(), ex.max(), colors="cyan", linewidths=1.2, alpha=0.85, zorder=5)
    step = max(1, len(ex) // _MAX_TRANSDUCER_TICKS)
    ax.plot(ex[::step], np.full(len(ex[::step]), y_top), "|",
            color="cyan", markersize=5, markeredgewidth=0.7, alpha=0.75, zorder=5)
    # matplotlib resets ylim after hlines; restore image orientation (depth increases downward)
    ax.set_ylim(grid.y_max * 1e3, grid.y_min * 1e3)
    ax.set_xlim(grid.x_min * 1e3, grid.x_max * 1e3)


def plot_pam(
    pam_image: npt.ArrayLike,
    grid: Grid,
    title: Optional[str] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
    scale: Literal["linear", "dB"] = "linear",
    dB_range: float = 20.0,
    cmap: str = "jet",
    element_positions: Optional[npt.ArrayLike] = None,
    **imshow_kwargs,
) -> tuple[matplotlib.figure.Figure | matplotlib.figure.SubFigure, matplotlib.axes.Axes]:
    """Plot a single [ny, nx] PAM energy image.

    Parameters
    ----------
    pam_image : array-like [ny, nx]
    grid : Grid
    title : str, optional
    ax : matplotlib Axes, optional
        Draw into an existing axes. A new figure is created if None.
    scale : "linear" or "dB"
        "dB" converts to dB scale (10 log10, normalized to the image's own peak).
        Self-normalized: not comparable across separate calls.
    dB_range : float
        Dynamic range shown in dB mode (default 20 dB = 100× energy range).
    cmap : str
        Matplotlib colormap name (default "jet").
    element_positions : array-like [n_elem, 2], optional
        Element positions in metres. Draws a transducer indicator if provided.
    **imshow_kwargs
        Passed through to ax.imshow (e.g. vmin, vmax overrides).
    """
    import matplotlib.pyplot as plt

    img = np.array(pam_image, dtype=np.float64)

    if scale == "dB":
        img = _apply_db_scale(img, img.max())
        vmin = imshow_kwargs.pop("vmin", -dB_range)
        vmax = imshow_kwargs.pop("vmax", 0.0)
        clabel = "Normalized energy (dB)"
    else:
        vmin = imshow_kwargs.pop("vmin", None)
        vmax = imshow_kwargs.pop("vmax", None)
        clabel = "Energy (a.u.)"

    extent = (grid.x_min * 1e3, grid.x_max * 1e3, grid.y_max * 1e3, grid.y_min * 1e3)

    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 6))
    else:
        fig = ax.get_figure()

    im = ax.imshow(img, extent=extent, origin="upper", aspect="auto",
                   cmap=cmap, vmin=vmin, vmax=vmax, **imshow_kwargs)
    ax.xaxis.set_ticks_position('top')
    ax.xaxis.set_label_position('top')
    ax.set_xlabel("Lateral (mm)")
    ax.set_ylabel("Depth (mm)")
    if title:
        ax.set_title(title, pad=28)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(clabel)
    if element_positions is not None:
        _draw_transducer(ax, np.asarray(element_positions), grid)
    return fig, ax


def plot_comparison(
    images_dict: dict,
    grid: Grid,
    scale: Literal["linear", "dB"] = "linear",
    dB_range: float = 20.0,
    cmap: str = "jet",
    colorbar: Literal["shared", "per_image", "none"] = "shared",
    element_positions: Optional[npt.ArrayLike] = None,
    shared_reference: bool = False,
) -> tuple[matplotlib.figure.Figure, np.ndarray]:
    """Side-by-side comparison of any number of [ny, nx] PAM images.

    Parameters
    ----------
    images_dict : dict
        Mapping of label → [ny, nx] image array. Supports any number of entries.
    grid : Grid
    scale : "linear" or "dB"
    dB_range : float
        Dynamic range shown in dB mode (default 20 dB = 100× energy range).
    cmap : str
        Matplotlib colormap name (default "jet").
    colorbar : "shared", "per_image", or "none"
    element_positions : array-like [n_elem, 2], optional
        Element positions in metres. Draws a transducer indicator if provided.
    shared_reference : bool
        False (default): each panel normalized to its own peak — shows spatial structure.
        True: all panels normalized to the global peak — brightness reflects signal strength.
        Works for both scale="dB" and scale="linear".
    """
    import matplotlib.pyplot as plt

    n = len(images_dict)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 6), squeeze=False)
    axes = axes[0]
    extent = (grid.x_min * 1e3, grid.x_max * 1e3, grid.y_max * 1e3, grid.y_min * 1e3)
    arrays = {name: np.array(img, dtype=np.float64) for name, img in images_dict.items()}

    reference = max(arr.max() for arr in arrays.values()) if shared_reference else None

    if scale == "dB":
        clabel = "Normalized energy (dB)"
    else:
        clabel = "Energy (a.u.)"

    ims = []
    for ax, (name, arr) in zip(axes, arrays.items()):
        if scale == "dB":
            ref = reference if reference is not None else arr.max()
            arr = _apply_db_scale(arr, ref)
            vmin, vmax = -dB_range, 0.0
        else:
            vmin = 0.0
            vmax = reference if reference is not None else arr.max()

        im = ax.imshow(arr, extent=extent, origin="upper", aspect="auto",
                       cmap=cmap, vmin=vmin, vmax=vmax)
        ax.xaxis.set_ticks_position('top')
        ax.xaxis.set_label_position('top')
        ax.set_title(name, pad=28)
        ax.set_xlabel("Lateral (mm)")
        ax.set_ylabel("Depth (mm)")
        if element_positions is not None:
            _draw_transducer(ax, np.asarray(element_positions), grid)
        ims.append(im)

    if colorbar == "shared":
        fig.colorbar(ims[-1], ax=axes[-1], fraction=0.046, pad=0.04).set_label(clabel)
    elif colorbar == "per_image":
        for ax, im in zip(axes, ims):
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label(clabel)

    fig.tight_layout()
    return fig, axes


def plot_profile(
    images_dict: dict,
    grid: Grid,
    direction: Literal["axial", "lateral"] = "axial",
    ground_truth: Optional[dict] = None,
    ax: Optional[matplotlib.axes.Axes] = None,
) -> tuple[matplotlib.figure.Figure | matplotlib.figure.SubFigure, matplotlib.axes.Axes]:
    """Plot normalized 1-D energy profiles for one or more PAM images.

    For each algorithm: normalize the image to its own peak, then take the
    maximum projection along the perpendicular axis to produce a 1-D profile.

    - ``"axial"``   — max over lateral (x) → energy vs depth y [mm].
    - ``"lateral"`` — max over depth (y)   → energy vs lateral x [mm].

    Ground truth source positions are marked with black dashed vertical lines.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.get_figure()

    x_arr = np.array(grid.x_array) * 1e3  # mm
    y_arr = np.array(grid.y_array) * 1e3  # mm

    for (name, img), color in zip(images_dict.items(), _PROFILE_COLORS):
        arr = np.array(img, dtype=np.float64)
        peak = arr.max()
        norm = arr / peak if peak > 0 else arr

        if direction == "axial":
            profile = np.max(norm, axis=1)   # [ny] — max over x at each depth
            pos_arr = y_arr
            xlabel = "Depth (mm)"
        else:
            profile = np.max(norm, axis=0)   # [nx] — max over y at each lateral position
            pos_arr = x_arr
            xlabel = "Lateral (mm)"

        ax.plot(pos_arr, profile, color=color, linewidth=1.5, label=name)

    if ground_truth and ground_truth.get("positions"):
        for i, (gx, gy) in enumerate(ground_truth["positions"]):
            gt_mm = gy * 1e3 if direction == "axial" else gx * 1e3
            ax.axvline(gt_mm, color="black", linestyle="--", linewidth=0.9,
                       label="ground truth" if i == 0 else "_")

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Normalized energy")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    return fig, ax
