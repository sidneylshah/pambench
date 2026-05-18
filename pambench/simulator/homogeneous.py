"""Homogeneous-medium analytical PAM data simulator.

Free-space propagation only: delay + 1/√r amplitude falloff, no PDE solver.
Source and receiver positions are specified in millimetres.
Returns a PamData object and a suggested reconstruction grid bounds dict.

Coordinate convention: x = lateral (left→right), y = depth (surface→far field).
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp

from ..data.recording import PamData


_GRID_MARGIN_M = 0.01   # margin around source/receiver extent for grid bounds [m]
_DIST_GUARD    = 1e-12  # prevents division by zero when a source is on a receiver


def simulate(
    *,
    sources: list[tuple[float, float, float, float]],
    fc: float = 500e3,
    c: float = 1500.0,
    fs: float = 10e6,
    t_span: float = 3e-4,
    n_periods: int = 5,
    n_rx: int = 64,
    rx_depth_mm: float = 0.0,
    rx_lat_min_mm: float = -19.0,
    rx_lat_max_mm: float = 19.0,
    snr_dB: float = 60.0,
    seed: int = 0,
    harmonics: list[tuple[int, float]] | None = None,
) -> tuple[PamData, dict]:
    """Simulate passive acoustic mapping channel data.

    Parameters
    ----------
    sources:
        List of ``(depth_mm, lateral_mm, amplitude, delay_s)`` tuples.
        ``depth_mm``   — depth from the transducer surface [mm].
        ``lateral_mm`` — lateral position across the aperture [mm].
        ``amplitude``  — relative source strength (1.0 = full).
        ``delay_s``    — firing delay [s]; must be ≥ 0 and **0 for ATP**.
    fc:
        Source center frequency [Hz].
    c:
        Speed of sound [m/s].
    fs:
        Sampling rate [Hz].
    t_span:
        Total recording duration [s].
        Rule of thumb: ``max_depth_mm / (c * 1000) * 2``.
        A warning is raised when the value is too short for the scene.
    n_periods:
        Pulse length in cycles. Fewer cycles = sharper axial PSF.
    n_rx:
        Number of receiver elements.
    rx_depth_mm:
        Depth of the receiver array [mm]. 0 = transducer surface.
    rx_lat_min_mm:
        Lateral position of the leftmost receiver element [mm]. Default -19.0 (centered at 0).
    rx_lat_max_mm:
        Lateral position of the rightmost receiver element [mm]. Default +19.0 (centered at 0).
    snr_dB:
        Peak-amplitude SNR [dB]: ``noise_std = peak / 10^(snr_dB / 20)``.
        Use 200 for near-noiseless data.
    seed:
        JAX PRNG seed for reproducible noise.
    harmonics:
        Optional list of ``(n, amplitude)`` pairs adding ``amplitude * sin(2π·n·fc·t)``
        to the pulse carrier. E.g. ``[(2, 0.10), (3, 0.05)]``. Defaults to no harmonics.

    Returns
    -------
    data:
        PamData with channel data, element positions, and ground truth.
    grid_bounds:
        Dict with ``x_min``, ``x_max``, ``y_min``, ``y_max`` in metres,
        sized to cover all sources and receivers with a 1 cm margin.
    """
    dt = 1.0 / fs
    Nt = int(t_span * fs)

    rx_y_m = rx_depth_mm * 1e-3
    rx_x_m = jnp.linspace(rx_lat_min_mm * 1e-3, rx_lat_max_mm * 1e-3, n_rx)
    element_positions = jnp.stack([rx_x_m, jnp.full(n_rx, rx_y_m)], axis=1)  # [n_rx, 2]

    fire_delays = [d for _, _, _, d in sources]
    if any(d < 0 for d in fire_delays):
        raise ValueError(f"All delay_s values must be ≥ 0; got {min(fire_delays):.3g} s.")

    max_dist = 0.0
    for depth_mm, lateral_mm, _, _ in sources:
        dists = jnp.sqrt((rx_x_m - lateral_mm * 1e-3) ** 2 + (rx_y_m - depth_mm * 1e-3) ** 2)
        max_dist = max(max_dist, float(jnp.max(dists)))

    needed_span = max_dist / c + max(fire_delays) + n_periods / fc
    if needed_span > t_span:
        warnings.warn(
            f"t_span={t_span * 1e6:.1f} µs may be too short; signals could need up to "
            f"{needed_span * 1e6:.1f} µs (propagation {max_dist * 1e3:.1f} mm + delay + pulse). "
            f"Consider t_span ≥ {needed_span * 1.1:.2e} s to avoid wrap-around.",
            UserWarning,
            stacklevel=2,
        )

    t_axis = jnp.arange(Nt) * dt
    pulse_duration = n_periods/fc
    hann_window = 0.5* (1.0-jnp.cos(2 * jnp.pi * t_axis / pulse_duration))
    gate = jnp.where(t_axis <pulse_duration, 1.0, 0.0 )
    carrier = jnp.sin(2*jnp.pi*fc*t_axis)
    if harmonics:
        for n, amp in harmonics:
            if n * fc >= fs / 2:
                raise ValueError(
                    f"Harmonic {n}×fc={n*fc:.0f} Hz exceeds Nyquist ({fs/2:.0f} Hz)"
                )
            carrier = carrier + amp * jnp.sin(2*jnp.pi*n*fc*t_axis)
    pulse = carrier * hann_window * gate

    ground_truth_pos = [[lat * 1e-3, dep * 1e-3] for dep, lat, _, _ in sources]

    depths_m   = jnp.array([d * 1e-3 for d, _, _, _ in sources])
    laterals_m = jnp.array([l * 1e-3 for _, l, _, _ in sources])
    amplitudes = jnp.array([a       for _, _, a, _ in sources])
    delays_s   = jnp.array([d       for _, _, _, d in sources])

    def _simulate_one_source(depth_m, lateral_m, amplitude, delay_s):
        fire_shift = jnp.round(delay_s * fs).astype(int)
        fired_pulse = jnp.roll(pulse, fire_shift)
        dist = jnp.sqrt((rx_x_m - lateral_m) ** 2 + (rx_y_m - depth_m) ** 2)
        delay_indices = jnp.round(dist / (c * dt)).astype(int)  # only non-differentiable line
        delayed = jax.vmap(jnp.roll, in_axes=(None, 0))(fired_pulse, delay_indices)
        return delayed * amplitude * (dist + _DIST_GUARD)[:, None] ** -0.5

    contributions = jax.jit(jax.vmap(_simulate_one_source))(depths_m, laterals_m, amplitudes, delays_s)
    rx_signals = jnp.sum(contributions, axis=0)

    peak = jnp.max(jnp.abs(rx_signals))
    noise_std = peak / (10.0 ** (snr_dB / 20.0))
    noise = jax.random.normal(jax.random.PRNGKey(seed), rx_signals.shape, dtype=jnp.float32)
    rx_signals = rx_signals + noise * noise_std

    data = PamData(
        channel_data=rx_signals.astype(jnp.float32),
        element_positions=element_positions.astype(jnp.float32),
        fs=float(fs),
        c=float(c),
        ground_truth={"positions": ground_truth_pos},
        metadata={"source": "homogeneous_sim", "snr_dB": snr_dB},
    )

    all_x_m = [pos[0] for pos in ground_truth_pos] + rx_x_m.tolist()
    all_y_m = [pos[1] for pos in ground_truth_pos] + [rx_y_m]
    grid_bounds = {
        "x_min": float(min(all_x_m)) - _GRID_MARGIN_M,
        "x_max": float(max(all_x_m)) + _GRID_MARGIN_M,
        "y_min": max(0.0, float(min(all_y_m)) - _GRID_MARGIN_M),
        "y_max": float(max(all_y_m)) + _GRID_MARGIN_M,
    }

    return data, grid_bounds
