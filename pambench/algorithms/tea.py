"""Time Exposure Acoustics (TEA)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .base import DelayAndSumAlgorithm


class TEA(DelayAndSumAlgorithm):
    """E(r) = ∫ (Σ_i p(r_i, t + τ_i))² dt"""

    def _process_pixel(self, delayed_signals: jax.Array, in_bounds: jax.Array) -> jax.Array:
        summed = jnp.sum(delayed_signals, axis=0)              # coherent sum over elements [n_time]
        n_valid = jnp.sum(jnp.any(in_bounds, axis=0))         # time steps with ≥1 in-bounds element
        return jnp.sum(summed ** 2) / jnp.maximum(n_valid, 1) # mean-squared over valid samples only
