"""Time Exposure Acoustics (TEA)."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .base import DelayAndSumAlgorithm


class TEA(DelayAndSumAlgorithm):
    """E(r) = ∫ w(t) · (Σ_i p(r_i, t + τ_i))² dt

    coherence : "none" | "cf" | "scf"   Coherence weighting applied per time sample.
    scf_p     : float                    Exponent for SCF; ignored when coherence != "scf".
    """

    def __init__(self, coherence: str = "none", scf_p: float = 1.0) -> None:
        assert coherence in ("none", "cf", "scf")
        self.coherence = coherence
        self.scf_p = scf_p

    def _process_pixel(self, delayed_signals: jax.Array, in_bounds: jax.Array) -> jax.Array:
        s = jnp.where(in_bounds, delayed_signals, 0.0)
        summed = jnp.sum(s, axis=0)                          # coherent sum [n_time]

        if self.coherence == "cf":
            n_valid = jnp.sum(in_bounds, axis=0).clip(1)
            coherent_power = summed ** 2
            incoherent_power = jnp.sum(s ** 2, axis=0)
            w = coherent_power / (n_valid * incoherent_power + 1e-12)
            return jnp.sum(w * coherent_power)

        elif self.coherence == "scf":
            signs = jnp.sign(s)
            n_valid = jnp.sum(in_bounds, axis=0).clip(1)
            mean_sign = jnp.sum(signs * in_bounds, axis=0) / n_valid  # E[sign] per sample
            std = jnp.sqrt(jnp.clip(1 - mean_sign ** 2, 0, 1))       # sign std dev
            scf = (1 - std) ** self.scf_p
            return jnp.sum(scf * summed ** 2)

        else:
            return jnp.sum(summed ** 2)
