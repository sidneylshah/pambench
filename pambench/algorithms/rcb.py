"""Robust Capon Beamforming (RCB-PAM).

# Coviello et al 2015: Passive acoustic mapping utilizing optimal beamforming in ultrasound therapy monitoring
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .base import DelayAndSumAlgorithm

# Numerical stabilisation constants.
# All are chosen to be negligible relative to typical covariance-matrix magnitudes while preventing NaN/Inf from exact-zero denominators.
_EIGENVALUE_FLOOR_RATIO = 1e-6   # gamma_min floor as a fraction of the largest eigenvalue
_BRACKET_STABILITY_EPS  = 1e-12  # avoids /0 when computing the initial λ bracket
_NEWTON_DERIV_EPS       = 1e-30  # avoids /0 when f′(λ) ≈ 0 in the Newton step
_NORM_EPS               = 1e-12  # avoids /0 when renormalising â to ||â||² = N
_INVERT_EPS             = 1e-12  # avoids /0 in the eigenvalue-based pseudo-inverse of Rs
_CAPON_WEIGHT_EPS       = 1e-30  # avoids /0 in the Capon weight denominator âᵀRs⁻¹â


class RCB(DelayAndSumAlgorithm):
    """Capon beamformer with steering-vector uncertainty set

    epsilon : float           Uncertainty bound ε 
    n_newton : int            Newton iterations to solve for the Lagrange multiplier λ
    diagonal_loading : float  Regularisation δ added to the diagonal of Rs
    """

    def __init__(self, epsilon: float, n_newton: int, diagonal_loading: float) -> None:
        self.epsilon          = float(epsilon)
        self.n_newton         = int(n_newton)
        self.diagonal_loading = float(diagonal_loading)

    def _process_pixel(self, delayed_signals: jax.Array, in_bounds: jax.Array) -> jax.Array:
        n_elem = delayed_signals.shape[0]

        # sample covariance 
        Rs = delayed_signals @ delayed_signals.T
        if self.diagonal_loading > 0:
            Rs = Rs + self.diagonal_loading * jnp.eye(n_elem)

        eigenvalues, U = jnp.linalg.eigh(Rs)           # Rs = U Λ Uᵀ, eigenvalues ascending

        a_bar = jnp.ones(n_elem)                         # nominal steering vector (uniform array)
        Z = U.T @ a_bar                                  # projections onto eigenvectors
        gamma_max = eigenvalues[-1]
        gamma_min = jnp.maximum(eigenvalues[0], gamma_max * _EIGENVALUE_FLOOR_RATIO)
        norm_a_bar = jnp.sqrt(jnp.sum(a_bar ** 2))
        sqrt_eps = jnp.sqrt(self.epsilon)

        # bracket λ: the constraint f(λ) = ||â(λ)||² − ε = 0 is monotone in λ
        lam_lo = jnp.maximum((norm_a_bar - sqrt_eps) / (gamma_max * sqrt_eps + _BRACKET_STABILITY_EPS), 1e-8)
        lam_hi = jnp.maximum((norm_a_bar - sqrt_eps) / (gamma_min * sqrt_eps + _BRACKET_STABILITY_EPS), lam_lo)

        def newton_step(lam, _):
            denom = 1 + lam * eigenvalues                               # diagonal of (I + λΛ)
            g = jnp.sum(Z**2 / denom**2) - self.epsilon                # f(λ)
            g_prime = jnp.sum(-2 * Z**2 * eigenvalues / denom**3)      # f′(λ)
            return jnp.clip(lam - g / (g_prime + _NEWTON_DERIV_EPS), lam_lo, lam_hi), None

        lam, _ = jax.lax.scan(newton_step, (lam_lo + lam_hi) / 2, None, length=self.n_newton)

        # robust steering vector: â = ā − U(I + λΛ)⁻¹Uᵀā, then normalize to ||â||² = N
        a_hat = a_bar - U @ (Z / (1 + lam * eigenvalues))
        a_hat = a_hat * jnp.sqrt(n_elem) / (jnp.linalg.norm(a_hat) + _NORM_EPS)

        # Rs⁻¹â via eigendecomposition (avoids forming the explicit inverse)
        inv_R_a = U @ ((U.T @ a_hat) / (eigenvalues + _INVERT_EPS))

        # Capon weights: w = Rs⁻¹â / (âᵀRs⁻¹â)
        w = inv_R_a / (a_hat.T @ inv_R_a + _CAPON_WEIGHT_EPS)

        q = w @ delayed_signals                         # beamformed signal [n_time]
        return jnp.sum(q ** 2)
