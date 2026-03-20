"""Grid — reconstruction region and distance table."""

from __future__ import annotations
from dataclasses import dataclass

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Grid:
    """Immutable 2-D reconstruction grid.

    Parameters
    ----------
    x_min, x_max : float  Lateral extent [m] (left-right across the transducer face).
    y_min, y_max : float  Axial extent [m] (depth, positive away from transducer).
    nx, ny : int          Pixels along each axis.

    Note
    ----
    PAMBench uses x = lateral, y = axial/depth throughout. This differs from
    k-Wave, where "x" is the depth axis. See ``pambench.io.kwave`` for the
    explicit index mapping between the two conventions.
    """

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    nx: int
    ny: int

    def __post_init__(self) -> None:
        if self.nx < 1 or self.ny < 1:
            raise ValueError(f"nx and ny must be ≥ 1, got nx={self.nx}, ny={self.ny}.")
        if self.x_min >= self.x_max:
            raise ValueError(f"x_min must be < x_max, got {self.x_min} ≥ {self.x_max}.")
        if self.y_min >= self.y_max:
            raise ValueError(f"y_min must be < y_max, got {self.y_min} ≥ {self.y_max}.")

    @property
    def x_array(self) -> jax.Array:
        """[nx] lateral pixel coordinates [m]."""
        return jnp.linspace(self.x_min, self.x_max, self.nx)

    @property
    def y_array(self) -> jax.Array:
        """[ny] axial pixel coordinates [m]."""
        return jnp.linspace(self.y_min, self.y_max, self.ny)

    def compute_distances(self, element_positions: jax.Array) -> jax.Array:
        """Return [ny, nx, n_elem] Euclidean distances in metres."""
        x_arr = self.x_array
        y_arr = self.y_array
        x_px = x_arr[None, :, None]                  # [1,  nx, 1]
        y_px = y_arr[:, None, None]                   # [ny, 1,  1]
        x_el = element_positions[None, None, :, 0]    # [1,  1,  n_elem]
        y_el = element_positions[None, None, :, 1]    # [1,  1,  n_elem]
        return jnp.sqrt((x_px - x_el) ** 2 + (y_px - y_el) ** 2)


# JAX pytree: scalars are aux; no array leaves (x_array/y_array are computed from scalars)
jax.tree_util.register_pytree_node(
    Grid,
    lambda g: ([], (g.x_min, g.x_max, g.y_min, g.y_max, g.nx, g.ny)),
    lambda aux, _: Grid(x_min=aux[0], x_max=aux[1], y_min=aux[2], y_max=aux[3], nx=aux[4], ny=aux[5]),
)
