"""PamData — multi-channel RF data container."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class PamData:
    """Immutable container for RF channel data.

    Parameters
    ----------
    channel_data : [n_elem, n_time] float32
    element_positions : [n_elem, 2] float32  columns = (x, y) [m]
    fs : float      Sampling frequency [Hz].
    c : float       Speed of sound [m/s].
    transducer_position : [2] optional  (x, y) of emitting transducer.
    ground_truth : dict optional  keys: "positions" [n_src, 2], "amplitudes" [n_src].
                   Note: dict contents are not enforced immutable — do not mutate.
    metadata : dict optional
    """

    channel_data: jax.Array
    element_positions: jax.Array
    fs: float
    c: float
    transducer_position: Optional[jax.Array] = None
    ground_truth: Optional[dict] = None
    metadata: Optional[dict] = None

    @property
    def dt(self) -> float:
        """Sampling interval [s]."""
        return 1.0 / self.fs

    @property
    def n_elem(self) -> int:
        """Number of receiver elements."""
        return int(self.channel_data.shape[0])

    @property
    def n_time(self) -> int:
        """Number of time samples."""
        return int(self.channel_data.shape[1])


# JAX pytree: arrays are leaves; scalars/metadata are aux
jax.tree_util.register_pytree_node(
    PamData,
    lambda d: (
        [d.channel_data, d.element_positions, d.transducer_position],
        (d.fs, d.c, d.ground_truth, d.metadata),
    ),
    lambda aux, leaves: PamData(
        channel_data=leaves[0],
        element_positions=leaves[1],
        transducer_position=leaves[2],
        fs=aux[0],
        c=aux[1],
        ground_truth=aux[2],
        metadata=aux[3],
    ),
)
