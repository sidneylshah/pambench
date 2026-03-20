"""run_mat.py — plug-and-chug for a complete .mat file.

Edit the USER SETTINGS block, then run the script.
If your file is missing fields (c, element_positions, etc.) see loading_mat.ipynb.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import jax

import pambench
from pambench import LoadOptions, Grid
from pambench.io._mat_io import load_mat_file
from pambench.io.probes import probe_element_positions

#USER SETTINGS
FILE = "sim_data.mat"
C_SOUND = 1540             # speed of sound [m/s]
AXIAL_DEPTH_M = 0.08       # how deep to reconstruct [m]
ATP_FC = 1e6     # source pulse centre frequency [Hz]
ATP_CYCLES = 1   # number of cycles in the source pulse


# load raw mat; use L7-4 probe geometry for element positions
mat      = load_mat_file(FILE)
elem_pos = probe_element_positions("L7-4")
ground_truth = None
data     = pambench.load(mat, LoadOptions(
    c                 = C_SOUND,
    element_positions = elem_pos,
    ground_truth      = ground_truth,
))
lateral_half = float(elem_pos[:, 0].max())
grid         = Grid(-lateral_half, lateral_half, 0.0, AXIAL_DEPTH_M, 140, 140)

print(f"channel_data : {data.channel_data.shape}  (elements × time samples)")
print(f"fs           : {data.fs / 1e6:.3f} MHz  |  c: {data.c:.0f} m/s")
if data.ground_truth:
    print(f"ground truth : {len(data.ground_truth['positions'])} source(s)")

#run algorithms
print("Running TEA...", end=" ", flush=True); t0 = time.perf_counter()
tea_image = pambench.TEA()(data, grid)
jax.block_until_ready(tea_image); print(f"{time.perf_counter() - t0:.1f}s")

print("Running RCB...", end=" ", flush=True); t0 = time.perf_counter()
rcb_image = pambench.RCB(epsilon=3, n_newton=10, diagonal_loading=0.003)(data, grid)
jax.block_until_ready(rcb_image); print(f"{time.perf_counter() - t0:.1f}s")

print("Running ATP...", end=" ", flush=True); t0 = time.perf_counter()
atp_image = pambench.ATP(fc=ATP_FC, cycle_no=ATP_CYCLES)(data, grid)
jax.block_until_ready(atp_image); print(f"{time.perf_counter() - t0:.1f}s")

#plot
images = {"TEA": tea_image, "RCB": rcb_image, "ATP": atp_image}
ep     = np.array(data.element_positions)

fig, axes = pambench.plot_comparison(images, grid, scale="dB", dB_range=20, element_positions=ep)

if data.ground_truth and data.ground_truth.get("positions"):
    for ax in axes:
        for i, (gx, gy) in enumerate(data.ground_truth["positions"]):
            ax.plot(gx * 1e3, gy * 1e3, "w+", markersize=8, markeredgewidth=1.5,
                    label="source" if i == 0 else "_")
        ax.legend(fontsize=8)

plt.tight_layout()
plt.show()
