#!/usr/bin/env python3
"""Structural scaling law of the host relay vs GPU count (bulk a2a, 256 MiB).

Each GPU has (N-1) xGMI links but only 1 PCIe root, so the relay's relative value
scales as ~ 1 + BW_relay / ((N-1)*BW_d2d_perlane). Two measured quantities from
../a2a_multirail/findings.md are overlaid:
  - instantaneous additive-throughput ratio (event-timed, counts both PCIe dirs)
  - wall-clock completion speedup (send-leg bound, the honest number)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

# Measured (a2a_multirail/findings.md), 256 MiB bulk a2a, per-GPU:
N = np.array([2, 4, 8])
bw_d2d_lane = 58.0                         # GB/s per xGMI lane (plateau)
bw_relay_send = np.array([48.5, 44.0, 30.0])   # wall-clock offloadable send/GPU
instantaneous = np.array([1.83, 1.28, 1.09])   # event-timed additive-throughput ratio
completion = np.array([1.82, 1.13, 1.05])       # wall-clock completion speedup

# Structural model: relative value = 1 + BW_relay_send / ((N-1) * bw_d2d_lane)
Nfine = np.linspace(2, 8, 100)
# use the 8-GPU-ish sustainable send ~30 for the dense-mesh asymptote and 48 for sparse
model_hi = 1 + 48.5 / ((Nfine - 1) * bw_d2d_lane)
model_lo = 1 + 30.0 / ((Nfine - 1) * bw_d2d_lane)

fig, ax = plt.subplots(figsize=(7.2, 5.2))
ax.fill_between(Nfine, model_lo, model_hi, color="#cbd5e1", alpha=0.6,
                label="structural model  1 + BW$_{relay}$/((N\u22121)\u00b7BW$_{d2d}$)\n(send 30\u201348 GB/s band)")
ax.plot(N, instantaneous, "o-", color="#2a9d8f", label="measured instantaneous additive-BW ratio")
ax.plot(N, completion, "s-", color="#d1495b", label="measured wall-clock completion speedup")
ax.axhline(1.0, color="k", lw=0.8, ls=":")
for x, y in zip(N, completion):
    ax.annotate(f"{y:.2f}\u00d7", (x, y), textcoords="offset points", xytext=(6, -12),
                color="#d1495b", fontsize=9)
for x, y in zip(N, instantaneous):
    ax.annotate(f"{y:.2f}\u00d7", (x, y), textcoords="offset points", xytext=(6, 6),
                color="#2a9d8f", fontsize=9)
ax.set_xticks([2, 4, 8])
ax.set_xlabel("GPUs in the all-to-all group (N)")
ax.set_ylabel("relay value vs D2D-only (\u00d7)")
ax.set_title("Host-relay scaling law: (N\u22121) xGMI links vs 1 PCIe root per GPU\n"
             "8\u00d7 MI355X (gfx950), bulk a2a 256 MiB")
ax.grid(True, ls=":", alpha=0.4)
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
out = os.path.join(HERE, "scaling_law.png")
fig.savefig(out, dpi=130)
print("wrote", out)
