"""Picture of matched blocks: original next to Dec 23. Usage: python example.py blocks results/example.png"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = Path(sys.argv[1]); S = ["PHerc0125", "PHerc0257", "PHerc0813", "PHerc1218"]
fig, ax = plt.subplots(2, 4, figsize=(12, 6.4))
for j, s in enumerate(S):
    d = np.load(P / f"{s}_12.npz")
    for i, k in enumerate("ab"):
        v = d[k][64].astype(float); lo, hi = np.percentile(v, [1, 99]); ax[i, j].imshow(v, cmap="gray", vmin=lo, vmax=hi); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    ax[0, j].set_title(s, fontsize=11)
ax[0, 0].set_ylabel("Original"); ax[1, 0].set_ylabel("Dec 23")
fig.text(.01, .01, "Same place in both volumes: middle slice of block 12, 128 voxels wide. Each picture has its own contrast stretch.", fontsize=9, color="#666")
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig(sys.argv[2], dpi=140)
