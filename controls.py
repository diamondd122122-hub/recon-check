"""Does the score behave? Damage real blocks in known ways and check the score reacts as it should.

Needs blocks saved with:  python recon_check.py SCROLL... --save blocks
Usage: python controls.py blocks --out results/controls.json
"""
import argparse, json, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from recon_check import N, _bin, compare, spectrum

def like_noise(a, share, rng):
    """Replace this share of the block's variance with noise of the same sharpness but no direction, so no layers."""
    n = np.fft.irfftn(np.fft.rfftn(rng.normal(size=a.shape)) * np.sqrt(spectrum(a))[_bin], s=a.shape, axes=(0, 1, 2))
    n *= a.std() / n.std()
    return (a.mean() + np.sqrt(1 - share) * (a - a.mean()) + np.sqrt(share) * n).astype(np.float32)

def one(path):
    a = np.load(path)["a"].astype(np.float32)
    rng = np.random.default_rng(zlib.crc32(path.stem.encode())); pts = rng.integers(24, N - 24, (300, 3))
    tests = dict(same=a, contrast=a * .5 + 40, half_voxel_shift=ndi.shift(a, (.5, .5, .5), order=3, mode="nearest"),
                 blur=ndi.gaussian_filter(a, 1.0), noise=a + rng.normal(0, a.std(), a.shape).astype(np.float32),
                 **{f"like_noise_{int(100 * f):02d}": like_noise(a, f, rng) for f in (.02, .05, .10, .30)})
    out = dict(block=path.stem)
    for k, v in tests.items():
        r = compare(a, v, pts)
        out[k] = dict(raw=r["layer_new"] - r["layer_old"], matched=r["layer_new_matched"] - r["layer_old_matched"])
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("blocks"); ap.add_argument("--out", default="results/controls.json")
    ap.add_argument("--per-scroll", type=int, default=3); ap.add_argument("--jobs", type=int, default=4); o = ap.parse_args()
    files = sorted(p for i in range(1, o.per_scroll + 1) for p in Path(o.blocks).glob(f"*_{i}.npz"))
    with Pool(o.jobs) as p: rows = p.map(one, files)
    Path(o.out).write_text(json.dumps(rows, indent=1)); print(len(rows), "blocks")
    for k in rows[0]:
        if k == "block": continue
        for m in ("raw", "matched"):
            d = np.array([r[k][m] for r in rows]); print(f"{k:17s}{m:8s} median {np.median(d):+.3f}  range {d.min():+.3f} to {d.max():+.3f}")
