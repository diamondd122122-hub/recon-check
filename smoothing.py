"""How much Gaussian smoothing makes a Dec 23 block as sharp as the original, and does layering then agree?
Usage: python smoothing.py blocks --out results/smoothing.json
"""
import argparse, json, zlib
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import brentq
from recon_check import N, fine_detail, layering, normals, spectrum
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("blocks"); ap.add_argument("--out", default="results/smoothing.json"); ap.add_argument("--index", type=int, nargs="+", default=[6, 18]); o = ap.parse_args()
rows = []
for f in sorted(p for i in o.index for p in Path(o.blocks).glob(f"*_{i}.npz")):
    d = np.load(f); a, b = d["a"].astype(np.float32), d["b"].astype(np.float32); target = fine_detail(spectrum(a))
    s = brentq(lambda s: fine_detail(spectrum(ndi.gaussian_filter(b, s))) - target, .2, 1.5, xtol=.01)
    pts = np.random.default_rng(zlib.crc32(f.stem.encode())).integers(24, N - 24, (300, 3)); L = lambda v: float(np.median(layering(v, pts, normals(v, pts))))
    rows.append(dict(block=f.stem, sigma=float(s), old=L(a), new=L(b), new_smoothed=L(ndi.gaussian_filter(b, s))))
Path(o.out).write_text(json.dumps(rows, indent=1)); g = lambda k: np.array([r[k] for r in rows])
print(len(rows), "blocks; sigma median %.2f, range %.2f to %.2f" % (np.median(g("sigma")), g("sigma").min(), g("sigma").max()))
print("layering old %.3f, new %.3f, new smoothed %.3f; median paired gap after smoothing %+.3f" % (*[np.median(g(k)) for k in ("old", "new", "new_smoothed")], np.median(g("new_smoothed") - g("old"))))
