"""Which CT reconstruction of the same Herculaneum scroll separates the papyrus layers better?

Compares two public reconstructions block by block at matched places, streaming only the
blocks it needs (no GPU, no bulk download).  Usage:
    python recon_check.py PHerc0125 --blocks 24 --out results
"""
import argparse, http.client, json, time, urllib.error, urllib.request, zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import vc_delta3d

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
# Alignments by campbelltron1 (ScrollPrize/villa issue 3139), read from their source at a fixed commit.
TRANSFORMS = "https://raw.githubusercontent.com/campbelltron1/villa/2c0d964e8919718f4cad0d76d32ce554c2900ac2/transforms-20261223/"
HERE = Path(__file__).parent
N = 128          # block edge, voxels
MISSING = 2**64 - 1

def fetch(key, rng=None):
    """Bytes of a public object, or None if it does not exist. Never treats other errors as empty."""
    req = urllib.request.Request(BASE + key, headers={"Range": f"bytes={rng}"} if rng else {})
    for attempt in range(6):
        try:
            return urllib.request.urlopen(req, timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
            if attempt == 5: raise
        except (OSError, http.client.HTTPException):   # includes downloads cut off part-way
            if attempt == 5: raise
        time.sleep(1 + attempt)

class PlainVolume:
    """Uncompressed zarr v2 (the original volumes)."""
    def __init__(self, path, level=0):
        self.path = f"{path}/{level}"
        m = json.loads(fetch(self.path + "/.zarray"))
        if m["compressor"] is not None or m["dtype"] != "|u1": raise ValueError(f"unsupported array {self.path}: {m}")
        self.shape, self.chunk = tuple(m["shape"]), tuple(m["chunks"])
        self.sep = m.get("dimension_separator", ".")
    def load(self, k):
        b = fetch(self.path + "/" + self.sep.join(map(str, k)))
        return None if b is None else np.frombuffer(b, np.uint8).reshape(self.chunk)

class ShardedVolume:
    """zarr v3 shards of vc-delta3d chunks (the .vcd3d.zarr volumes)."""
    def __init__(self, path, level=0):
        self.path = f"{path}/{level}"
        m = json.loads(fetch(self.path + "/zarr.json"))
        c = m["codecs"][0]["configuration"]
        self.shape, self.chunk = tuple(m["shape"]), tuple(c["chunk_shape"])
        self.per = tuple(s // i for s, i in zip(m["chunk_grid"]["configuration"]["chunk_shape"], self.chunk))
        self.index = {}
    def load(self, k):
        shard = tuple(a // p for a, p in zip(k, self.per))
        key = self.path + "/c/" + "/".join(map(str, shard))
        if key not in self.index:
            n = int(np.prod(self.per)) * 16 + 4
            b = fetch(key, f"-{n}")
            self.index[key] = None if b is None else np.frombuffer(b[:-4], "<u8").reshape(*self.per, 2)
        ix = self.index[key]
        if ix is None: return None
        off, size = map(int, ix[tuple(a % p for a, p in zip(k, self.per))])
        if off == MISSING: return None
        b = fetch(key, f"{off}-{off + size - 1}")
        if len(b) != size: raise IOError("short read")
        return np.frombuffer(vc_delta3d.decompress(b, int(np.prod(self.chunk))), np.uint8).reshape(self.chunk)

def read(vol, lo, size):
    """Box starting at lo (z,y,x); missing chunks are zero, as in zarr."""
    lo = np.asarray(lo); out = np.zeros(size, np.uint8); ch = np.asarray(vol.chunk)
    first, last = np.maximum(lo, 0) // ch, (lo + size - 1) // ch
    ks = [tuple(first + i) for i in np.ndindex(*(last - first + 1))]
    with ThreadPoolExecutor(8) as ex:
        for k, a in zip(ks, ex.map(vol.load, ks)):
            if a is None: continue
            s = np.asarray(k) * ch
            b0, b1 = np.maximum(s, lo), np.minimum(s + ch, lo + size)
            out[tuple(slice(p, q) for p, q in zip(b0 - lo, b1 - lo))] = a[tuple(slice(p, q) for p, q in zip(b0 - s, b1 - s))]
    return out

# ---------------------------------------------------------------- measurements
def normals(v, pts, sigma=6.0):
    """Sheet normal at each point: main axis of the structure tensor."""
    g = [ndi.gaussian_filter(v, 1.5, order=o) for o in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    T = np.empty((len(pts), 3, 3))
    for i in range(3):
        for j in range(i, 3):
            T[:, i, j] = T[:, j, i] = ndi.gaussian_filter(g[i] * g[j], sigma)[tuple(pts.T)]
    return np.linalg.eigh(T)[1][:, :, 2]

def layering(v, pts, nrm, half=16, inplane=6):
    """Share of local brightness variation that is explained by depth across the sheets.

    1 = perfectly flat, clean layers; near 0 = no layers. Unchanged by brightness or contrast scaling.
    """
    a = np.where(np.abs(nrm[:, :1]) < .9, [[1., 0, 0]], [[0, 1., 0]])
    u = np.cross(nrm, a); u /= np.linalg.norm(u, axis=1, keepdims=True); w = np.cross(nrm, u)
    t = np.arange(-half, half + 1.); s = np.arange(-inplane, inplane + 1., 2)
    D, A, B = np.meshgrid(t, s, s, indexing="ij")
    c = (pts[:, None] + D.ravel()[None, :, None] * nrm[:, None] + A.ravel()[None, :, None] * u[:, None]
         + B.ravel()[None, :, None] * w[:, None])
    p = ndi.map_coordinates(v, c.reshape(-1, 3).T, order=1, mode="nearest").reshape(len(pts), len(t), -1)
    k = p.shape[2]; total = p.var(axis=(1, 2)); between = p.mean(2).var(1); within = p.var(axis=2, ddof=1).mean(1)
    # subtract what pure noise would contribute to the depth profile
    return np.clip((between - within / k) / np.maximum(total, 1e-9), 0, 1)

_r = np.sqrt(sum(f**2 for f in np.meshgrid(*[np.fft.fftfreq(N)] * 2, np.fft.rfftfreq(N), indexing="ij")))
_bin = np.minimum((_r * N).round().astype(int), N // 2); _cnt = np.bincount(_bin.ravel())
_h = np.hanning(N); _win = _h[:, None, None] * _h[None, :, None] * _h[None, None, :]

def spectrum(v):
    return np.bincount(_bin.ravel(), (np.abs(np.fft.rfftn((v - v.mean()) * _win)) ** 2).ravel()) / _cnt

def fine_detail(P):
    """Energy at 4-8 voxel wavelengths relative to 12-40 voxel (sheet-scale) wavelengths, in dB."""
    f = np.arange(len(P)) / N
    return 10 * np.log10(P[(f >= 1/8) & (f < 1/4)].mean() / P[(f >= 1/40) & (f < 1/12)].mean())

def match_sharpness(a, b):
    """Filter both blocks to one common spectrum so that neither wins just by being blurrier."""
    f = np.arange(N // 2 + 1) / N; band = (f >= 1/40) & (f < 1/12)
    a, b = a - a.mean(), b - b.mean(); Pa, Pb = spectrum(a), spectrum(b)
    b = b * np.sqrt(Pa[band].mean() / Pb[band].mean()); Pb = spectrum(b); lo = np.minimum(Pa, Pb)
    def filt(v, P): return np.fft.irfftn(np.fft.rfftn(v) * np.sqrt(lo / np.maximum(P, 1e-12))[_bin], s=v.shape, axes=(0, 1, 2)).astype(np.float32)
    return filt(a, Pa), filt(b, Pb)

def compare(a, b, pts):
    a, b = a.astype(np.float32), b.astype(np.float32)
    L = lambda v: float(np.median(layering(v, pts, normals(v, pts))))
    ma, mb = match_sharpness(a, b)
    return dict(layer_old=L(a), layer_new=L(b), layer_old_matched=L(ma), layer_new_matched=L(mb),
                detail_old=float(fine_detail(spectrum(a))), detail_new=float(fine_detail(spectrum(b))))

def align(a, b):
    """Integer shift of b that best matches a, by phase correlation, and the correlation reached."""
    A, B = (np.fft.rfftn(ndi.gaussian_filter(v.astype(np.float32) - v.mean(), 1.5) * _win) for v in (a, b))
    X = A * np.conj(B); cc = np.fft.irfftn(X / np.maximum(np.abs(X), 1e-9), s=a.shape, axes=(0, 1, 2))
    s = np.array(np.unravel_index(cc.argmax(), cc.shape)); return np.where(s > N // 2, s - N, s)

def corr(a, b):
    a, b = (ndi.gaussian_filter(v.astype(np.float32), 1.5).ravel() for v in (a, b)); return float(np.corrcoef(a, b)[0, 1])

# ---------------------------------------------------------------- sampling
def candidates(path, rng, want, zlo=.14, zhi=.86):
    """Chunk-aligned blocks inside the scroll, spread over height, picked from the coarse level only."""
    v = PlainVolume(path, 5); full = PlainVolume(path, 0); r = 32; e = N // r; out = []
    for zf in np.linspace(zlo, zhi, want):
        z = int(zf * full.shape[0]) // N
        s = read(v, (z * e, 0, 0), (e, v.shape[1], v.shape[2]))
        ny, nx = s.shape[1] // e, s.shape[2] // e
        t = s[:, :ny * e, :nx * e].reshape(e, ny, e, nx, e)
        ok = np.argwhere((t > 0).all(axis=(0, 2, 4)))
        out.append([(z, int(y), int(x)) for y, x in rng.permutation(ok)])
    return out

def run(scroll, want=24, seed=0, save=None):
    vols = json.loads((HERE / "volumes.json").read_text())[scroll]
    old, new = PlainVolume(vols["old"]), ShardedVolume(vols["new"])
    with urllib.request.urlopen(TRANSFORMS + vols["transform"], timeout=60) as r: M = np.vstack([json.loads(r.read())["transformation_matrix"], [0, 0, 0, 1]])
    inv = np.linalg.inv(M); rng = np.random.default_rng(zlib.crc32(scroll.encode()) + seed); rows = []; skipped = dict(edge=0, position=0)
    for cands in candidates(vols["old"], rng, want):
        for k in cands[:6]:
            lo = np.array(k) * N; a = read(old, lo, (N,) * 3)
            if (a == 0).mean() > .01 or (a == 255).mean() > .02: skipped["edge"] += 1; continue
            c = lo + (N - 1) / 2; q = (inv @ [*c[::-1], 1])[:3][::-1]
            start = np.round(q - (N - 1) / 2).astype(int); b = read(new, start, (N,) * 3)
            if (b == 0).mean() > .01: skipped["edge"] += 1; continue
            sh = align(a, b)
            if np.abs(sh).max() > 12: skipped["position"] += 1; continue
            if sh.any(): b = read(new, start - sh, (N,) * 3)
            r = corr(a, b)
            if r < .5: skipped["position"] += 1; continue
            pts = rng.integers(24, N - 24, (300, 3))
            rows.append(dict(scroll=scroll, z=int(lo[0]), y=int(lo[1]), x=int(lo[2]), new_zyx=[int(i) for i in start - sh],
                             shift=[int(i) for i in sh], corr=r, **compare(a, b, pts)))
            if save: np.savez_compressed(Path(save) / f"{scroll}_{len(rows)}.npz", a=a, b=b)
            break
    return dict(scroll=scroll, **vols, seed=seed, skipped=skipped, blocks=rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("scrolls", nargs="+")
    ap.add_argument("--blocks", type=int, default=24); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="results"); ap.add_argument("--save")
    o = ap.parse_args(); Path(o.out).mkdir(exist_ok=True)
    if o.save: Path(o.save).mkdir(exist_ok=True)
    for s in o.scrolls:
        r = run(s, o.blocks, o.seed, o.save); Path(o.out, f"{s}.json").write_text(json.dumps(r, indent=1))
        d = [b["layer_new_matched"] - b["layer_old_matched"] for b in r["blocks"]]
        print(s, "blocks", len(d), "skipped", r["skipped"], "median layering change (sharpness matched) %+.3f" % np.median(d))
