"""Turn results/*.json into a table (results/summary.csv) and the figure (results/summary.png)."""
import csv, json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def ci(d, rng): return np.percentile(np.median(rng.choice(d, (10000, len(d))), axis=1), [2.5, 97.5])
def load(folder):
    return {p.stem: json.loads(p.read_text())["blocks"] for p in sorted(Path(folder).glob("PHerc*.json"))}

if __name__ == "__main__":
    rng = np.random.default_rng(0); R = load("results"); rows = []
    for s, b in R.items():
        g = lambda k: np.array([x[k] for x in b])
        raw = g("layer_new") - g("layer_old"); m = g("layer_new_matched") - g("layer_old_matched"); d = g("detail_new") - g("detail_old")
        lo, hi = ci(m, rng); rlo, rhi = ci(raw, rng); dlo, dhi = ci(d, rng)
        rows.append(dict(scroll=s, blocks=len(b), alignment=np.median(g("corr")), layering_old=np.median(g("layer_old")), layering_new=np.median(g("layer_new")),
            raw_change=np.median(raw), raw_lo=rlo, raw_hi=rhi, matched_change=np.median(m), matched_lo=lo, matched_hi=hi, matched_p=wilcoxon(m).pvalue,
            blocks_better_matched=int((m > 0).sum()), detail_db=np.median(d), detail_lo=dlo, detail_hi=dhi))
    with open("results/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows({k: f"{v:.4g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    for r in rows: print(" ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r.values()))
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True); y = np.arange(len(rows))[::-1]; 
    for a, k, t in zip(ax, ("detail", "raw", "matched"), ("Fine detail, dB\n(right = new is sharper)", "Layer separation as shipped\n(right = new is better)", "Layer separation at equal sharpness\n(right = new is better)")):
        mid = [r["detail_db" if k == "detail" else k + "_change"] for r in rows]
        a.axvline(0, color="#999", lw=1); a.hlines(y, [r[k + "_lo"] for r in rows], [r[k + "_hi"] for r in rows], color="#257de0", lw=2); a.plot(mid, y, "o", color="#257de0", ms=8, mec="white", mew=1.5)
        a.set_title(t, fontsize=11, loc="left", color="#191919"); a.grid(axis="x", color="#eee"); a.set_axisbelow(True); a.tick_params(length=0, colors="#666")
        for s in a.spines.values(): s.set_visible(False)
    x = max(abs(v) for a in ax[1:] for v in a.get_xlim()); [(a.set_xlim(-x, x), a.set_xticks([-.08, -.04, 0, .04, .08])) for a in ax[1:]]
    ax[0].set_yticks(y, [r["scroll"] for r in rows]); fig.text(.01, .01, "Median of matched blocks per scroll, with 95% bootstrap interval. Middle and right panels share one scale.", fontsize=9, color="#666")
    fig.tight_layout(rect=(0, .04, 1, 1)); fig.savefig("results/summary.png", dpi=160)
