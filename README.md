# recon-check

**Do the Dec 23 `vctomo-pag1000` volumes separate papyrus layers better than the original volumes?**

Measured at 240 matched places across 10 scrolls: **no better and no worse, once sharpness is equal.** They are about 2.2 dB sharper, and that extra fine detail lowers a layer score taken on the volumes as shipped.

**Practical use:** smoothing a Dec 23 volume with a Gaussian of **sigma 0.74 voxels** gives it the sharpness and layer score of the original. Try that first if a model or threshold tuned on the original volumes behaves differently on the new ones. I have not tested it on a segmentation or ink model.

![Results per scroll](results/summary.png)

| Scroll | Fine detail, new minus old (dB) | Layer score as shipped | Layer score at equal sharpness (95% interval) |
|---|---|---|---|
| PHerc0125 | +2.5 | -0.077 | +0.004 (+0.001 to +0.009) |
| PHerc0191 | +2.2 | -0.070 | -0.003 (-0.008 to +0.003) |
| PHerc0211 | +2.3 | -0.077 | -0.001 (-0.006 to +0.003) |
| PHerc0257 | +2.4 | -0.071 | +0.005 (-0.001 to +0.007) |
| PHerc0268 | +1.9 | -0.056 | -0.005 (-0.011 to +0.001) |
| PHerc0358 | +2.4 | -0.077 | +0.001 (-0.003 to +0.004) |
| PHerc0813 | +2.3 | -0.082 | -0.002 (-0.006 to +0.000) |
| PHerc1203 | +2.4 | -0.078 | +0.001 (-0.005 to +0.005) |
| PHerc1218 | +1.9 | -0.061 | -0.004 (-0.006 to -0.001) |
| PHerc1447 | +1.8 | -0.051 | +0.003 (-0.000 to +0.006) |

- As shipped, the layer score was lower in the new volume in 240 of 240 blocks (median change -0.071).
- At equal sharpness the median change over all blocks is -0.0003, and half of all blocks fall between -0.006 and +0.006. Scroll medians run from -0.005 to +0.005, five up and five down.
- A second random sample (80 new blocks, 8 per scroll, no overlap) gave -0.0004 at equal sharpness and +2.27 dB.
- Smoothing was measured on 20 blocks, 2 per scroll: sigma 0.61 to 0.87, median 0.74. Layer score: original 0.403, new 0.333, new after smoothing 0.399.

![Matched blocks](results/example.png)

## How it works

1. Pick 128-voxel blocks inside the scroll, at 24 heights from 14% to 86%, from the original volume only.
2. Find the same place in the Dec 23 volume with a published alignment, then correct to the nearest voxel. Blocks are read as stored, not resampled.
3. **Layer score:** at 300 points, find the direction across the sheets and measure how much of the local brightness variation is explained by depth in that direction. 1 is flat clean layers, near 0 is none. Brightness and contrast do not change it.
4. **Equal sharpness:** filter both blocks to one common spectrum and score again, because blur alone raises the score.

## Is the score sensitive enough to say "no difference"?

I damaged 10 real blocks, one per scroll, in known ways. Median change in the score at equal sharpness:

| Change made to the block | Score change |
|---|---|
| None, or contrast halved | 0.000 |
| Shifted half a voxel | -0.002 |
| Blurred, sigma 1 voxel | +0.001 (as shipped: +0.080) |
| 2% of variance replaced by noise of the same sharpness | -0.006 |
| 5% | -0.012 |
| 10% | -0.021 |
| 30% | -0.064 |

So the per-scroll differences above, at most 0.005, are smaller than the effect of 2% noise.

## Limits

- It measures layer structure at sheet scale. It does **not** test ink, or whether a segmentation model does better.
- It cannot tell whether the extra fine detail is real papyrus or noise. White noise as strong as the block itself lowers the as-shipped score too, but only moves the equal-sharpness score by -0.011.
- 24 blocks per scroll is a sample. Blocks at the scroll edge, in the top and bottom 14%, or with more than 1% empty voxels are left out.
- Only the 10 scrolls with a published alignment are covered.
- Some per-scroll intervals exclude zero. They point both ways and are no larger than 0.005, so I read them as noise.

## Run it

Needs Python 3.10 or later. No GPU and no bulk download. One scroll takes a few minutes.

```
pip install -r requirements.txt
python recon_check.py PHerc0125 --blocks 24 --save blocks
python controls.py blocks
python smoothing.py blocks
python summary.py
```

To repeat the second sample, add `--seed 1 --blocks 8 --out results_repeat`. To compare other volumes, add their paths and alignment to `volumes.json`.

## Credits and earlier work

- Volumes: [Vesuvius Challenge open data](https://scrollprize.org/data), CC BY-NC 4.0. The pictures in `results/` are made from that data and carry the same licence.
- Alignments: campbelltron1, [ScrollPrize/villa issue 3139](https://github.com/ScrollPrize/villa/issues/3139). They are downloaded from the author's repository when you run the tool, not copied here.
- LynnHenry's report on Hugging Face compared ink contrast on PHerc0172. flummoxjr's `gp13-ink-detectability` looked at scan quality on the original volumes. I found no earlier layer comparison of these ten pairs.
- Code: MIT. Written with help from Claude, an AI assistant.
