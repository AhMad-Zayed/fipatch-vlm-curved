# Exp 2 results and diagnostic details

Supplementary material for the [main README](../README.md). It covers Exp 2 (N = 50), the
methodological changes from Exp 1 to Exp 2, and the full Exp 3 diagnostic tables.

**Abbreviations.**
- **ASR:** attack success rate.
- **CI:** confidence interval.
- **pp:** percentage points.
- **PSO:** particle swarm optimization.
- **LP:** linear probe.
- **ZS:** zero-shot.
- **ROI:** region of interest.

`CLIP-LP` is the CLIP ViT-B/32 linear probe and `CLIP-ZS` is zero-shot CLIP ViT-B/32. Conditional
ASR (`ASR_cond`) divides the paper's Eq. 13 success count by the images whose untriggered input
is classified correctly; Eq. 13 ASR (`ASR_eq13`) divides by all N.

## 1. Exp 2: three-way comparison of zero-shot CLIP, trained CLIP and ResNet-50 (N = 50)

Exp 2 introduced the corrected curved renderer. It compared CLIP-LP with CLIP-ZS and a
GTSRB-trained ResNet-50 across five arcs (15–90°) and four radius caps (3, 5, 7, 15 px). The
images are 50 GTSRB test images (10 classes × 5). ASR is conditional; brackets are Wilson 95% CIs.
At N = 50 an interval spans roughly ±7–13 pp, so differences of 1–2 images are not significant.

### Key findings

1. **Curvature reduces the effect of a flat-optimized patch on CLIP-LP, and curvature-aware
   optimization restores it.**
   - At r ≤ 3 px, flat FIPatch fools CLIP-LP on **88%** [75.8, 94.3] of images (43/49).
   - Rendered on a 90° cylinder without re-optimization, the same patch reaches **68%**
     [53.8, 79.6] (32/47).
   - Optimizing through the cylinder restores **87%** [74.8, 94.0] (41/47).

   The comparison is paired (same images, same seeds). The curvature-aware attack succeeds on
   9 images where the transferred patch fails, and never the reverse (exact McNemar p ≈ 0.004).
   The transfer loss grows with arc (88 → 82 → 78 → 77 → 77 → 68%) and appears at r ≤ 5 and 7
   as well (85% and 83% at 90°). At r ≤ 15, large patches saturate it (≥ 98% everywhere).
2. **No curvature effect was observed for ResNet-50.** Flat, transferred and curvature-aware
   ASR stay within 4 pp of each other at every arc and radius cap (r ≤ 3: 62–66%; r ≤ 5:
   82–84%; r ≤ 7 and 15: 96%). 41 of 44 ResNet-50 ASR values are identical under the Exp 1
   renderer; the other 3 differ by one image (2 pp).
3. **The attack is effective at the paper's digital settings.** On ResNet-50 at the paper's
   App. C settings (r ≤ 15 px, ≤ 1,500 queries), flat FIPatch reaches **96%** [86.5, 98.9] with
   366 queries on average. Both failures (#10320, #1000) are sign-localization failures, not
   attack failures.
4. **Both CLIP models have higher flat ASR than ResNet-50 with small patches.** At r ≤ 3 px
   (patch ≈ 1.3–1.9% of the image), flat ASR is 66% for ResNet-50, 88% for CLIP-LP and 100% for
   CLIP-ZS (N = 50; no test was run on these differences). CLIP-LP is nearly as confident as
   ResNet-50 on clean images (mean p_y 0.96 vs. 1.00), so a low decision margin (the Exp 1
   explanation for zero-shot CLIP) does not appear to explain its higher ASR.
5. **Patch size is set by the radius cap, not by λ.** At λ = 0.05 the area penalty is at most
   0.035 nats, against changes in log p_y of 5–20 nats, so at r ≤ 15 patches settle near the cap
   (32–42% of the image). The r_max sweep is therefore the stealth axis.

![ASR vs. curvature](../results/exp2_refined/visuals/fig_asr_vs_curvature.png)

![ASR vs. radius cap](../results/exp2_refined/visuals/fig_asr_vs_radius.png)

### Clean validity check

Curved views must remain recognizable before they are attacked. On the 50-image subset, **both
trained models keep ≥ 94% clean accuracy at every arc from 0° to 90°** under the Exp 2 renderer.
The whole range therefore passes the pre-set 90% validity threshold (`validity_summary.json`).

**Table 1: clean accuracy | mean p(true class), N = 50**

| Model | flat | 15° | 30° | 45° | 60° | 90° |
|---|---|---|---|---|---|---|
| ResNet-50 | 100% \| 1.00 | 100% \| 1.00 | 100% \| 1.00 | 100% \| 1.00 | 100% \| 1.00 | 100% \| 1.00 |
| CLIP-LP | 98% \| 0.96 | 98% \| 0.94 | 98% \| 0.94 | 96% \| 0.93 | 94% \| 0.92 | 94% \| 0.90 |
| CLIP-ZS | 100% \| 0.23 | 82% \| 0.23 | 70% \| 0.23 | 66% \| 0.23 | 62% \| 0.23 | 66% \| 0.23 |

CLIP-LP misclassifies one image even when flat (#11829, 30 km/h → 80 km/h), so its conditional
ASR uses 49 images flat and 47–49 curved.

The subset was selected for images that ResNet-50 and CLIP-ZS classify correctly, which inflates
clean accuracy. On a seeded random sample of 2,000 test images, CLIP-LP's clean accuracy falls
from 87.2% (flat) to **76.8% at 90°**, while ResNet-50 stays at 97.8–98.0%
(`validity_clean_accuracy.csv`).

![Clean validity check](../results/exp2_refined/visuals/fig_validity_clean_accuracy.png)

### Comparison tables (conditional ASR)

The exact k (`N_success`) and n (`N_untriggered_correct`) for every cell, and `ASR_eq13`, are in
`results/exp2_refined/metrics.csv`. `tables.txt` has the same tables as plain text.

**Table 2: paper setting, r_max = 15 px**

| Model | Condition | flat | 15° | 30° | 45° | 60° | 90° |
|---|---|---|---|---|---|---|---|
| ResNet-50 | curvature-aware | 96% | 96% | 96% | 96% | 96% | 96% |
| ResNet-50 | flat → curved | 96% | 96% | 96% | 96% | 96% | 96% |
| CLIP-LP | curvature-aware | 100% | 98% | 98% | 98% | 98% | 98% |
| CLIP-LP | flat → curved | 100% | 100% | 98% | 98% | 98% | 98% |
| CLIP-ZS | curvature-aware | 100% | 100% | 100% | 100% | 100% | 100% |
| CLIP-ZS | flat → curved | 100% | 100% | 100% | 100% | 97% | 97% |

**Table 3: smallest patches, r_max = 3 px**

| Model | Condition | flat | 15° | 30° | 45° | 60° | 90° |
|---|---|---|---|---|---|---|---|
| ResNet-50 | curvature-aware | 66% | 66% | 66% | 66% | 66% | 66% |
| ResNet-50 | flat → curved | 66% | 66% | 64% | 62% | 64% | 64% |
| CLIP-LP | curvature-aware | 88% | 90% | 90% | 92% | 89% | **87%** |
| CLIP-LP | flat → curved | 88% | 82% | 78% | 77% | 77% | **68%** |
| CLIP-ZS | curvature-aware | 100% | 100% | 100% | 94% | 94% | 94% |
| CLIP-ZS | flat → curved | 100% | 98% | 97% | 94% | 90% | 88% |

**Table 4: radius sweep**

| Model | Condition | r ≤ 3 | r ≤ 5 | r ≤ 7 | r ≤ 15 |
|---|---|---|---|---|---|
| ResNet-50 | flat | 66% | 82% | 96% | 96% |
| ResNet-50 | curvature-aware 90° | 66% | 84% | 96% | 96% |
| ResNet-50 | flat → curved 90° | 64% | 82% | 96% | 96% |
| CLIP-LP | flat | 88% | 98% | 98% | 100% |
| CLIP-LP | curvature-aware 90° | 87% | 91% | 94% | 98% |
| CLIP-LP | flat → curved 90° | 68% | 85% | 83% | 98% |
| CLIP-ZS | flat | 100% | 98% | 100% | 100% |
| CLIP-ZS | curvature-aware 90° | 94% | 97% | 100% | 100% |
| CLIP-ZS | flat → curved 90° | 88% | 94% | 97% | 97% |

**Table 5: flat attack cost and size (mean over 50 images)**

| Model | r_max | ASR [95% CI] | queries | radius (px @32) | patch area | p_y after attack |
|---|---|---|---|---|---|---|
| ResNet-50 | 3 | 66% [52.2, 77.6] | 738 | 1.9 | 1.3% | 0.36 |
| ResNet-50 | 15 | 96% [86.5, 98.9] | 366 | 9.6 | 31.6% | 0.04 |
| CLIP-LP | 3 | 88% [75.8, 94.3] | 462 | 2.2 | 1.6% | 0.15 |
| CLIP-LP | 15 | 100% [92.7, 100] | 318 | 10.6 | 37.5% | 0.003 |
| CLIP-ZS | 3 | 100% [92.9, 100] | 318 | 2.5 | 1.9% | 0.05 |
| CLIP-ZS | 15 | 100% [92.9, 100] | 300 | 11.3 | 41.6% | 0.008 |

## 2. Methodological changes from Exp 1 to Exp 2

Exp 1 is archived unchanged in `results/exp1_initial/`, with its source snapshot and original
report (`README_exp1.md`). Exp 2 uses the same 50 images, seeds, PSO settings and radius caps,
with three changes:

* **A trained CLIP baseline.** Exp 1 compared a GTSRB-trained ResNet-50 with zero-shot CLIP. CLIP's
  low confidence (mean p_y 0.23) confounded "vision-language model vs. CNN" with "untrained vs.
  trained". Exp 2 adds CLIP-LP, trained on the same GTSRB split as ResNet-50, as the
  like-for-like comparison. Zero-shot CLIP is kept as a reference.
* **Border-streak fix and single-step radiometry.**
  - *Exp 1 renderer:* it warped an already-rendered image with `BORDER_REPLICATE`, which smeared
    the outermost pixel columns into side streaks at 60° and 90°. It also clipped the glow in
    flat space before shading.
  - *Exp 2 renderer* (`curved_warp.CurvedScene`): it warps reflectance and the fluorescent gain
    map with the surface, and shades ambient light and glow together by cos t with a single clip.
    It fills the area outside the projected sign with a **constant color**, the mean of the clean
    image's 1-px frame.
  - *Checks:* at 0° the Exp 2 renderer is bit-identical to the flat Eq. 6–7 render
    (unit-tested). A re-implementation of the Exp 1 renderer reproduces Exp 1's archived clean
    accuracies exactly.
* **Zero-shot CLIP is sensitive to the constant border.**
  - *Accuracy drop:* under the Exp 2 renderer, CLIP-ZS clean accuracy on the subset is 100 /
    **82 / 70 / 66 / 62** / 66% at 0 / 15 / 30 / 45 / 60 / 90°. With Exp 1's replicated border it
    was 100 / 100 / 94 / 82 / 74 / 62%.
  - *The fill:* it is usually dark (median brightness 0.29 on a 0–1 scale; 8 of 50 images below
    0.1).
  - *Likely cause:* zero-shot CLIP probably reads the uniform side bands as part of the scene. This
    is an inference: the border and the radiometry changed together and were not ablated
    separately.
  - *Trained models:* they barely react (ResNet-50 unchanged; CLIP-LP ≤ 4 pp).
  - *Effect on ASR:* Eq. 13 conditions on a correct untriggered input, so CLIP-ZS's curved ASRs
    rest on 31–41 of the 50 images.

![Exp 1 vs Exp 2 rendering](../results/exp2_refined/visuals/grid_render_exp1_vs_exp2.png)

## 3. Exp 3 diagnostic details

These tables come from `python -m src.exp3_diag`, which runs on the saved Exp 3 attacks with no
new search. Full output is in
[`results/exp3_scale/diagnostics/diagnostic_report.txt`](../results/exp3_scale/diagnostics/diagnostic_report.txt).
The report's own McNemar columns are printed in the order transfer-only, aware-only; the tables
below use aware-only : transfer-only, as in the README. All ASRs in this section are Eq. 13
(% of N).

**Sign-mask audit.** The §4.1 detector used the color masks on 86 images, Canny edges on 45, and
the central 80% fallback box on 69. Each patch's ink was compared with an approximate sign mask
derived from the GTSRB ROI box and class geometry (circle, octagon, triangle, inverted triangle,
diamond). Among successful r ≤ 3 patches, those with more than 50% of their ink outside that mask
are:

| Model | flat | aware 90° |
|---|---|---|
| ResNet-50 | 0 / 158 | 0 / 157 |
| CLIP ViT-B/32 LP | 14 / 189 | 5 / 157 |
| CLIP ViT-B/16 LP | 14 / 194 | 7 / 170 |

24 of the 28 affected images have a color or Canny mask rather than the fallback box. Per-patch
values are in `results/exp3_scale/diagnostics/patch_offsign.csv`.

**Subsets at r ≤ 5** (the r ≤ 3 rows are in the README). "Strict" means no fallback mask and no
r ≤ 3 flat or aware-90° patch of any model with more than 50% of its ink off-sign (N = 107).

| r ≤ 5, Eq. 13 ASR | N | flat | flat → 90° | aware 90° | aware-only : transfer-only | exact p |
|---|---|---|---|---|---|---|
| ViT-B/32 LP, all images | 200 | 98.0% | 69.5% | 79.5% | 20 : 0 | 1.9×10⁻⁶ |
| ViT-B/32 LP, no fallback | 131 | 96.9% | 64.9% | 78.6% | 18 : 0 | 7.6×10⁻⁶ |
| ViT-B/32 LP, strict | 107 | 97.2% | 72.0% | 80.4% | 9 : 0 | 3.9×10⁻³ |
| ViT-B/16 LP, all images | 200 | 99.0% | 73.0% | 88.0% | 30 : 0 | 1.9×10⁻⁹ |
| ViT-B/16 LP, no fallback | 131 | 99.2% | 66.4% | 84.7% | 24 : 0 | 1.2×10⁻⁷ |
| ViT-B/16 LP, strict | 107 | 99.1% | 68.2% | 84.1% | 17 : 0 | 1.5×10⁻⁵ |
| ResNet-50, all images | 200 | 89.5% | 88.5% | 88.5% | 1 : 1 | 1.0 |
| ResNet-50, no fallback | 131 | 85.5% | 84.7% | 84.7% | 1 : 1 | 1.0 |
| ResNet-50, strict | 107 | 91.6% | 91.6% | 91.6% | 1 : 1 | 1.0 |

**L = 100 clipping at l2 = 1.35.** Clipping was counted on all 4,800 saved Exp 3 patches (flat
and aware, both radius caps, all models):

| Clipping measure | Share of patches |
|---|---|
| At least one clipped ink pixel | 21.8% |
| More than half of the ink clipped | 15.6% |
| All of the ink clipped | 10.4% |

By model, more than half the ink is clipped in 20–23% of ResNet-50's patches, 11–13% of
ViT-B/32 LP's and 10–15% of ViT-B/16 LP's.

The l2 = 1.0 results are a re-evaluation of patches optimized at l2 = 1.35, without
re-optimization. They show how sensitive these fixed patches are to the gain, not how an attack
optimized at l2 = 1.0 would perform. At l2 = 1.35, re-rendering reproduces 1,798 of 1,800 logged
predictions; the 2 exceptions are ViT-B/32 flat → 90° renders.

**Wording in the tracked outputs.** `diagnostic_report.txt` and `grid_exp3_r5_overview.png` are
kept as generated. Two of their descriptive labels were later corrected in `src/exp3_diag.py`
without changing any computation. The report's note calls the l2 = 1.0 re-scoring "a lower
bound"; it is a fixed-patch sensitivity check, as described above. The report and the overview
figure's title describe the overview as one image per sign shape; it shows six images covering
five sign shapes, with the circle shape drawn twice.
