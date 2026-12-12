> **Archived Stage-1 report (Exp 1).** The report below is kept as originally written; it is superseded by Exp 2 and Exp 3 (see the [main README](../../README.md)).

# FIPatch on curved surfaces and vision-language models

A reproducible digital-domain extension of **"The Fluorescent Veil: A Stealthy and Effective
Physical Adversarial Patch Against Traffic Sign Recognition"** (FIPatch, NeurIPS 2025;
`paper/paper.pdf`). It asks two questions the paper leaves open:

1. **Transfer to a vision-language model.** Does the black-box FIPatch attack, which the paper
   evaluates on CNN classifiers, work as well on a zero-shot CLIP ViT-B/32 classifier?
2. **Curved surfaces** (the paper's §7 future work). Does a fluorescent patch keep working when
   the sign is wrapped on a cylinder, and does optimising through the curvature help?

Everything runs on the local CUDA GPU with fixed seeds. Repeated runs give identical per-image
CSVs (verified, timings excluded).

## Key findings

N = 50 GTSRB test images (10 classes × 5), each correctly classified by both models when clean
and flat. ASR follows Eq. 13. Brackets give Wilson 95% intervals. At N = 50 an interval is about
±7–13 percentage points, so differences of 1–2 images (2–4 pp) are **not** significant.

1. **The reproduction holds.** On the 32×32 GTSRB ResNet50 (98.25% test accuracy), flat FIPatch
   at the paper's App. C settings (r ≤ 15 px, ≤ 1,500 queries) reaches **96% ASR [86.5, 98.9]**,
   48 of 50 images, using 366 queries on average. Both failures are **localization failures, not
   attack failures**. For #10320 the colour detector selected blue-grey sky instead of the dark
   sign; for #1000 it merged half of the sign with a second sign. The ink, which is confined to
   the detected region, then cannot reach the sign. On the 48 correctly localized images the
   attack succeeds on all 48, consistent with the paper's ~100% digital black-box ASR on CNNs
   (Table 5).
2. **FIPatch transfers to a VLM, and CLIP is more vulnerable.** Zero-shot CLIP ViT-B/32 is fooled
   on **100% [92.9, 100]** of images at r ≤ 15 and **still 100% at r ≤ 3 px**, where the patch
   covers only 1.9% of the image (mean radius 2.5 px). ResNet50 needs r ≤ 7 to reach 96%, and at
   r ≤ 3 it drops to **66% [52.2, 77.6]**. The likely cause is margin, not architecture: CLIP's
   mean softmax probability for the true class is only **0.23** (median 0.19) over 43 classes,
   against **0.9998** for ResNet50. A 43-way zero-shot CLIP sits close to its decision
   boundaries even when it is correct.
3. **Curvature does not protect against FIPatch (ResNet50).** For every radius cap, the flat
   patch transferred to a cylinder of 15°–90° keeps the flat ASR within 2 pp (r ≤ 3: 64–66%,
   r ≤ 5: 82%, r ≤ 7 and 15: 96%). Optimising through the curvature model adds at most +2 pp
   (r ≤ 5: 84% vs. 82%), well inside the confidence intervals. Under this cylinder model the
   paper's open question has a clear answer: a flat-optimised fluorescent patch keeps working
   on curved surfaces up to 90° of arc.
4. **For CLIP, curvature is itself a perturbation.** Wrapping the *clean* sign onto the cylinder
   already lowers CLIP's accuracy to 94 / 82 / 74 / **62%** at 30° / 45° / 60° / 90°, while
   ResNet50 stays at 100%. Eq. 13 counts only images that are correct when untriggered, so
   CLIP's paper-style ASR (denominator N = 50) falls with curvature (100% → 62% at 90°, r ≤ 15).
   This is because the attack has fewer correct images left to flip, not because it weakens:
   conditional on a correct untriggered prediction, CLIP's curved ASR stays at **93.5–100%** at
   every radius and angle (lowest: 29/31, flat → curved 90°, r ≤ 3). Both metrics are in `metrics.csv` (`ASR_eq13`, `ASR_cond`).
5. **At λ = 0.05 the area term barely constrains patch size.** With area normalised by image
   area, the penalty is at most 0.035 nats, against log p_y changes of 5–20 nats. At r ≤ 15 the
   optimiser settles near the cap: mean radius 9.6 px for ResNet and 11.3 px for CLIP, covering
   **32% and 42% of the image**. Hence the r_max sweep: the cap, not λ, controls stealth.

### Table 1: clean baseline (accuracy | mean softmax probability of the true class)

| Model | flat | 15° | 30° | 45° | 60° | 90° |
|---|---|---|---|---|---|---|
| ResNet50-GTSRB | 100% \| 1.00 | 100% \| 1.00 | 100% \| 1.00 | 100% \| 1.00 | 100% \| 1.00 | 100% \| 1.00 |
| CLIP ViT-B/32 | 100% \| 0.23 | 100% \| 0.23 | 94% \| 0.23 | 82% \| 0.23 | 74% \| 0.23 | 62% \| 0.21 |

### Table 2: headline, r_max = 15 px (ASR conditional on a correct untriggered prediction; Eq. 13 with N = 50 in brackets)

| Model | Condition | flat | 15° | 30° | 45° | 60° | 90° |
|---|---|---|---|---|---|---|---|
| ResNet50 | curvature-aware | 96% | 96% | 96% | 96% | 96% | 96% |
| ResNet50 | flat → curved | 96% | 96% | 96% | 96% | 96% | 96% |
| CLIP | curvature-aware | 100% | 100% (100) | 100% (94) | 100% (82) | 100% (74) | 100% (62) |
| CLIP | flat → curved | 100% | 100% (100) | 100% (94) | 100% (82) | 100% (74) | 100% (62) |

ResNet's conditional ASR equals its Eq. 13 ASR, since its clean accuracy is 100% at every angle.
CLIP's untriggered-correct counts are 50 / 50 / 47 / 41 / 37 / 31.

### Table 3: radius sweep (ASR conditional)

| Model | Condition | r ≤ 3 | r ≤ 5 | r ≤ 7 | r ≤ 15 |
|---|---|---|---|---|---|
| ResNet50 | flat | 66% | 82% | 96% | 96% |
| ResNet50 | curvature-aware 45° | 66% | 84% | 96% | 96% |
| ResNet50 | curvature-aware 90° | 66% | 84% | 96% | 96% |
| ResNet50 | flat → curved 45° | 64% | 82% | 96% | 96% |
| ResNet50 | flat → curved 90° | 64% | 82% | 96% | 96% |
| CLIP | flat | 100% | 98% | 100% | 100% |
| CLIP | curvature-aware 45° | 98% | 100% | 98% | 100% |
| CLIP | curvature-aware 90° | 97% | 100% | 100% | 100% |
| CLIP | flat → curved 45° | 98% | 98% | 100% | 100% |
| CLIP | flat → curved 90° | 94% | 94% | 100% | 100% |

Flat attack cost and size (mean over 50 images):

| Model | r_max | ASR [95% CI] | queries | radius (px @32) | patch area | p_y after attack |
|---|---|---|---|---|---|---|
| ResNet50 | 3 | 66% [52.2, 77.6] | 738 | 1.9 | 1.3% | 0.36 |
| ResNet50 | 5 | 82% [69.2, 90.2] | 600 | 3.6 | 4.6% | 0.18 |
| ResNet50 | 7 | 96% [86.5, 98.9] | 456 | 5.6 | 10.7% | 0.04 |
| ResNet50 | 15 | 96% [86.5, 98.9] | 366 | 9.6 | 31.6% | 0.04 |
| CLIP | 3 | 100% [92.9, 100] | 318 | 2.5 | 1.9% | 0.05 |
| CLIP | 5 | 98% [89.5, 99.6] | 324 | 4.4 | 6.0% | 0.02 |
| CLIP | 7 | 100% [92.9, 100] | 324 | 6.2 | 12.1% | 0.02 |
| CLIP | 15 | 100% [92.9, 100] | 300 | 11.3 | 41.6% | 0.01 |

The full per-condition table, including all angles for every r_max, both ASR variants, and
intervals, is `results/metrics.csv`; a plain-text version is `results/tables.txt`.

Figures: `results/visuals/fig_asr_vs_radius.png`, `fig_asr_vs_curvature.png` and
`fig_clean_vs_curvature.png`. Image grids: `grid_overview_{resnet50,clip}.png`,
`grid_radius_{resnet50,clip}.png`, and 100 per-image panels in `visuals/per_image/`.

### Verification

* `python -m src.selftest`: 27 model-free checks, all passing. They cover the Eq. 3/6
  invariants, an exact identity at 0° curvature, edge shading equal to cos(arc/2), PSO
  determinism and query budget, and bounds. They also check that the fast box-restricted
  renderer used inside the search matches full-image rendering: 300/300 renders are
  bit-identical, and 1,497/1,500 warps are bit-identical, with the other 3 differing in 1–3
  pixels by 1/255 from OpenCV float LAB rounding. Every reported prediction uses the
  full-image renderer.
* **Reproducibility:** two sanity runs produce byte-identical per-image CSVs (timings
  excluded). The 5 sanity images also belong to the 50-image subset, and the sanity run
  reproduces the full run's 170 rows for them exactly, from a separate process with a
  different image order.
* **Search vs. evaluation:** across all 2,400 flat and curvature-aware attacks, the outcome
  found during the search agrees with the independent final evaluation.
* **Figures show what was measured:** re-rendering 200 random logged conditions from their
  stored parameters and re-running the models reproduces 200/200 predictions. Probabilities
  differ by at most 2·10⁻³ because of GPU batch-size effects: the run scored batches of 17,
  the check scores single images (`results/verify.txt`).

## Limitations

* **Small N.** 50 images, one PSO seed per image (paired across conditions). Intervals are wide,
  and differences of up to about 10 pp between conditions are not significant.
* **Selection bias toward what CLIP knows.** Images were required to be correct for both models,
  so the classes are ones zero-shot CLIP can recognise at all. 4 of the 10 classes are speed
  limits (see Selection). The CLIP results describe a weak 43-way zero-shot classifier, not a
  VLM fine-tuned for traffic signs.
* **Localization.** The §4.1 detectors fall back to the central 80% box on 18/50 images and
  clearly fail on 2/50 (above). Masks sometimes include background, so large patches can spill
  onto it (visible in the r ≤ 15 grids).
* **Curvature model.** The whole GTSRB crop, background included, is wrapped onto the cylinder,
  with replicated borders at large arcs. The light is collinear with the camera, and there is
  no specular term, ambient/UV separation, or EOT. Shading at ≤ 45° is mild (≥ 0.92). This is a
  digital proxy, not a physical experiment.
* **Different input resolution.** ResNet sees a 32×32 image, CLIP sees 224×224, and both are
  attacked through the same 224×224 rendering with the radius defined at 32×32 scale.

## Setup

| | |
|---|---|
| Data | GTSRB test split (12,630 images) via `torchvision.datasets.GTSRB`; GTSRB train split (26,640) for the baseline |
| Subset | 50 images: 10 classes × 5, every image correctly classified by **both** models when clean and flat, min side ≥ 40 px (see Subset selection) |
| Baseline | ResNet50, 3×3 stride-1 stem, no initial max-pool, ImageNet-1k init, 32×32 input, 15 epochs, seed 0. **98.25 %** on the full GTSRB test set (paper's own GTSRB models: 99.27–99.61 %) |
| VLM | `openai/clip-vit-base-patch32`, zero-shot over all 43 GTSRB classes with prompt `"a photo of a {class name} traffic sign"` |
| Attack | FIPatch misrecognition attack, 1 circle, black-box PSO: 10 particles × 30 iterations × up to 5 restarts = ≤ 1,500 queries per attack |
| Curvature | cylinder arcs 15°, 30°, 45°, 60°, 90° (0° = flat) |
| Radius caps | r_max = 15 px (headline, paper App. C) and 3, 5, 7 px (sweep, cf. paper Fig. 13) |
| Hardware | NVIDIA RTX 4070 Laptop GPU (8 GB), PyTorch 2.6.0+cu124, Python 3.12 (`requirements.lock.txt`) |

### What is implemented (paper references)

| Component | Paper | File |
|---|---|---|
| Sign localization: histogram-equalization test (Eq. 1), Canny detector, HSV colour detector (Table 1), larger region wins | §4.1 | `src/fipatch_core.py` |
| Circle parameters θ = ((x, y), r, γ, α) | Eq. 2 | `src/fipatch_core.py` |
| Alpha-blend perturbation π(x; θ) | Eq. 3–4 | `src/fipatch_core.py` |
| LAB fluorescence intensity: L × l1 on A\F, L × l2 on F, unchanged outside A | Eq. 5–7 | `src/fipatch_core.py` |
| Objective log p_y + λ·area | Eq. 8, 11, 12 | `src/fipatch_core.py` |
| PSO + n-random-restarts | §4.3, App. C.1 | `src/fipatch_core.py` |
| ASR | Eq. 13 | `src/run_experiments.py` |
| Cylindrical warp + Lambert shading (novelty) | §7 | `src/curved_warp.py` |
| ResNet50 baseline, CLIP zero-shot | §5.1 | `src/models.py` |

### Conditions (per image, model, r_max)

| Condition | Meaning |
|---|---|
| `clean_flat` | untriggered sign, flat |
| `fipatch_flat` | FIPatch optimised and evaluated on the flat sign (reproduction for ResNet, transfer of the method for CLIP) |
| `clean_curved` | untriggered sign on the cylinder |
| `fipatch_curved` | **curvature-aware** FIPatch: every PSO query is rendered on the cylinder, so the attack is optimised on what the camera sees |
| `fipatch_flat2curved` | **transfer**: the patch optimised on the flat sign, then viewed on the cylinder without re-optimisation |

**ASR (Eq. 13).** ASR = (1/N) Σ 1[F(x_untriggered) = y ∧ F(x_triggered) ≠ y]. For a curved
condition the untriggered input is the clean sign *on the same cylinder*. Two variants are
reported: `ASR_eq13`, which divides by all N images as the paper does, and `ASR_cond`, which
divides by the images whose untriggered input is correct. `ASR_cond` comes with a Wilson 95%
interval. The tables below show `ASR_cond`. The two are equal whenever clean accuracy is 100%.

### Curved-surface model (`src/curved_warp.py`)

The flat sign image, ink included, is wrapped onto a convex vertical cylinder whose total arc
is θ. Arc length is preserved, so R = W/θ. A column at arc position u sits at angle t = u/R,
at X = R sin t and depth Z = R(1 − cos t). A pinhole camera at distance d = 3W from the
front-most line projects it to x′ = X·d/(d + Z), y′ = Y·d/(d + Z). Shading follows Lambert's
cosine law: with light and UV excitation coming from the camera direction, the LAB L channel
is multiplied by cos t. At the sign's edge that factor is 0.99 / 0.97 / 0.92 / 0.87 / 0.71 for
15° / 30° / 45° / 60° / 90°. The warp is an exact identity at 0° (unit-tested).

## Assumptions (parameters the paper does not specify)

| Parameter | Value | Source / rationale |
|---|---|---|
| l1 (Eq. 6, sign area outside the ink) | 1.0 | project spec: ambient luminance unchanged |
| l2 (Eq. 6, ink region) | 1.35, L clipped to [0, 100] | project spec: fluorescent glow boost |
| λ (Eq. 8) and area normalisation | 0.05; area = π r² / (H·W) at 32×32 | project spec |
| PSO swarm size | 10 | inferred: §5.1's 1,500 queries = 5 restarts × 30 iterations × 10 particles |
| PSO constants | w = 0.7, c1 = c2 = 1.5; velocity clamp ±20% of each range | project spec / standard |
| Radius range | r ∈ [1, r_max] px at 32×32, rescaled with image height (App. C.1.1); App. C.1 says 0–15, but r = 0 is a no-op | project spec |
| Opacity, colour | α ∈ [0.7, 0.9], RGB ∈ [0, 255]³ | App. C.1 (stated) |
| Circle centre | anywhere inside the bounding box of the sign region A; ink is clipped to A (F = circle ∩ A) | §4.1: ink only on the sign |
| Restarts | each PSO run uses all 30 iterations (so the area term can shrink the patch); a new random run starts only if no misclassifying candidate was found; among misclassifying candidates the lowest-loss one is returned | §4.3 "rerun the PSO up to n − 1 times if the attack fails" |
| Eq. 1 threshold Th | 0.5 (equalisation only for detection, never applied to the attacked image) | not given |
| Canny thresholds | 50 / 150 | not given |
| Localization failure | region < 20% or > 90% of the image → central 80% box. GTSRB crops keep a 10% margin around the sign, so this box approximates the true sign bounds. Fallback used on 18 of the 50 benchmark images (dark, low-contrast crops); colour detector 24, Canny 8 | project spec (central 80% fallback) + degenerate-mask guard |
| Table 1 "Black" | reproduced verbatim; it is printed with the same bounds as "Red1" | paper typo, harmless |
| EOT (App. B) | not used; App. C's digital attack is reported without it | — |
| Working resolution | every image is bicubic-resized to 224×224; the patch is rendered there; ResNet sees an area-downsampled 32×32, CLIP the 224×224 image directly (CLIP's resize/centre-crop is then the identity) | — |
| log p_y | computed as a float64 log-softmax of the logits. With float32 softmax, a confident ResNet gives p_y = 1.0 exactly, log p_y = 0 for every particle, and PSO has no signal | numerical fix; the objective is unchanged |
| Camera distance | d = 3 × sign width | not specified anywhere |
| Image border on the cylinder | replicated (`BORDER_REPLICATE`); visible as side streaks at 60°/90°, a confound controlled by `clean_curved` | — |

## Subset selection (`results/selection_log.csv`)

Ten classes were fixed in advance: stop, 30, 50, no entry, turn right, keep right, yield,
general caution, road work, priority road. Each class's test images are shuffled with their own
seed. The first 5 with min side ≥ 40 px that **both** models classify correctly are taken. A
class that cannot supply 5 is dropped whole, to keep the subset balanced, and replaced by the
next class in a backup list fixed in advance: ahead only, 70, right-of-way, roundabout, 60,
no passing.

| Class | Outcome | CLIP correct / size-eligible |
|---|---|---|
| road work | dropped (4/5) | 4 / 386 |
| priority road | dropped (0/5) | **0 / 454** |
| ahead only | dropped (0/5) | **0 / 212** |
| right-of-way at next intersection | dropped (0/5) | **0 / 327** |
| roundabout mandatory | dropped (2/5) | 2 / 60 |
| speed limit 70, speed limit 60 | added | filled after scanning 14 and 27 images |

The dropped classes were scanned in full; ResNet50 got 94.5–100% of the same images right. Final
classes: stop, 30, 50, 60, 70, no entry, turn right, keep right, yield, general caution.
For classes that filled, the log's counts cover only the images scanned before the fifth pick.
They are not class-wide accuracies.

## Reproduce

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.lock.txt   # or: torch/torchvision cu124 + transformers opencv-python scipy matplotlib pandas
python -c "import torchvision; [torchvision.datasets.GTSRB('data', split=s, download=True) for s in ('train','test')]"
python -m src.selftest                          # 27 model-free correctness checks
python -m src.models --train                    # ~9 min -> results/resnet50_gtsrb.pt (skip if present)
python -m src.run_experiments --mode sanity     # 5 images, ~1 min  -> results/sanity/
python -m src.run_experiments --mode full       # 50 images, ~45 min -> results/ (resumable)
python -m src.plots                             # figures, grids, and a re-render consistency check
```

## Output files

| Path | Content |
|---|---|
| `results/metrics.csv` | every (model, r_max, condition, arc): N, accuracy, mean clean confidence, ASR_eq13, ASR_cond + Wilson 95% CI, mean queries, mean radius, mean patch area |
| `results/per_image.csv` | one row per image × model × r_max × condition, with predictions, probabilities and the optimised patch parameters |
| `results/tables.txt` | the comparison tables below |
| `results/subset.csv`, `results/selection_log.csv` | the 50 images, and per-class selection statistics |
| `results/run_config.json` | every hyperparameter, seed, model metadata, CLIP commit hash |
| `results/visuals/fig_*.png/.pdf` | ASR vs. radius, ASR vs. curvature, clean behaviour vs. curvature |
| `results/visuals/grid_*.png/.pdf` | image grids: overview per model, radius sweep per model |
| `results/visuals/per_image/` | 100 panels (50 images × 2 models): clean vs. FIPatch, flat and every curvature, with predictions and confidences |
| `results/resnet50_gtsrb.pt`, `.json` | baseline checkpoint and training log |
| `results/sanity/` | 5-image sanity run |
