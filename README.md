# FIPatch on Curved Surfaces and Vision-Language Models

**Author:** Ahmad Zayed · [MIT License](LICENSE) · [How to cite](CITATION.cff)

## Summary

This repository is an independent, digital-domain reimplementation and extension of FIPatch, the
fluorescent-ink adversarial patch introduced by Yuan et al.,
[*The Fluorescent Veil: A Stealthy and Effective Physical Adversarial Patch Against Traffic Sign Recognition*](https://papers.nips.cc/paper_files/paper/2025/hash/8e608f20d2bc14ffe312635285e0125c-Abstract-Conference.html)
(NeurIPS 2025).

The paper attacks traffic sign classifiers (a CNN, Inception-v3, MobileNetV2, GoogLeNet,
ResNet-50/101, VGG-13/16) and detectors (YOLOv3, Faster R-CNN) in simulation and with physical
fluorescent ink under ultraviolet (UV) light. Its discussion (§7) identifies curved surfaces as a
future challenge for fluorescent attacks on object detection. This study examines a related
question in a controlled digital classification setting; it does not reproduce the physical
experiments, test detectors, or establish physical effectiveness. The attack is rebuilt from the
paper's text (§4, App. C) without the authors' code, and three questions are studied on GTSRB:

1. How does the black-box attack perform against linear probes on frozen CLIP vision-transformer
   (ViT) encoders, a vision-language model (VLM) family the paper did not test?
2. How does a patch perform when the sign is rendered on a curved surface, and does optimizing
   through the curvature help?
3. Do optimized patches transfer between models?

**Main result.** On 200 test images, both CLIP linear probes were sensitive to curvature in this
setup:
- Bending the sign to 90° lowered the conditional attack success rate (ASR) of a flat-optimized
  patch by 14–21 percentage points (pp) on the images each probe still classifies correctly.
- Optimizing on the curved rendering recovered most of that loss (+12 to +19 pp; exact McNemar,
  Holm-adjusted p ≤ 5.7×10⁻⁶).
- For ResNet-50 at 90°, the primary paired comparisons found no statistically significant
  difference between flat-to-curved transfer and curvature-aware optimization at either radius
  cap.

Curvature is modeled by a 2D cylinder-rendering proxy rather than physical optics, and the numbers
are not a replication of the paper's tables.

| Stage | Folder | Experimental contribution |
|---|---|---|
| **Exp 3 (main study)** | `results/exp3_scale/` | N = 200 class-balanced images, three trained models, paired exact tests, cross-model transfer with a random-patch control, diagnostics |
| Exp 2 | `results/exp2_refined/` | corrected curved renderer; zero-shot vs. trained CLIP vs. ResNet-50 on N = 50, five arcs, four radius caps ([details](docs/exp2_and_diagnostics.md)) |
| Exp 1 (archived) | `results/exp1_initial/` | first pass, kept with its exact source code and report |

## Models and data

| Model | Model configuration | GTSRB test accuracy |
|---|---|---|
| **ResNet-50** | ImageNet-initialized ResNet-50 (3×3 stride-1 stem, no max-pool) trained on GTSRB at 32×32 for 15 epochs | **98.25%** |
| **CLIP ViT-B/16 LP** | linear probe (LP): frozen CLIP ViT-B/16 image features + `nn.Linear(512, 43)`, AdamW, cosine schedule, 100 epochs | **89.33%** |
| **CLIP ViT-B/32 LP** | the same probe recipe on frozen CLIP ViT-B/32 features (`CLIP-LP` in Exp 2) | **87.43%** |
| CLIP ViT-B/32 zero-shot (ZS) | prompts "a photo of a {class name} traffic sign" (`CLIP-ZS` in Exp 2) | 26.83% |
| CLIP ViT-B/16 zero-shot | reference only, not attacked | 38.00% |

All data come from `torchvision.datasets.GTSRB`. The 26,640-image train split (smaller than the
official 39,209, so accuracies are not directly comparable with the paper's) is split 90/10 by
image with seed 0. Validation accuracy is logged but not used for checkpoint selection; it is
optimistic, because frames of one physical sign can fall on both sides of the split
([details](docs/methodology_and_files.md#limitations-of-the-evaluation-design)). The 12,630-image
test split is used only for evaluation and for drawing the attack subsets.

## Exp 3: main results (N = 200)

**Design.** 200 GTSRB test images (40 classes × 5), each classified correctly by all three trained
models when clean and flat. Radius caps r_max = 3 and 5 px (at 32×32), arcs 0°–90°, and a
black-box particle swarm optimization (PSO) search of ≤ 1,500 queries. Three attacks are compared:
**flat**, **flat → curved transfer** (the flat patch bent with the surface, not re-optimized) and
**curvature-aware** (every PSO query rendered on the cylinder).

**ASR and tests.** The paper's Eq. 13 divides successes by all N (`ASR_eq13`). The conditional ASR
(`ASR_cond`) divides them by the n images whose untriggered view is classified correctly: all 200
when flat, and at 90° n = 199 (ResNet-50), 166 (ViT-B/32 LP) and 183 (ViT-B/16 LP). Each paired
test uses the images eligible under both compared conditions. Tests are exact two-sided McNemar
tests, Holm-corrected across the six primary tests (transfer vs. curvature-aware at 90°); other
p-values are unadjusted. Brackets are Wilson 95% confidence intervals (CIs).

### Finding 1: curvature lowers flat-patch ASR on the CLIP probes, and curvature-aware optimization recovers most of it

| Model | r_max | flat | flat → curved 90° | curvature-aware 90° | aware-only : transfer-only | exact p (Holm) |
|---|---|---|---|---|---|---|
| ResNet-50 | 3 | 79.0% [72.8, 84.1] | 78.4% [72.2, 83.5] | 78.9% [72.7, 84.0] | 4 : 3 | 1.0 (1.0) |
| ResNet-50 | 5 | 89.5% [84.5, 93.0] | 88.9% [83.8, 92.6] | 88.9% [83.8, 92.6] | 1 : 1 | 1.0 (1.0) |
| CLIP ViT-B/32 LP | 3 | 94.5% [90.4, 96.9] | **75.9%** [68.9, 81.8] | **94.6%** [90.0, 97.1] | 31 : 0 | **9.3×10⁻¹⁰** (5.6×10⁻⁹) |
| CLIP ViT-B/32 LP | 5 | 98.0% [95.0, 99.2] | 83.7% [77.4, 88.6] | 95.8% [91.6, 97.9] | 20 : 0 | **1.9×10⁻⁶** (5.7×10⁻⁶) |
| CLIP ViT-B/16 LP | 3 | 97.0% [93.6, 98.6] | **76.0%** [69.3, 81.6] | **92.9%** [88.2, 95.8] | 31 : 0 | **9.3×10⁻¹⁰** (5.6×10⁻⁹) |
| CLIP ViT-B/16 LP | 5 | 99.0% [96.4, 99.7] | 79.8% [73.4, 85.0] | 96.2% [92.3, 98.1] | 30 : 0 | **1.9×10⁻⁹** (7.5×10⁻⁹) |

*Conditional ASR; exact k/n in `stats_summary.txt`.* For both CLIP probes the transfer loss grows
with arc (ViT-B/32, r ≤ 3: 94.5 → 85.9 → 80.3 → 75.9% at 0/30/60/90°), and the aware attack wins
every discordant pair. For ResNet-50 the attacks agree within 1 pp.

![Conditional ASR versus cylinder arc, per model and radius cap](results/exp3_scale/visuals/fig_asr_ci.png)

**Figure 1.** Conditional ASR vs. cylinder arc with Wilson 95% CIs. "N = 200" in the figure title
is the subset size; curved points use each model's eligible images (166–200).

![Paired gain of curvature-aware over transferred patches at 90°](results/exp3_scale/visuals/fig_paired_mcnemar.png)

**Figure 2.** Transfer vs. curvature-aware attacks at 90°: paired bootstrap 95% CI of the gain,
discordant images and unadjusted exact McNemar p-values.

![Six selected signs with clean, flat, transferred and curvature-aware patches](results/exp3_scale/visuals/grid_exp3_r3_clip_b32.png)

**Figure 3.** Six *selected* r ≤ 3 cases where the ViT-B/32 probe's flat patch succeeds, fails after
transfer to 90°, and succeeds when curvature-aware, with ResNet-50's own patches (non-fallback
masks, ≤ 10% of ink off-sign). Unselected examples:
[`grid_exp3_r5_overview.png`](results/exp3_scale/visuals/grid_exp3_r5_overview.png) (six
seeded-random images, five sign shapes, r ≤ 5).

### Finding 2: ViT-B/32 vs. ViT-B/16 probes

- **Flat attacks.** No significant difference: 94.5% vs. 97.0% at r ≤ 3 (paired McNemar
  p = 0.18), 98.0% vs. 99.0% at r ≤ 5 (p = 0.69).
- **Curved clean accuracy.** B/16 keeps more clean accuracy at 90° (91.5% vs. 83.0%; ResNet-50:
  99.5%). Its Eq. 13 ASR at 90° is higher (aware, r ≤ 5: 88.0% vs. 79.5%, p = 0.006), but its
  conditional ASR is close to B/32's (96.2% vs. 95.8%), so the Eq. 13 gap tracks the
  clean-accuracy gap (91.5% × 96.2% ≈ 88.0%; 83.0% × 95.8% ≈ 79.5%).
- **Shared curvature sensitivity.** Both probes show it, which suggests it is not explained by
  ViT-B/32's coarser 32-px patch grid alone. No test compares the effect size between probes.

### Finding 3: cross-model transferability

Cross-model evaluation was performed on the saved flat (0°) and curvature-aware 90° patches at
both radius caps, without additional optimization (the flat → curved condition was not included).
A rate is the share of the target's correct clean views that the patch flips. The control scores
5 random patches per image (radius at the cap, other parameters within the PSO bounds).

| r ≤ 3, flat (source → target) | ResNet-50 | ViT-B/32 LP | ViT-B/16 LP |
|---|---|---|---|
| ResNet-50 | **79.0%** | 49.0% | 39.0% |
| CLIP ViT-B/32 LP | 21.0% | **94.5%** | 46.0% |
| CLIP ViT-B/16 LP | 21.5% | 51.0% | **97.0%** |
| *random patch (control)* | *2.8%* | *24.2%* | *19.0%* |

- **Above the control.** Cross-model rates are 2.0–9.7× the random-patch rate at r ≤ 3 and
  1.9–4.1× at r ≤ 5 (flat and 90° patches).
- **Sensitivity to random perturbations.** At r ≤ 3, random patches flip 19–24% of the CLIP
  probes' views and 3% of ResNet-50's (r ≤ 5: 28–34% vs. 11%).
- **Asymmetry.** At r ≤ 3, ResNet-50 patches fool the probes on 39–53% of images and CLIP patches
  fool ResNet-50 on 18–29% (r ≤ 5: 55–65% vs. 41–45%). No test was run on this asymmetry.

Full rates and CIs: `transfer_matrix.csv`.

![Cross-model transfer-rate heatmaps with a random-patch control row](results/exp3_scale/visuals/fig_transfer_heatmap.png)

**Figure 4.** Source × target transfer rates for flat and curvature-aware 90° patches, with the
random-patch control. Cell n counts target-correct clean views (image × draw pairs for the control).

### Diagnostic checks: on-sign masking and fluorescence gain

Two checks on the saved attacks, without new searches
([report](results/exp3_scale/diagnostics/diagnostic_report.txt),
[details](docs/exp2_and_diagnostics.md#3-exp-3-diagnostic-details)). ASRs here are Eq. 13 (% of N).

**On-sign masking.** The §4.1 sign detector fell back to a central box on 69 of 200 images, and its
color and Canny masks can include background. Against an approximate sign mask from the GTSRB
region-of-interest box and class geometry, more than half of the ink lies off the sign in 0 of
ResNet-50's successful flat r ≤ 3 patches and in 14 for each CLIP probe. On a strict subset of 107
images (no fallback, no mostly-off-sign patch), the aware-over-transfer difference remains
significant for both probes.

| r ≤ 3, Eq. 13 ASR | N | flat | flat → 90° | aware 90° | aware-only : transfer-only | exact p |
|---|---|---|---|---|---|---|
| ViT-B/32 LP, all images | 200 | 94.5% | 63.0% | 78.5% | 31 : 0 | 9.3×10⁻¹⁰ |
| ViT-B/32 LP, strict | 107 | 93.5% | 67.3% | 80.4% | **14 : 0** | **1.2×10⁻⁴** |
| ViT-B/16 LP, all images | 200 | 97.0% | 69.5% | 85.0% | 31 : 0 | 9.3×10⁻¹⁰ |
| ViT-B/16 LP, strict | 107 | 95.3% | 65.4% | 82.2% | **18 : 0** | **7.6×10⁻⁶** |
| ResNet-50, all images | 200 | 79.0% | 78.0% | 78.5% | 4 : 3 | 1.0 |
| ResNet-50, strict | 107 | 77.6% | 78.5% | 77.6% | **2 : 3** | **1.0** |

**Fluorescence gain l2.** The paper gives no value for the Eq. 6 gain; l2 = 1.35 here saturates L
at 100 on more than half of the ink in 15.6% of the 4,800 Exp 3 patches. In a fixed-patch
sensitivity check (no re-optimization, so not an estimate for attacks optimized at l2 = 1.0), the
saved r ≤ 3 patches were re-scored at l2 = 1.0. Every ASR drops (ResNet-50 most: flat 79.0 →
59.0%), but the aware-over-transfer gap remains for both probes (ViT-B/32: +15.5 → +8.5 pp;
ViT-B/16: +15.5 → +10.5 pp) and stays near zero for ResNet-50 (+0.5 pp); no test was run.

## Interpretation

In this pipeline, clean accuracy and conditional ASR measure different things. Curvature lowers the
CLIP probes' clean accuracy, which shrinks the set of images an attack can be scored on, while their
conditional ASR under curvature-aware optimization stays close to the flat level. Model comparisons
can therefore change with the ASR definition and with which images are eligible. Because the models
differ in several factors at once and curvature is simulated digitally, the results do not identify
an architectural cause or predict physical performance.

## Limitations and confounders

- **Proxy rendering.** Curvature is a 2D image warp with Lambert shading, without UV excitation,
  specular reflection, camera noise or Expectation over Transformation (EOT). Results describe
  classifier responses to this rendering, not printed ink on real signs.
- **Not an architecture-only comparison.** ResNet-50 and the CLIP probes differ in architecture,
  pretraining data, training regime, input resolution (32×32 vs. 224×224) and patch resampling.
  The two probes share data, seeds and probe recipe, but their pretrained backbones differ in more
  than patch size (32 vs. 16 px).
- **Statistics and sampling.** Tests are per model, with no model × condition interaction test,
  so the models' effects are not formally compared, and non-significance is not evidence of
  absence. Intervals are about ±2–7 pp; the subset excludes images any trained model
  misclassifies; one training run per model and one PSO seed per image.
- **Assumed parameters.** Mask leakage and l2 = 1.35 are quantified above; other parameters the
  paper leaves unspecified are listed in [`docs/methodology_and_files.md`](docs/methodology_and_files.md).

## Reproduce

```
python -m venv .venv
.venv\Scripts\activate                 # Windows; Linux: source .venv/bin/activate
pip install -r requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu124
python -c "import torchvision; [torchvision.datasets.GTSRB('data', split=s, download=True) for s in ('train','test')]"
python -m src.selftest                 # 32 model-free checks
python -m src.models --train           # ResNet-50, ~10 min
python -m src.models --train-probe     # ViT-B/32 probe, ~5 min
python -m src.models --train-probe-b16 # ViT-B/16 probe, ~9 min
python -m src.exp3_scale               # Exp 3 attacks and statistics, ~90 min (resumable)
python -m src.exp3_scale --random-control
python -m src.exp3_plots               # Exp 3 figures
python -m src.exp3_diag                # mask and l2 diagnostics, example grids, ~1 min
python -m src.run_experiments --mode full && python -m src.validity && python -m src.plots   # Exp 2
```

The run configurations record PyTorch 2.6.0+cu124 (CUDA 12.4), and `requirements.lock.txt` pins
the Python package versions; the code requires a CUDA GPU. The archived Exp 1 report lists an NVIDIA RTX
4070 Laptop GPU (8 GB) and Python 3.12. No run log records the hardware, so the timings above are
approximate. Other platforms are untested; macOS would need a different PyTorch build. Seeds are fixed; other hardware may differ
slightly on borderline predictions. Weights, data and the paper are not included; see
[reproducibility levels](docs/methodology_and_files.md#reproducibility) for what the tracked files
support, plus methodology and file listings.

## Academic use and tooling note

This repository is an independent robustness evaluation on a public benchmark, for academic
research only. AI coding assistants helped implement scripts, produce figures, check reported
results, and edit the documentation.
