# Methodology, verification and output files

Supplementary material for the [main README](../README.md).

**Abbreviations.**
- **ASR:** attack success rate.
- **CI:** confidence interval.
- **PSO:** particle swarm optimization.
- **LP:** linear probe.
- **ZS:** zero-shot.
- **EOT:** Expectation over Transformation.
- **BSDF:** bidirectional scattering distribution function.

## Setup

| Item | Setting |
|---|---|
| Data | GTSRB via `torchvision.datasets.GTSRB`. Train split: 26,640 images, split 90/10 into training and validation by image with seed 0. Test split: 12,630 images. The official 39,209-image training set is not used. |
| Exp 3 subset | 200 test images: 40 classes × 5 (seeded class order), min side ≥ 40 px, correct for all three trained models when clean and flat (`results/exp3_scale/subset.csv`, `selection_log.csv`) |
| Exp 1/2 subset | 50 test images: 10 classes × 5, min side ≥ 40 px, correct for ResNet-50 and CLIP-ZS when clean and flat (`results/exp1_initial/selection_log.csv`) |
| Attack | FIPatch misrecognition attack with one circle, black-box PSO: 10 particles × 30 iterations × up to 5 restarts = ≤ 1,500 queries |
| Curvature | Exp 3: arcs 30°, 60°, 90°; Exp 2: 15°, 30°, 45°, 60°, 90° (0° = flat); camera at 3× sign width; Lambert shading cos t |
| Radius caps | Exp 3: r_max = 3, 5 px; Exp 2: 3, 5, 7 px and 15 px (the paper's App. C setting); radii are in pixels at 32×32 |
| Statistics | Wilson and percentile-bootstrap 95% CIs (10,000 image resamples), exact two-sided McNemar tests, Holm correction over the six primary Exp 3 tests |
| Hardware and software | PyTorch 2.6.0+cu124 (CUDA 12.4), recorded in each `run_config.json`; full package list in `requirements.lock.txt`; a CUDA GPU is required (`src/repro.py`); fixed seeds. The archived Exp 1 report lists an NVIDIA RTX 4070 Laptop GPU (8 GB) and Python 3.12; no run log records the hardware or operating system. |

### Conditions (per image, model and r_max)

| Condition | Meaning |
|---|---|
| `clean_flat` | untriggered sign, flat |
| `clean_curved` | untriggered sign on the cylinder |
| `fipatch_flat` | FIPatch optimized and evaluated on the flat sign |
| `fipatch_curved` | **curvature-aware**: every PSO query is rendered on the cylinder |
| `fipatch_flat2curved` | **transfer**: the flat-optimized patch, bent with the surface, without re-optimization |

Each curvature-aware search is an independent PSO run from scratch on the curved view. Flat and
curved searches of one image share a random seed, so they start from the same initial swarm
(common random numbers for the paired design), then optimize different objectives.

### What is implemented

| Component | Paper | File |
|---|---|---|
| Sign localization (Eq. 1 contrast test, Canny, HSV detectors of Table 1) | §4.1 | `src/fipatch_core.py` |
| Circle parameters, alpha blend, LAB fluorescence gains l1/l2 | Eq. 2–7 | `src/fipatch_core.py` |
| Objective log p_y + λ·area; PSO with restarts | Eq. 8, 11, 12; §4.3, App. C.1 | `src/fipatch_core.py` |
| ASR (Eq. 13 and its conditional variant) | Eq. 13 | `src/run_experiments.py`, `src/exp3_scale.py` |
| Cylinder scene renderer (extension motivated by §7, not part of the paper) | — | `src/curved_warp.py` |
| ResNet-50, CLIP linear probes (ViT-B/32, ViT-B/16), CLIP zero-shot | §5.1 | `src/models.py` |
| Exp 3 runner, statistics, figures, diagnostics | — | `src/exp3_scale.py`, `src/exp3_plots.py`, `src/exp3_diag.py` |
| Exp 2 runner, clean validity check, figures | — | `src/run_experiments.py`, `src/validity.py`, `src/plots.py` |

### Parameters the paper does not specify

| Parameter | Value used |
|---|---|
| Fluorescence gains (Eq. 6) | l1 = 1.0, l2 = 1.35 |
| Area weight (Eq. 8, 12) | λ = 0.05, with the area normalized by the image area |
| PSO coefficients | w = 0.7, c1 = c2 = 1.5 |
| Contrast threshold for histogram equalization (Eq. 1) | Th = 0.5 |
| Canny thresholds | 50 / 150 |
| Fallback when detection fails | the central 80% box |

The rationale for each is in [`paper/SPEC_NOTES.md`](../paper/SPEC_NOTES.md) and
`results/exp1_initial/README_exp1.md`. Every experiment's `run_config.json` records the values it
used. The sensitivity to l2 is reported in the README's Diagnostic checks.

**Not modeled.** The curved-sign renderer is a 2D digital proxy. It has no ultraviolet (UV)
excitation or emission spectrum, no BSDF or specular term, no separation of ambient and UV light,
no camera noise and no EOT. Shading at ≤ 45° is mild (≥ 0.92 at the sign's edge).

## Limitations of the evaluation design

**Training and validation split.** GTSRB's training images come in tracks of consecutive frames of
the same physical sign. The 90/10 split in `src/models.py` (`train_resnet50`, `train_linear_probe`)
is drawn over individual images, so frames of one sign can appear in both training and validation,
and validation accuracy is likely optimistic. The final validation accuracies recorded in
`results/exp3_scale/run_config.json` (1.000 for ResNet-50, 0.978 for the ViT-B/32 probe and 0.982
for the ViT-B/16 probe) are well above the corresponding test accuracies (98.25%, 87.43% and
89.33%). Validation accuracy is logged after each epoch but not used for early stopping or
checkpoint selection; the model after the final epoch is saved. The code does not record whether
the training hyperparameters were chosen with reference to it. All reported accuracies and attack
subsets come from the separate GTSRB test split.

**Random-control uncertainty.** The random-patch control draws 5 patches per image, so each rate
pools up to 1,000 image × draw pairs (fewer at 90°, where only target-correct views count). Draws on
the same image share that image's difficulty and are not independent. The Wilson intervals stored
for the control rows of `transfer_matrix.csv` treat the pairs as independent and are therefore
likely too narrow; an interval that resamples images would be wider. The control rates serve as
descriptive baselines, and no test compares them with the optimized rates.

## Reproducibility

The tracked files support four levels of reproduction, with different requirements:

| Level | What it needs | How |
|---|---|---|
| Check the reported statistics | the repository only | every table in the README and docs can be read from `stats_summary.txt`, `metrics.csv`, `mcnemar.csv`, `transfer_matrix.csv` and `diagnostic_report.txt`; paired comparisons can be recomputed from `per_image.csv` |
| Redraw Exp 3 summary plots | Python environment and tracked CSVs | `python -m src.exp3_plots` reads the saved results. |
| Redraw Exp 2 figures and verify predictions | Python environment, tracked results, GTSRB test images, model weights, and a CUDA GPU | `python -m src.plots` draws the summary plots from the saved results, uses the test images for example grids, and loads the models on CUDA for the final prediction check. |
| Recreate Exp 3 diagnostic grids | Python environment, tracked results, GTSRB test images, model weights (including the three trained checkpoints), and a CUDA GPU | `python -m src.exp3_diag` re-renders the examples and scores the saved patches. |
| Re-run the experiments | GTSRB, trained checkpoints, a CUDA GPU | the commands in the README's Reproduce section; the Exp 3 log records about 88 min of run time |
| Retrain the models | GTSRB and a CUDA GPU | `python -m src.models --train`, `--train-probe`, `--train-probe-b16`; retrained weights are not guaranteed to be bit-identical to the ones used here, so borderline predictions downstream may differ |

Intentionally excluded from the repository: model weights (`*.pt`; their metadata is in each
`run_config.json`), the GTSRB data, the paper, and the bulky or regenerable outputs marked † under
Output files below.

## Verification

* `python -m src.selftest` runs 32 model-free checks, all passing. They cover:
  - the Eq. 3/6 invariants;
  - the 0° identity of both renderers;
  - a constant, streak-free background in Exp 2;
  - Lambert-shaded glow;
  - PSO determinism and query budget;
  - bit-identity of the fast box-restricted renderer used inside the search with full-scene
    rendering.
* **Search vs. evaluation.** For all 3,600 (Exp 2) and 4,800 (Exp 3) flat and curvature-aware
  attacks, the outcome found during the search agrees with the independent final evaluation on
  full renders.
* **Figures show what was measured.**
  - *Exp 2:* re-rendering 200 random logged conditions from their stored parameters reproduces
    200/200 predicted labels (p_true within 0.018, a GPU batch-size effect; `verify.txt`).
  - *Exp 3:* re-rendering every model's own saved patches for the transfer matrix reproduces
    2,400/2,400 logged predictions.
* **Unchanged earlier results.**
  - Exp 3 modified no file under `results/exp1_initial/` or `results/exp2_refined/` (SHA-256
    checked before and after).
  - The refactored ViT-B/32 probe reproduces Exp 2's clean predictions on all 50 images.
  - Later edits in those folders are presentation only: the legend of `fig_asr_vs_radius.png`
    was redrawn from the unchanged `metrics.csv`, and an archival banner was added to
    `README_exp1.md`.
* **Checkpointing and recovery.** Every finished (image, model, r_max) unit is appended to
  `raw/rows.jsonl` in one fsynced write, and a run resumes from it. A truncated unit is dropped
  and recomputed. Exp 3 also writes metric snapshots every 10 images (`progress/`, untracked).
  Exp 2 was interrupted once after 12 of 600 units and resumed without recomputing them.
* **Determinism.** Seeds are fixed throughout, and the self-test checks PSO determinism. Re-running
  on the same GPU and CUDA/cuDNN stack is expected to repeat the results; on other hardware, small
  floating-point differences can flip borderline predictions.

## Output files

### `results/exp3_scale/`

| Path | Content |
|---|---|
| `stats_summary.txt` | every Exp 3 table: clean accuracy, ASR with Wilson and bootstrap CIs, McNemar tests, transfer matrix |
| `metrics.csv` | every (model, r_max, condition, arc): N, accuracy, ASR_eq13, ASR_cond, Wilson and bootstrap 95% CIs, queries, radius, patch area |
| `mcnemar.csv` | primary, secondary and ablation paired tests: discordant counts, exact p, Holm p, paired bootstrap CI of the difference |
| `transfer_matrix.csv` | source × target transfer rates with Wilson CIs, rates conditional on source success, and the random-patch control |
| `per_image.csv` | one row per image × model × r_max × condition, with predictions, probabilities and full-precision patch parameters |
| `model_test_accuracy.csv` | full 12,630-image test accuracy of the three trained models |
| `subset.csv`, `selection_log.csv` | the 200 images and per-class selection statistics |
| `run_config.json` | seeds, grid, PSO and bootstrap settings, model metadata |
| `diagnostics/` | `diagnostic_report.txt` (mask audit, on-sign subsets, l2 re-evaluation, clipping) and `patch_offsign.csv` (per-patch ink pixels and off-sign share) |
| `visuals/` | `fig_asr_ci`, `fig_paired_mcnemar`, `fig_transfer_heatmap`, `grid_exp3_r3_clip_b32`, `grid_exp3_r5_overview` (PNG; PDF twins †) |
| `raw/` † | append-only logs the run resumes from (attacks, transfer, random control) |
| `logs/` | timing, full-run and control logs |

### `results/exp2_refined/`

| Path | Content |
|---|---|
| `metrics.csv` | every (model, r_max, condition, arc): N, accuracy, clean confidence, ASR_eq13, ASR_cond + Wilson 95% CI, queries, radius, patch area |
| `per_image.csv` | one row per image × model × r_max × condition, with predictions, probabilities and optimized patch parameters |
| `tables.txt` | the Exp 2 comparison tables, as plain text |
| `validity_clean_accuracy.csv`, `validity_summary.json` | clean accuracy vs. arc for both renderers, on the subset and a 2,000-image random sample |
| `subset.csv`, `subset_clean_check.csv` | the 50 images, and each model's clean-flat prediction on them |
| `run_config.json`, `verify.txt` | hyperparameters, seeds, renderer, model metadata; re-rendering check |
| `visuals/fig_*.png` | ASR vs. curvature, ASR vs. radius, clean validity (PDF twins †) |
| `visuals/grid_overview_*.png`, `grid_render_exp1_vs_exp2.png` | overview grids per model (r_max = 15); Exp 1 vs. Exp 2 renders (`grid_radius_*` radius sweeps †) |
| `raw/rows.jsonl` †, `visuals/per_image/` † | raw log; 150 per-image panels (50 images × 3 models) |
| `sanity/`, `logs/` | 5-image sanity run (its image panels †); run, validity and plot logs |

`results/exp1_initial/README_exp1.md` describes Exp 1's folder.

† **Not tracked in git** (`.gitignore`): raw JSONL logs, per-image panels, PDF twins of the
figures, radius-sweep grids and sanity-run panels. They are left out to keep the tracked files at
about 38 MB (uncompressed). Figures and grids are redrawn from the tracked CSVs (`python -m
src.plots`, `python -m src.exp3_plots`, `python -m src.exp3_diag`). Raw logs come back by
re-running the experiments. Re-running Exp 3's `--finalize` or `--random-control` needs `raw/`,
so it requires the Exp 3 run itself.
