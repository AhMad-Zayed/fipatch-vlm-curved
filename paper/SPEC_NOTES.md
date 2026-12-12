# FIPatch specification notes

Extracted from S. Yuan et al., "The Fluorescent Veil: A Stealthy and Effective Physical Adversarial
Patch Against Traffic Sign Recognition", *Advances in Neural Information Processing Systems 38*
(NeurIPS 2025),
[proceedings page](https://papers.nips.cc/paper_files/paper/2025/hash/8e608f20d2bc14ffe312635285e0125c-Abstract-Conference.html).
The paper itself is not redistributed in this repository. Section, equation and table numbers refer
to the proceedings version.

## Stated explicitly in the paper
| Item | Value | Source |
|---|---|---|
| Circle params | θ0 = ((x0,y0), r0, γ0, α0) | Eq. 2 |
| Blend | π(x;θ0)(i,j) = x(i,j)(1-α(i,j)) + α(i,j)γ0 | Eq. 3 |
| K circles | composition of single-circle π | Eq. 4 |
| Fluorescence intensity | LAB L-channel scaled by l1 on A\F, by l2 on F, unchanged outside A | Eq. 5–6 |
| Pipeline | x_adv = LAB(π(x;θ)) then back to RGB | Eq. 7 |
| Objective | min E[ℓ_goal + λ ℓ_area] | Eq. 8 |
| Misrecognition loss | ℓ_goal = log(p_y) | Eq. 11 |
| Area loss | ℓ_area = Σ π r_i² | Eq. 12 |
| ASR | (1/N) Σ 1[F(x_untri)=y ∧ F(x_tri)≠y] | Eq. 13 |
| Digital setup | 1 circle, color ∈ [0,255]³, radius 0–15, transparency 0.7–0.9, 5 random restarts, 30 PSO iterations | App. C.1 |
| Radius sweep | 1–15 px relative to image height | App. C.1.1 |
| Classifier input | 32×32 (Inception v3: 299×299) | §5.1 |
| Query budget | 1500 queries per attack | §5.1 |
| Restarts | rerun PSO up to n−1 times if the attack fails | §4.3 |
| HSV masks for region A | Table 1 | §4.1 |

## NOT stated in the paper; chosen here, and documented as assumptions
| Item | Choice | Rationale |
|---|---|---|
| l1, l2 (L-channel gains) | l1 = 1.0 (sign area outside the ink unchanged), l2 = 1.35 (glow on the ink) | not given numerically; l2 sensitivity checked in README "Diagnostic checks" |
| λ (area weight) | λ = 0.05, with the Eq. 12 area π r² normalized by the 32×32 image area | not given numerically |
| PSO swarm size | 10 particles | 1500 queries = 5 restarts × 30 iters × 10 particles |
| PSO inertia / c1 / c2 | standard Kennedy–Eberhart / Shi–Eberhart constants | not given |
| r_min | 1 px (App. C.1 says 0, C.1.1 sweeps 1–15; r=0 is a no-op) | |
| Histogram-eq threshold Th, Canny thresholds | Th = 0.5 on the contrast ratio (p99 − p1) / (max − min) of the gray image (equalize below it); Canny low/high = 50/150; morphology kernel ≈ 3% of image height; a detected region is accepted if it covers 20–90% of the image, otherwise the central 80% box is used | not given |
| Fallback region A | central 80% box of the image when neither detector gives a plausible region | not given |
| EOT (Expectation over Transformation, App. B) | not used for the digital benchmark (App. C reports the digital attack without it) | |

## Notes
- The paper's GTSRB models are trained by the authors; no checkpoint is released → we train our own baseline.
- The radius is in pixels at 32×32 classifier resolution; for CLIP (224×224) the same geometry is rendered in normalized image coordinates (r/32 × H).
