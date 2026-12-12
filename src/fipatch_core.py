"""FIPatch core (Sec. 4.1-4.3 and App. C of "The Fluorescent Veil", NeurIPS 2025).

* Sec. 4.1  automatic traffic-sign localization -> region mask M_A
* Eq. 2-4   circle parameterisation and alpha-blend perturbation pi(x; theta)
* Eq. 5-7   LAB fluorescence intensity: L scaled by l1 on A\\F, l2 on F, unchanged outside A
* Eq. 8,11,12  misrecognition objective  log(p_y) + lambda * area,  minimised with
            black-box particle swarm optimisation and n random restarts.

Images are HxWx3 uint8 RGB numpy arrays. Circle radii are expressed in pixels at the
paper's 32x32 classifier resolution (App. C.1.1: "1 to 15 pixels relative to the image
height") and rescaled to the working resolution, so the same parameters describe the
same physical patch whatever size the image is rendered at.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

REF_SIZE = 32  # paper's classifier input size; radius bounds are defined at this scale

# ---------------------------------------------------------------------------
# Sec. 4.1  Automatic traffic sign localization
# ---------------------------------------------------------------------------
# Table 1, OpenCV HSV convention (H in [0, 179]). "Black" is printed with exactly the
# same bounds as "Red1" in the paper; it is reproduced verbatim (it adds nothing).
HSV_RANGES = {
    "yellow": ((20, 40, 50), (35, 255, 210)),
    "blue": ((90, 40, 50), (120, 255, 210)),
    "red1": ((0, 40, 50), (10, 255, 210)),
    "red2": ((165, 40, 50), (179, 255, 210)),
    "black": ((0, 40, 50), (10, 255, 210)),
}
HIST_EQ_TH = 0.5          # Eq. 1 threshold Th (not given in the paper; assumption)
CANNY_LOW, CANNY_HIGH = 50, 150  # Canny thresholds (not given in the paper; assumption)
# Detection is treated as failed (-> fallback) if the region covers less than MIN or more
# than MAX of the image: a fragment of the sign, or background swallowed by a colour range
# (e.g. a blue-grey sky inside Table 1's "blue"). GTSRB crops keep a 10% margin around the
# sign, so the central-80% fallback approximates the true sign bounding box.
MIN_REGION_FRAC = 0.20
MAX_REGION_FRAC = 0.90
FALLBACK_FRAC = 0.80      # fallback region: central 80% box


def _odd(n: int) -> int:
    n = max(3, int(round(n)))
    return n if n % 2 else n + 1


def _largest_filled_contour(binary: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(binary.shape, np.uint8)
    if contours:
        c = max(contours, key=cv2.contourArea)
        cv2.drawContours(out, [c], -1, 255, thickness=cv2.FILLED)
    return out > 0


def localize_sign(img: np.ndarray) -> tuple[np.ndarray, str]:
    """Return (M_A as bool HxW, method) with method in {'color', 'canny', 'fallback'}."""
    h, w = img.shape[:2]
    work = img
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    span = float(gray.max()) - float(gray.min())
    if span > 0:
        p1, p99 = np.percentile(gray, [1, 99])
        if (p99 - p1) / span < HIST_EQ_TH:  # Eq. 1: low-contrast image -> equalise
            ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
            ycc[..., 0] = cv2.equalizeHist(ycc[..., 0])
            work = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
            gray = ycc[..., 0]

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(0.03 * h),) * 2)

    # Colour-based detector: OR of the Table 1 masks, opening then closing, filled.
    hsv = cv2.cvtColor(work, cv2.COLOR_RGB2HSV)
    cmask = np.zeros((h, w), np.uint8)
    for lo, hi in HSV_RANGES.values():
        cmask |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    cmask = cv2.morphologyEx(cmask, cv2.MORPH_OPEN, k)
    cmask = cv2.morphologyEx(cmask, cv2.MORPH_CLOSE, k)
    color_region = _largest_filled_contour(cmask)

    # Canny edge detector: edges, closed into contours, largest one filled.
    edges = cv2.Canny(gray, CANNY_LOW, CANNY_HIGH)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)
    canny_region = _largest_filled_contour(edges)

    # "We compare the areas identified by the two detectors. The larger area is selected."
    region, method = (color_region, "color")
    if canny_region.sum() > color_region.sum():
        region, method = (canny_region, "canny")
    if not (MIN_REGION_FRAC * h * w <= region.sum() <= MAX_REGION_FRAC * h * w):
        region = np.zeros((h, w), bool)
        my, mx = int(round(h * (1 - FALLBACK_FRAC) / 2)), int(round(w * (1 - FALLBACK_FRAC) / 2))
        region[my:h - my, mx:w - mx] = True
        method = "fallback"
    return region, method


# ---------------------------------------------------------------------------
# Eq. 2-7  Fluorescence modeling
# ---------------------------------------------------------------------------
# theta_0 = ((x0, y0), r0, gamma0, alpha0)  ->  vector [cx, cy, r, R, G, B, alpha]
#   cx, cy : circle centre, normalised to [0, 1] of image width / height
#   r      : radius in pixels at 32x32 (REF_SIZE) scale, relative to image height
#   R,G,B  : ink colour gamma0 in [0, 255]
#   alpha  : opacity alpha0
PARAM_NAMES = ("cx", "cy", "r", "R", "G", "B", "alpha")


@dataclass(frozen=True)
class FluorescenceConfig:
    l1: float = 1.0   # L gain on A \ F (sign area outside the ink)
    l2: float = 1.35  # L gain on F (fluorescent glow under UV)


_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _pixel_centres(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    if (h, w) not in _GRID_CACHE:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        _GRID_CACHE[(h, w)] = (yy + 0.5, xx + 0.5)
    return _GRID_CACHE[(h, w)]


def circle_mask(h: int, w: int, cx: float, cy: float, r_ref: float) -> np.ndarray:
    yy, xx = _pixel_centres(h, w)
    r_px = r_ref * h / REF_SIZE
    return (xx - cx * w) ** 2 + (yy - cy * h) ** 2 <= r_px ** 2


def render_fipatch_box(img: np.ndarray, mask_a: np.ndarray, params: np.ndarray,
                       cfg: FluorescenceConfig = FluorescenceConfig()):
    """x_adv = LAB(pi(x; theta)) for a single circle (K = 1, App. C.1).

    Returns (uint8 RGB image, box) where box = (y0, y1, x0, x1) bounds every changed
    pixel (None if nothing changed). Every operation is per-pixel, so computing only
    inside the box gives exactly the full-image result."""
    h, w = img.shape[:2]
    cx, cy, r, R, G, B, alpha = (float(v) for v in params)
    gamma = np.round(np.array([R, G, B], np.float32)) / 255.0
    if cfg.l1 != 1.0:  # A \ F is rescaled too -> the whole sign region may change
        ys, xs = np.nonzero(mask_a)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    else:              # only F = circle  intersect  A changes
        r_px = r * h / REF_SIZE
        x0, x1 = max(0, int(np.floor(cx * w - r_px - 1))), min(w, int(np.ceil(cx * w + r_px + 1)))
        y0, y1 = max(0, int(np.floor(cy * h - r_px - 1))), min(h, int(np.ceil(cy * h + r_px + 1)))
    if x0 >= x1 or y0 >= y1:
        return img.copy(), None
    yy, xx = _pixel_centres(h, w)
    yy, xx = yy[y0:y1, x0:x1], xx[y0:y1, x0:x1]
    a_sub = mask_a[y0:y1, x0:x1]
    # Ink can only be applied on the physical sign: F = circle  intersect  A.
    f = ((xx - cx * w) ** 2 + (yy - cy * h) ** 2 <= (r * h / REF_SIZE) ** 2) & a_sub
    changed = a_sub if cfg.l1 != 1.0 else f
    if not changed.any():
        return img.copy(), None

    x = img[y0:y1, x0:x1].astype(np.float32) / 255.0
    a = (alpha * f.astype(np.float32))[..., None]          # position-dependent alpha mask
    blended = x * (1.0 - a) + a * gamma                      # Eq. 3
    lab = cv2.cvtColor(blended, cv2.COLOR_RGB2LAB)           # Eq. 5 (float: L in [0, 100])
    L = lab[..., 0]
    L[a_sub & ~f] *= cfg.l1                                   # Eq. 6, (i,j) in A and not in F
    L[f] *= cfg.l2                                            # Eq. 6, (i,j) in F
    np.clip(L, 0.0, 100.0, out=L)                             # outside A: factor 1
    rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)  # Eq. 7, back to RGB
    out = img.copy()
    out[y0:y1, x0:x1][changed] = np.round(rgb[changed] * 255.0).astype(np.uint8)
    return out, (y0, y1, x0, x1)


def render_fipatch(img: np.ndarray, mask_a: np.ndarray, params: np.ndarray,
                   cfg: FluorescenceConfig = FluorescenceConfig()) -> np.ndarray:
    return render_fipatch_box(img, mask_a, params, cfg)[0]


def ink_components_box(img: np.ndarray, mask_a: np.ndarray, params: np.ndarray,
                       cfg: FluorescenceConfig = FluorescenceConfig()):
    """The two physical ingredients of Eq. 3-6 in flat sign coordinates, before any LAB
    conversion: the ink-blended reflectance (Eq. 3, float RGB in [0, 1]) and the L-channel
    gain map (Eq. 6: l2 on F, l1 on A minus F, 1 elsewhere). Only the region inside
    box = (y0, y1, x0, x1) differs from (img/255, 1); returns (blend_sub, gain_sub, box) or
    (None, None, None) if nothing changes. Same disk test and float32 arithmetic as
    render_fipatch_box, so at 0 deg the Exp 2 pipeline reproduces Eq. 6-7 exactly."""
    h, w = img.shape[:2]
    cx, cy, r, R, G, B, alpha = (float(v) for v in params)
    gamma = np.round(np.array([R, G, B], np.float32)) / 255.0
    if cfg.l1 != 1.0:
        ys, xs = np.nonzero(mask_a)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    else:
        r_px = r * h / REF_SIZE
        x0, x1 = max(0, int(np.floor(cx * w - r_px - 1))), min(w, int(np.ceil(cx * w + r_px + 1)))
        y0, y1 = max(0, int(np.floor(cy * h - r_px - 1))), min(h, int(np.ceil(cy * h + r_px + 1)))
    if x0 >= x1 or y0 >= y1:
        return None, None, None
    yy, xx = _pixel_centres(h, w)
    yy, xx = yy[y0:y1, x0:x1], xx[y0:y1, x0:x1]
    a_sub = mask_a[y0:y1, x0:x1]
    f = ((xx - cx * w) ** 2 + (yy - cy * h) ** 2 <= (r * h / REF_SIZE) ** 2) & a_sub
    if not (a_sub if cfg.l1 != 1.0 else f).any():
        return None, None, None
    x = img[y0:y1, x0:x1].astype(np.float32) / 255.0
    a = (alpha * f.astype(np.float32))[..., None]
    blend = x * (1.0 - a) + a * gamma                        # Eq. 3
    gain = np.ones(f.shape, np.float32)
    gain[a_sub & ~f] = cfg.l1                                 # Eq. 6
    gain[f] = cfg.l2
    return blend, gain, (y0, y1, x0, x1)


def area_term(r_ref: np.ndarray | float) -> np.ndarray | float:
    """Eq. 12 for K = 1, normalised by image area: pi r^2 / (H W) at the 32x32 reference."""
    return np.pi * np.asarray(r_ref) ** 2 / (REF_SIZE * REF_SIZE)


# ---------------------------------------------------------------------------
# Eq. 8, 11, 12  Fluorescence optimization with PSO + n random restarts
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PSOConfig:
    n_particles: int = 10
    n_iters: int = 30
    n_restarts: int = 5
    w: float = 0.7
    c1: float = 1.5
    c2: float = 1.5
    r_min: float = 1.0
    r_max: float = 15.0
    alpha_min: float = 0.7
    alpha_max: float = 0.9
    lam: float = 0.05
    vmax_frac: float = 0.2  # velocity clamp as a fraction of each dimension's range

    @property
    def max_queries(self) -> int:
        return self.n_particles * self.n_iters * self.n_restarts


@dataclass
class AttackResult:
    success: bool                 # best candidate was misclassified during the search
    params: np.ndarray            # [cx, cy, r, R, G, B, alpha]
    loss: float
    p_true: float
    pred: int
    queries: int
    restarts_used: int
    found_at: tuple[int, int]     # (restart, iteration) of the returned candidate
    adv_texture: np.ndarray       # perturbed sign in its own (flat) coordinates
    adv_view: np.ndarray          # what the camera sees (scene.render(params), or post(adv_texture))
    history: list[float] = field(default_factory=list)  # global-best loss per iteration


def param_bounds(mask_a: np.ndarray, cfg: PSOConfig) -> tuple[np.ndarray, np.ndarray]:
    """Circle centre restricted to the bounding box of the legal region A."""
    h, w = mask_a.shape
    ys, xs = np.nonzero(mask_a)
    lo = np.array([(xs.min() + 0.5) / w, (ys.min() + 0.5) / h, cfg.r_min, 0, 0, 0, cfg.alpha_min])
    hi = np.array([(xs.max() + 0.5) / w, (ys.max() + 0.5) / h, cfg.r_max, 255, 255, 255, cfg.alpha_max])
    return lo, hi


def fipatch_attack(img: np.ndarray, label: int,
                   predict_log_proba: Callable[[np.ndarray], np.ndarray],
                   mask_a: np.ndarray, *,
                   post: Callable[[np.ndarray], np.ndarray] | None = None,
                   scene=None,
                   pso: PSOConfig = PSOConfig(),
                   fluo: FluorescenceConfig = FluorescenceConfig(),
                   seed: int | np.random.SeedSequence = 0) -> AttackResult:
    """Black-box FIPatch misrecognition attack.

    predict_log_proba maps an (N, H, W, 3) uint8 batch to (N, C) class log-probabilities
    (a numerically stable log-softmax); it is the only access to the model.

    What the camera sees is produced by, in order of precedence:
      * `scene` (Exp 2): an object with render(params, fast) -> uint8 view, e.g.
        curved_warp.CurvedScene, which renders ink, glow and shading in one radiometric step;
      * `post` (Exp 1, legacy): a transform applied to the flat-rendered patched sign;
      * neither: the flat sign (Eq. 7).
    The view is produced before every query, so a curved attack is optimised on what the
    camera actually sees.

    Objective (Eq. 8, 11, 12): minimise log p_y + lam * pi r^2 / (H W).
    Each PSO run uses n_particles * n_iters queries; a new random run is started only
    if no misclassifying candidate was found (n-random-restarts, Sec. 4.3). Among
    misclassifying candidates the lowest-loss one is returned.
    """
    rng = np.random.default_rng(seed)
    lo, hi = param_bounds(mask_a, pso)
    span = hi - lo
    vmax = pso.vmax_frac * span
    n, d = pso.n_particles, len(PARAM_NAMES)

    # A post-transform exposing apply_delta (CylindricalWarp) recomputes only the part of
    # the view that depends on the changed texture box; results are identical to post(tex).
    delta = scene is None and post is not None and hasattr(post, "apply_delta")
    base_view = post(img) if delta else None

    def evaluate(P: np.ndarray):
        views = []
        for p in P:
            if scene is not None:
                views.append(scene.render(p, fast=True))
                continue
            tex, box = render_fipatch_box(img, mask_a, p, fluo)
            if post is None:
                views.append(tex)
            elif delta:
                views.append(post.apply_delta(base_view, tex, box))
            else:
                views.append(post(tex))
        logp = np.asarray(predict_log_proba(np.stack(views)), dtype=np.float64)
        loss = logp[:, label] + pso.lam * area_term(P[:, 2])   # Eq. 11 + lambda * Eq. 12
        return loss, np.exp(logp[:, label]), logp.argmax(1)

    queries = 0
    best_succ = None  # (loss, params, p_y, pred, restart, it)
    best_any = None
    history: list[float] = []
    restarts_used = 0
    for restart in range(pso.n_restarts):
        restarts_used = restart + 1
        X = lo + rng.random((n, d)) * span
        V = (rng.random((n, d)) * 2.0 - 1.0) * vmax
        pbest, pbest_loss = X.copy(), np.full(n, np.inf)
        gbest, gbest_loss = X[0].copy(), np.inf
        for it in range(pso.n_iters):
            loss, py, pred = evaluate(X)
            queries += n
            better = loss < pbest_loss
            pbest[better], pbest_loss[better] = X[better], loss[better]
            k = int(np.argmin(pbest_loss))
            if pbest_loss[k] < gbest_loss:
                gbest, gbest_loss = pbest[k].copy(), float(pbest_loss[k])
            history.append(gbest_loss)
            for j in range(n):
                cand = (float(loss[j]), X[j].copy(), float(py[j]), int(pred[j]), restart, it)
                if pred[j] != label and (best_succ is None or cand[0] < best_succ[0]):
                    best_succ = cand
                if best_any is None or cand[0] < best_any[0]:
                    best_any = cand
            if it < pso.n_iters - 1:
                r1, r2 = rng.random((n, d)), rng.random((n, d))
                V = pso.w * V + pso.c1 * r1 * (pbest - X) + pso.c2 * r2 * (gbest - X)
                V = np.clip(V, -vmax, vmax)
                X = np.clip(X + V, lo, hi)
        if best_succ is not None:  # attack succeeded -> no further restarts
            break

    chosen = best_succ if best_succ is not None else best_any
    loss, params, py, pred, restart, it = chosen
    tex = render_fipatch(img, mask_a, params, fluo)
    if scene is not None:
        view = scene.render(params, fast=False)   # final view always from the full renderer
    else:
        view = post(tex) if post is not None else tex
    return AttackResult(success=best_succ is not None, params=params, loss=loss, p_true=py,
                        pred=pred, queries=queries, restarts_used=restarts_used,
                        found_at=(restart, it), adv_texture=tex, adv_view=view, history=history)
