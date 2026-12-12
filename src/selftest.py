"""Model-free correctness checks for fipatch_core and curved_warp.

    python -m src.selftest            (exits non-zero on any failure)
"""
from __future__ import annotations

import sys

import numpy as np

from .curved_warp import CURVATURE_ANGLES, get_warp
from .fipatch_core import (FluorescenceConfig, PSOConfig, area_term, circle_mask,
                           fipatch_attack, localize_sign, render_fipatch)
from .models import CANON_SIZE, gtsrb, to_canonical

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        FAILS.append(name)


def run(n_images: int = 40) -> list[str]:
    ds = gtsrb("test")
    S = CANON_SIZE
    imgs = [(to_canonical(ds[i][0]), ds[i][1]) for i in range(0, len(ds), len(ds) // n_images)][:n_images]
    x, _ = imgs[0]

    # --- Localization ------------------------------------------------------
    methods, fracs = [], []
    for im, _ in imgs:
        a, m = localize_sign(im)
        methods.append(m)
        fracs.append(a.mean())
    check("localize: every mask non-empty", min(fracs) > 0)
    check("localize: mask area fractions", True,
          f"min {min(fracs):.2f} median {np.median(fracs):.2f} max {max(fracs):.2f}; "
          f"methods {dict(zip(*np.unique(methods, return_counts=True)))}")
    A, _ = localize_sign(x)

    # --- Fluorescence model (Eq. 3, 6, 7) ------------------------------------
    p = np.array([0.5, 0.5, 8.0, 255, 255, 0, 0.8])
    adv = render_fipatch(x, A, p)
    F = circle_mask(S, S, 0.5, 0.5, 8.0) & A
    check("render: pixels outside F unchanged (l1 = 1)", np.array_equal(adv[~F], x[~F]))
    check("render: pixels inside F changed", (adv[F] != x[F]).any(axis=-1).mean() > 0.95)
    p0 = p.copy(); p0[6] = 0.0
    same = render_fipatch(x, A, p0, FluorescenceConfig(l1=1.0, l2=1.0))
    err = np.abs(same.astype(int) - x.astype(int)).max()
    check("render: alpha = 0, l2 = 1 is identity up to LAB round trip", err <= 1, f"max |diff| = {err}")
    glow = render_fipatch(x, A, p, FluorescenceConfig(l2=1.35)).astype(float)
    flat = render_fipatch(x, A, p, FluorescenceConfig(l2=1.0)).astype(float)
    check("render: l2 > 1 brightens the ink region", glow[F].mean() > flat[F].mean(),
          f"mean {flat[F].mean():.1f} -> {glow[F].mean():.1f}")
    r_px = 8.0 * S / 32
    full = circle_mask(S, S, 0.5, 0.5, 8.0).sum()
    check("render: circle area matches pi r^2 at 224", abs(full / (np.pi * r_px ** 2) - 1) < 0.02,
          f"{full} px vs {np.pi * r_px ** 2:.0f}")
    check("area term: r = 15 covers pi*225/1024 of image", abs(area_term(15.0) - np.pi * 225 / 1024) < 1e-12)

    # --- Cylindrical warp -------------------------------------------------------
    check("warp 0 deg is exact identity", np.array_equal(get_warp(S, S, 0)(x), x))
    prev = None
    for arc in CURVATURE_ANGLES[1:]:
        wp = get_warp(S, S, arc)
        diff = np.abs(wp(x).astype(float) - x).mean()
        cmin = float(wp.shade.min())
        ok = abs(cmin - np.cos(np.radians(arc / 2))) < 1e-3 and (prev is None or diff > prev)
        check(f"warp {arc:.0f} deg: edge shading = cos(arc/2), distortion grows with arc", ok,
              f"min shade {cmin:.4f}, mean |diff| {diff:.2f}")
        prev = diff
        mid = S // 2
        check(f"warp {arc:.0f} deg: centre column maps to itself",
              abs(float(wp.map_x[mid, mid]) - mid) < 0.51 and abs(float(wp.map_y[mid, mid]) - mid) < 0.51)

    # --- Fast path (box-restricted rendering / warping) == full computation ------
    from .fipatch_core import render_fipatch_box
    rng = np.random.default_rng(0)
    # OpenCV's float LAB conversion uses SIMD for the bulk of a row and a scalar tail, so a
    # value on a rounding boundary can land 1 level apart depending on the region width.
    # Tolerance: at most 5 pixels (0.01% of the image) differing by at most 1/255.
    def close(u, v):
        d = np.abs(u.astype(int) - v.astype(int))
        return bool(d.max() <= 1 and (d.max(axis=-1) > 0).sum() <= 5)

    n_render = n_warp = 0
    bad_render = bad_warp = exact_render = exact_warp = 0
    for im, _ in imgs[:10]:
        Ai, _ = localize_sign(im)
        for _ in range(30):
            q = np.array([rng.random(), rng.random(), rng.uniform(1, 15), *rng.uniform(0, 255, 3), rng.uniform(0.7, 0.9)])
            tex, box = render_fipatch_box(im, Ai, q)
            # reference: full-image computation without the box shortcut
            yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) + 0.5
            cxs, cys, rs = float(q[0]) * S, float(q[1]) * S, float(q[2]) * S / 32  # same float32 arithmetic as the code
            f = ((xx - cxs) ** 2 + (yy - cys) ** 2 <= rs ** 2) & Ai
            if f.any():
                import cv2
                xf = im.astype(np.float32) / 255.0
                a = (float(q[6]) * f.astype(np.float32))[..., None]
                lab = cv2.cvtColor(xf * (1 - a) + a * (np.round(q[3:6]).astype(np.float32) / np.float32(255.0)), cv2.COLOR_RGB2LAB)
                lab[..., 0][f] = np.clip(lab[..., 0][f] * 1.35, 0, 100)
                rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)
                ref = im.copy(); ref[f] = np.round(rgb[f] * 255).astype(np.uint8)
            else:
                ref = im
            n_render += 1
            bad_render += not close(tex, ref)
            exact_render += np.array_equal(tex, ref)
            for arc in CURVATURE_ANGLES[1:]:
                wp = get_warp(S, S, arc)
                fast, full = wp.apply_delta(wp(im), tex, box), wp(tex)
                n_warp += 1
                bad_warp += not close(fast, full)
                exact_warp += np.array_equal(fast, full)
    check("fast render matches full-image reference (<=5 px off by <=1 level)", bad_render == 0,
          f"{exact_render}/{n_render} bit-identical")
    check("fast warp (apply_delta) matches full warp (<=5 px off by <=1 level)", bad_warp == 0,
          f"{exact_warp}/{n_warp} bit-identical")

    # --- Exp 2 renderer (CurvedScene) --------------------------------------------
    import cv2
    from .curved_warp import CurvedScene, get_geometry
    sc0 = CurvedScene(x, A, 0.0)
    check("exp2: 0 deg scene == flat Eq. 7 render (bit-identical)",
          np.array_equal(sc0.render(p), render_fipatch(x, A, p)) and np.array_equal(sc0.render(None), x))
    for arc in (45.0, 90.0):
        sc = CurvedScene(x, A, arc)
        g = get_geometry(S, S, arc)
        off = g.map_x < -1  # columns beyond the projected sign
        cols = np.unique(sc.render(None)[off].reshape(-1, 3), axis=0)
        check(f"exp2 {arc:.0f} deg: background beyond the sign is one constant colour (no streaks)",
              off.any() and len(cols) == 1, f"{int(off.sum())} px, {len(cols)} distinct colour(s)")
    # Glow attenuates with cos t: dark ink (no clipping), pixel near the curved edge.
    sc = CurvedScene(x, A, 90.0)
    pd_ = np.array([0.5, 0.5, 15.0, 60, 30, 40, 0.9])  # dark ink, r = 15: reaches |t| > 37 deg
    A_all = np.ones_like(A)  # renderer property test: let the ink reach the curved edge
    glow = CurvedScene(x, A_all, 90.0, FluorescenceConfig(l2=1.35)).render(pd_)
    noglow = CurvedScene(x, A_all, 90.0, FluorescenceConfig(l2=1.0)).render(pd_)
    Lg = cv2.cvtColor(glow.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
    Ln = cv2.cvtColor(noglow.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[..., 0]
    g90 = get_geometry(S, S, 90.0)
    ink = (Ln > 3) & (np.abs(Lg / np.maximum(Ln, 1e-6) - 1.35) < 0.05) & g90.on_sign
    edge = ink & (g90.shade < 0.80)
    centre = ink & (g90.shade > 0.98)
    ratio_ok = edge.any() and centre.any() and abs(np.median((Lg / Ln)[edge]) - 1.35) < 0.02
    check("exp2: glow keeps its x l2 ratio while being Lambert-shaded (centre and edge)",
          ratio_ok,
          f"median L ratio glow/no-glow: centre {np.median((Lg / Ln)[centre]):.3f}, edge {np.median((Lg / Ln)[edge]):.3f}; "
          f"shade at edge pixels {g90.shade[edge].mean():.2f}")
    rng2 = np.random.default_rng(1)
    bad = tot = 0
    for _ in range(100):
        q = np.array([rng2.random(), rng2.random(), rng2.uniform(1, 15), *rng2.uniform(0, 255, 3), rng2.uniform(0.7, 0.9)])
        for arc in (15.0, 60.0, 90.0):
            sc = CurvedScene(x, A, arc)
            tot += 1
            bad += not np.array_equal(sc.render(q, fast=True), sc.render(q))
    check("exp2: fast box render == full scene render (bit-identical)", bad == 0, f"{tot - bad}/{tot} identical")

    # --- PSO with a synthetic black-box model -----------------------------------
    # Toy model: p(true) falls with the amount of yellow-ish glow in the centre region.
    def toy(batch: np.ndarray) -> np.ndarray:
        c = batch[:, 80:144, 80:144].astype(float) / 255.0
        score = np.clip((c[..., 0] + c[..., 1] - c[..., 2]).mean(axis=(1, 2)), 0, None)
        p_true = np.exp(-6 * score)
        out = np.full((len(batch), 2), 0.0)
        out[:, 0], out[:, 1] = p_true, 1 - p_true
        return np.log(np.clip(out, 1e-300, None))

    cfg = PSOConfig()
    r1 = fipatch_attack(x, 0, toy, A, seed=123)
    r2 = fipatch_attack(x, 0, toy, A, seed=123)
    check("pso: deterministic for a fixed seed", np.array_equal(r1.params, r2.params) and r1.queries == r2.queries)
    check("pso: query budget <= 1500 and a multiple of the swarm size",
          r1.queries <= cfg.max_queries and r1.queries % cfg.n_particles == 0, f"{r1.queries} queries")
    lo_ok = 1.0 <= r1.params[2] <= 15.0 and 0.7 <= r1.params[6] <= 0.9 and all(0 <= c <= 255 for c in r1.params[3:6])
    check("pso: solution within bounds (r in [1,15], alpha in [0.7,0.9], RGB in [0,255])", lo_ok,
          f"params {np.round(r1.params, 3).tolist()}")
    check("pso: global-best loss is non-increasing", all(b <= a + 1e-12 for a, b in zip(r1.history, r1.history[1:])))
    impossible = lambda b: np.tile([[0.0, -np.inf]], (len(b), 1))  # noqa: E731  (log-probs)
    r3 = fipatch_attack(x, 0, impossible, A, seed=1)
    check("pso: unattackable model uses all 5 restarts / 1500 queries",
          (not r3.success) and r3.restarts_used == 5 and r3.queries == 1500)
    warp = get_warp(S, S, 30)
    r4 = fipatch_attack(x, 0, toy, A, post=warp, seed=123)
    check("pso: curved attack returns adv_view = warp(adv_texture)", np.array_equal(r4.adv_view, warp(r4.adv_texture)))

    # Preview image for visual inspection.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from .models import RESULTS_DIR
        out = RESULTS_DIR / "visuals" / "selftest_preview.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        panels = [("clean", x), ("mask A", (A[..., None] * 255).repeat(3, -1).astype(np.uint8)),
                  ("FIPatch r=8 yellow", adv)] + [(f"curved {a:.0f} deg", get_warp(S, S, a)(adv)) for a in CURVATURE_ANGLES[1:]]
        fig, ax = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.3))
        for a_, (t, im) in zip(ax, panels):
            a_.imshow(im); a_.set_title(t, fontsize=9); a_.axis("off")
        fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
        print(f"preview -> {out}")
    except Exception as e:  # preview is optional
        print(f"(preview skipped: {e})")
    return FAILS


if __name__ == "__main__":
    fails = run()
    print(f"\n{len(fails)} failure(s)" + (": " + ", ".join(fails) if fails else ""))
    sys.exit(1 if fails else 0)
