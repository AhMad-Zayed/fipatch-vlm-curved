"""Curvature validity check and Exp 1 -> Exp 2 rendering diagnostic (clean images only).

    python -m src.validity

For every model, curvature arc and renderer it measures clean (untriggered) accuracy on
  * the fixed 50-image benchmark subset (the population the ASRs are computed on), and
  * a seeded random sample of 2,000 GTSRB test images (not filtered by any model).
Renderers: Exp 1 = curved_warp.CylindricalWarp (replicated border, two-stage shading),
           Exp 2 = curved_warp.CurvedScene (constant border, one-step radiometry).

Valid curvature range: arcs at which BOTH trained models (ResNet50-GTSRB, CLIP-LP) keep
>= 90% clean accuracy on the benchmark subset under the Exp 2 renderer.

Writes results/exp2_refined/validity_clean_accuracy.csv and validity_summary.json.
"""
from __future__ import annotations

from . import repro

import json
import time

import numpy as np
import pandas as pd

from .curved_warp import CURVATURE_ANGLES, CurvedScene, get_warp
from .models import CANON_SIZE, gtsrb, load_models, to_canonical
from .run_experiments import EXP1_DIR, EXP2_DIR

N_RANDOM = 2000
SEED = 7
THRESHOLD = 0.90
TRAINED = ("ResNet50-GTSRB", "CLIP-LP")


def clean_views(x: np.ndarray) -> dict[tuple[str, float], np.ndarray]:
    ones = np.ones(x.shape[:2], bool)  # region A is irrelevant for clean renders
    v = {}
    for arc in CURVATURE_ANGLES:
        v[("exp1", arc)] = x.copy() if arc == 0 else get_warp(CANON_SIZE, CANON_SIZE, arc)(x)
        v[("exp2", arc)] = CurvedScene(x, ones, arc).render(None)
    return v


def evaluate(models, idxs: list[int], ds, label: str, chunk: int = 100) -> pd.DataFrame:
    keys = [(r, a) for r in ("exp1", "exp2") for a in CURVATURE_ANGLES]
    acc = {(m.name, *k): [] for m in models for k in keys}
    pt = {(m.name, *k): [] for m in models for k in keys}
    t0 = time.time()
    for s in range(0, len(idxs), chunk):
        part = idxs[s:s + chunk]
        xs, ys = [], []
        for i in part:
            pil, y = ds[i]
            xs.append(to_canonical(pil))
            ys.append(y)
        views = [clean_views(x) for x in xs]
        ys = np.array(ys)
        for k in keys:
            batch = np.stack([v[k] for v in views])
            for m in models:
                p = m.predict_proba(batch)
                acc[(m.name, *k)].append(p.argmax(1) == ys)
                pt[(m.name, *k)].append(p[np.arange(len(ys)), ys])
        print(f"  {label}: {min(s + chunk, len(idxs))}/{len(idxs)} images ({time.time() - t0:.0f}s)", flush=True)
    rows = []
    for (mname, ren, arc), v in acc.items():
        c = np.concatenate(v)
        rows.append({"sample": label, "renderer": ren, "model": mname, "arc_deg": arc, "N": len(c),
                     "accuracy": c.mean(), "mean_p_true": np.concatenate(pt[(mname, ren, arc)]).mean()})
    return pd.DataFrame(rows)


def main():
    repro.set_seed(SEED)
    device = repro.get_device()
    models = load_models(device)
    ds = gtsrb("test")
    subset = pd.read_csv(EXP1_DIR / "subset.csv").idx.tolist()
    rng = np.random.default_rng(SEED)
    rand = sorted(rng.choice(len(ds), size=N_RANDOM, replace=False).tolist())
    df = pd.concat([evaluate(models, subset, ds, "subset50"), evaluate(models, rand, ds, f"random{N_RANDOM}")])
    EXP2_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(EXP2_DIR / "validity_clean_accuracy.csv", index=False)

    s50 = df[(df["sample"] == "subset50") & (df.renderer == "exp2")]
    valid = [a for a in CURVATURE_ANGLES
             if all(s50[(s50.model == m) & (s50.arc_deg == a)].accuracy.iloc[0] >= THRESHOLD for m in TRAINED)]
    contiguous = []
    for a in CURVATURE_ANGLES:  # valid range = contiguous from 0 deg
        if a in valid:
            contiguous.append(a)
        else:
            break
    # Consistency with the archived Exp 1 run (same renderer, same images).
    e1 = pd.read_csv(EXP1_DIR / "metrics.csv")
    e1 = e1[e1.condition.str.startswith("clean")]
    name_map = {"CLIP-ViT-B/32": "CLIP-ZS", "ResNet50-GTSRB": "ResNet50-GTSRB"}
    repro_check = {}
    for _, r in e1.iterrows():
        now = df[(df["sample"] == "subset50") & (df.renderer == "exp1") & (df.model == name_map[r.model])
                 & (df.arc_deg == r.arc_deg)].accuracy.iloc[0]
        repro_check[f"{name_map[r.model]}@{r.arc_deg:g}"] = {"archived": r.accuracy, "recomputed": now,
                                                              "match": bool(abs(now - r.accuracy) < 1e-12)}
    summary = {"threshold": THRESHOLD, "trained_models": TRAINED, "criterion_sample": "subset50, Exp 2 renderer",
               "arcs_meeting_threshold": valid, "valid_range_deg": [contiguous[0], contiguous[-1]] if contiguous else None,
               "exp1_renderer_reproduces_archived_clean_accuracy": all(v["match"] for v in repro_check.values()),
               "exp1_reproduction_detail": repro_check}
    (EXP2_DIR / "validity_summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 200)
    for sample in df["sample"].unique():
        d = df[df["sample"] == sample]
        t = d.pivot_table(index=["model", "renderer"], columns="arc_deg", values="accuracy", sort=False)
        print(f"\nclean accuracy, {sample}:\n" + (100 * t).round(1).to_string())
    print(f"\nvalid range (both trained models >= {THRESHOLD:.0%} on subset50, Exp 2): {summary['valid_range_deg']}"
          f"  arcs meeting threshold: {valid}")
    print(f"Exp 1 renderer reproduces archived Exp 1 clean accuracy: {summary['exp1_renderer_reproduces_archived_clean_accuracy']}")


if __name__ == "__main__":
    main()
