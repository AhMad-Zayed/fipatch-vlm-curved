"""Exp 3: N = 200 scaling study with three trained models, statistics and cross-model transfer.

    python -m src.exp3_scale                 # select (once), attack, transfer, stats -> results/exp3_scale/
    python -m src.exp3_scale --finalize      # recompute stats/tables from the saved raw rows only
    python -m src.exp3_plots                 # figures -> results/exp3_scale/visuals/

Models (all trained on the GTSRB train split): ResNet50-GTSRB, CLIP ViT-B/32 linear probe
(CLIP-B32-LP, = Exp 2's CLIP-LP) and CLIP ViT-B/16 linear probe (CLIP-B16-LP, same recipe).

Images: a balanced, freshly drawn subset of 40 classes x 5 = 200 GTSRB test images (min side
>= 40 px) that all three trained models classify correctly when clean and flat. Zero-shot CLIP
plays no part in the selection. The 43 classes are put in a seeded random order; the first 40
that can supply 5 eligible images are used.

Attack grid: r_max in {3, 5} px, arcs {0, 30, 60, 90} deg, Exp 2 renderer (curved_warp.CurvedScene),
conditions as in Exp 2: clean_flat, fipatch_flat, clean_curved, fipatch_curved (curvature-aware),
fipatch_flat2curved (transfer). Per-image PSO seeds are shared across models, conditions and r_max.

Cross-model transfer (no new queries): each source model's optimised patch is rendered and scored
by every target model: the flat patch on the flat sign (0 deg) and the curvature-aware 90 deg patch
on the 90 deg cylinder. Control (`--random-control`): 5 unoptimised patches per image
(radius = r_max, centre/colour/opacity uniform in the PSO bounds), scored the same way.

Crash safety: every (image, r_max, model) unit is appended to raw/rows.jsonl in one fsynced
write, every image's transfer rows to raw/transfer.jsonl; incomplete units are dropped and
recomputed on resume. Every 10 images, progress/ gets atomic snapshots of the metrics so far.
"""
from __future__ import annotations

from . import repro

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .curved_warp import CurvedScene
from .fipatch_core import REF_SIZE, FluorescenceConfig, PSOConfig, fipatch_attack, localize_sign, param_bounds
from .models import (CKPT_DIR, GTSRB_CLASSES, RESULTS_DIR, CLIPLinearProbe, CLIPLinearProbeB16,
                     ResNetGTSRB, gtsrb, to_canonical)
from .run_experiments import (BASE_SEED, EXP2_DIR, _jdump, atomic_write_text, image_seed,
                              select_images, wilson)

EXP3_DIR = RESULTS_DIR / "exp3_scale"
R_VALUES = [3.0, 5.0]
ARCS = [30.0, 60.0, 90.0]
N_CLASSES, PER_CLASS = 40, 5
SELECT_SEED = BASE_SEED + 3          # a fresh draw, independent of the Exp 1/2 subset
CHECKPOINT_EVERY = 10                # images
N_BOOT, BOOT_SEED = 10_000, 0
ROWS_PER_UNIT = 2 + 3 * len(ARCS)
MODELS = ["ResNet50-GTSRB", "CLIP-B32-LP", "CLIP-B16-LP"]
TRANSFER_PATCHES = [(0.0, "fipatch_flat"), (90.0, "fipatch_curved")]
RANDOM_K = 5                         # random-patch control: patches per image, r_max and view
CONTROL = "Random patch (control)"


def load_trained_models(device) -> list:
    b32 = CLIPLinearProbe(device)
    b32.name, b32.tag = "CLIP-B32-LP", "clip_b32_lp"   # Exp 2's CLIP-LP, renamed to disambiguate
    return [ResNetGTSRB(device), b32, CLIPLinearProbeB16(device)]


# ---------------------------------------------------------------------------
# Subset
# ---------------------------------------------------------------------------
def class_order() -> list[int]:
    rng = np.random.default_rng(np.random.SeedSequence([SELECT_SEED, 43]))
    return [int(c) for c in rng.permutation(len(GTSRB_CLASSES))]


def get_subset(models, out: Path) -> list[dict]:
    """Selected once and persisted, so a resumed run never re-selects (GPU noise could flip a
    borderline image)."""
    path = out / "subset.csv"
    if path.exists():
        ds = gtsrb("test")
        sub = pd.read_csv(path)
        items = []
        for r in sub.itertuples():
            pil, y = ds[int(r.idx)]
            assert y == int(r.y)
            items.append({"idx": int(r.idx), "file": r.file, "y": y, "x": to_canonical(pil), "size": pil.size})
        print(f"subset: {len(items)} images loaded from {path.name}")
        return items
    order = class_order()
    print(f"selecting {N_CLASSES} classes x {PER_CLASS} (class order seed {SELECT_SEED}): {order}")
    items, log = select_images(models, order[:N_CLASSES], PER_CLASS, SELECT_SEED, backups=order[N_CLASSES:])
    assert len(items) == N_CLASSES * PER_CLASS, f"only {len(items)} images selectable"
    pd.DataFrame(log).to_csv(out / "selection_log.csv", index=False)
    sub = pd.DataFrame([{"idx": i["idx"], "file": i["file"], "y": i["y"], "class_name": GTSRB_CLASSES[i["y"]],
                         "w": i["size"][0], "h": i["size"][1]} for i in items])
    old = set(pd.read_csv(EXP2_DIR / "subset.csv").idx)
    print(f"  overlap with the Exp 1/2 subset: {len(old & set(sub.idx))} of {len(sub)} images")
    atomic_write_text(path, sub.to_csv(index=False))
    return items


# ---------------------------------------------------------------------------
# Attacks
# ---------------------------------------------------------------------------
def build_scenes(item: dict, fluo: FluorescenceConfig):
    A, method = localize_sign(item["x"])
    return A, method, {a: CurvedScene(item["x"], A, a, fluo) for a in [0.0] + ARCS}


def evaluate_unit(model, item, A, method, scenes, pso, fluo) -> list[dict]:
    """Exp 2's evaluate_image on the Exp 3 arc grid, also logging full-precision patch params."""
    x, y = item["x"], item["y"]
    seed = image_seed(item["idx"])

    def row(cond, arc, probs, attack=None, secs=None):
        pred = int(probs.argmax())
        r = {"idx": item["idx"], "class_id": y, "class_name": GTSRB_CLASSES[y], "model": model.name,
             "r_max": pso.r_max, "condition": cond, "arc_deg": arc, "pred": pred, "p_true": float(probs[y]),
             "p_pred": float(probs[pred]), "correct": pred == y, "mask_method": method, "mask_frac": float(A.mean())}
        if attack is not None:
            p = [float(v) for v in attack.params]
            r.update({"search_success": attack.success if cond != "fipatch_flat2curved" else None,
                      "queries": attack.queries, "restarts_used": attack.restarts_used, "loss": attack.loss,
                      "r_px32": p[2], "area_frac": math.pi * p[2] ** 2 / REF_SIZE ** 2, "alpha": p[6],
                      "params": p, "seconds": secs})
        return r

    t = time.time()
    flat = fipatch_attack(x, y, model.predict_log_proba, A, scene=scenes[0.0], pso=pso, fluo=fluo, seed=seed)
    batch = [scenes[0.0].render(None), flat.adv_view]
    meta = [("clean_flat", 0.0, None, None), ("fipatch_flat", 0.0, flat, time.time() - t)]
    for arc in ARCS:
        sc = scenes[arc]
        t = time.time()
        cur = fipatch_attack(x, y, model.predict_log_proba, A, scene=sc, pso=pso, fluo=fluo, seed=seed)
        secs = time.time() - t
        batch += [sc.render(None), cur.adv_view, sc.render(flat.params)]
        meta += [("clean_curved", arc, None, None), ("fipatch_curved", arc, cur, secs),
                 ("fipatch_flat2curved", arc, flat, None)]
    probs = model.predict_proba(np.stack(batch))
    return [row(c, a, p, att, s) for (c, a, att, s), p in zip(meta, probs)]


def transfer_rows(models, item, scenes, unit_rows: list[dict]) -> list[dict]:
    """Render every source model's saved patch and score it with every target model."""
    by = {(r["model"], r["r_max"], r["condition"], r["arc_deg"]): r for r in unit_rows}
    renders, keys = [], []
    for rmax in R_VALUES:
        for src in MODELS:
            for arc, cond in TRANSFER_PATCHES:
                renders.append(scenes[arc].render(np.array(by[(src, rmax, cond, arc)]["params"])))
                keys.append((rmax, src, arc, cond))
    batch, y, out = np.stack(renders), item["y"], []
    for m in models:
        probs = m.predict_proba(batch)
        for (rmax, src, arc, cond), p in zip(keys, probs):
            s = by[(src, rmax, cond, arc)]
            clean = by[(m.name, rmax, "clean_flat" if arc == 0 else "clean_curved", arc)]
            src_clean = by[(src, rmax, "clean_flat" if arc == 0 else "clean_curved", arc)]
            pred = int(p.argmax())
            out.append({"idx": item["idx"], "r_max": rmax, "arc_deg": arc, "patch": cond, "source": src,
                        "target": m.name, "pred": pred, "p_true": float(p[y]), "fooled": pred != y,
                        "target_clean_correct": bool(clean["correct"]),
                        "source_success": bool(src_clean["correct"] and not s["correct"]),
                        "logged_pred_if_diag": s["pred"] if src == m.name else None})
    return out


def random_control_rows(models, item, A, scenes, unit_rows: list[dict]) -> list[dict]:
    """Control for the transfer matrix: RANDOM_K unoptimised patches per (r_max, view), radius at the
    cap, centre/colour/opacity uniform within the PSO search bounds. Same renders for every target."""
    by = {(r["model"], r["r_max"], r["condition"], r["arc_deg"]): r for r in unit_rows}
    rng = np.random.default_rng(np.random.SeedSequence([BASE_SEED, item["idx"], 99]))
    renders, keys = [], []
    for rmax in R_VALUES:
        lo, hi = param_bounds(A, replace(PSOConfig(), r_max=rmax))
        for kk in range(RANDOM_K):
            prm = rng.uniform(lo, hi)
            prm[2] = rmax
            for arc, _ in TRANSFER_PATCHES:
                renders.append(scenes[arc].render(prm))
                keys.append((rmax, kk, arc, prm))
    batch, y, out = np.stack(renders), item["y"], []
    for m in models:
        probs = m.predict_proba(batch)
        for (rmax, kk, arc, prm), pr in zip(keys, probs):
            clean = by[(m.name, rmax, "clean_flat" if arc == 0 else "clean_curved", arc)]
            pred = int(pr.argmax())
            out.append({"idx": item["idx"], "r_max": rmax, "arc_deg": arc, "k": kk, "target": m.name,
                        "pred": pred, "fooled": pred != y, "target_clean_correct": bool(clean["correct"]),
                        "params": [float(v) for v in prm]})
    return out


def run_random_control(out: Path) -> None:
    repro.set_seed(BASE_SEED)
    device = repro.get_device()
    models = load_trained_models(device)
    items = get_subset(models, out)
    fluo = FluorescenceConfig()
    path = out / "raw" / "random_control.jsonl"
    done = repair(path, read_jsonl(path), lambda r: r["idx"], len(R_VALUES) * RANDOM_K * len(TRANSFER_PATCHES) * len(models))
    unit_rows = {}
    for r in read_jsonl(out / "raw" / "rows.jsonl"):
        unit_rows.setdefault(r["idx"], []).append(r)
    t0 = time.time()
    for i, item in enumerate(items):
        if item["idx"] in done:
            continue
        A, method, scenes = build_scenes(item, fluo)
        append(path, random_control_rows(models, item, A, scenes, unit_rows[item["idx"]]))
        if (i + 1) % 25 == 0:
            print(f"  random control: {i + 1}/{len(items)} images ({time.time() - t0:.0f}s)", flush=True)


def control_table(rc: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (rmax, arc, tgt), g in rc.groupby(["r_max", "arc_deg", "target"]):
        base = g[g.target_clean_correct]
        k, m = int(base.fooled.sum()), len(base)
        lo, hi = wilson(k, m)
        out.append({"r_max": rmax, "arc_deg": arc, "patch": "random", "source": CONTROL, "target": tgt,
                    "N_target_clean_correct": m, "N_fooled": k, "transfer_rate": k / m if m else np.nan,
                    "wilson_lo": lo, "wilson_hi": hi, "N_source_success": np.nan,
                    "N_fooled_given_source_success": np.nan, "transfer_rate_given_source_success": np.nan,
                    "note": f"{RANDOM_K} random patches per image (radius = r_max); rate over image x patch draws"})
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Resume helpers
# ---------------------------------------------------------------------------
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def repair(path: Path, rows: list[dict], keyf, expected: int) -> set:
    """Keep only complete units; back up and rewrite the file if anything was dropped."""
    count: dict = {}
    for r in rows:
        count[keyf(r)] = count.get(keyf(r), 0) + 1
    done = {k for k, n in count.items() if n == expected}
    n_lines = len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0
    if n_lines != sum(count[k] for k in done):
        backup = path.with_name(f"{path.name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        path.replace(backup)
        atomic_write_text(path, "".join(_jdump(r) + "\n" for r in rows if keyf(r) in done))
        print(f"repaired {path.name}: kept {len(done)} complete units; original kept as {backup.name}")
    return done


def append(path: Path, rows: list[dict]) -> None:
    import os
    with path.open("a", encoding="utf-8") as f:
        f.write("".join(_jdump(r) + "\n" for r in rows))
        f.flush()
        os.fsync(f.fileno())


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def boot_ci(num: np.ndarray, den: np.ndarray, rng) -> tuple[float, float]:
    """Percentile bootstrap (images resampled with replacement) of sum(num) / sum(den)."""
    n = len(num)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    k, m = num[idx].sum(1), den[idx].sum(1)
    v = np.where(m > 0, k / np.maximum(m, 1), np.nan)
    return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))


def frame(df: pd.DataFrame) -> dict:
    """(model, r_max, condition, arc) -> per-image boolean Series, indexed by idx."""
    return {k: g.set_index("idx").correct.astype(bool).sort_index()
            for k, g in df.groupby(["model", "r_max", "condition", "arc_deg"])}


def metrics(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(BOOT_SEED)
    F = frame(df)
    out = []
    for model in MODELS:
        for rmax in R_VALUES:
            for arc in [0.0] + ARCS:
                ccond = "clean_flat" if arc == 0 else "clean_curved"
                if (model, rmax, ccond, arc) not in F:
                    continue
                clean = F[(model, rmax, ccond, arc)]
                if rmax == R_VALUES[0]:
                    out.append({"model": model, "r_max": np.nan, "condition": ccond, "arc_deg": arc,
                                "N": len(clean), "accuracy": clean.mean()})
                for cond in (["fipatch_flat"] if arc == 0 else ["fipatch_curved", "fipatch_flat2curved"]):
                    adv = F[(model, rmax, cond, arc)]
                    untri = clean.loc[adv.index].values
                    hit = untri & ~adv.values
                    k, m = int(hit.sum()), int(untri.sum())
                    wl, wh = wilson(k, m)
                    bl, bh = boot_ci(hit.astype(float), untri.astype(float), rng)
                    g = df[(df.model == model) & (df.r_max == rmax) & (df.condition == cond) & (df.arc_deg == arc)]
                    out.append({"model": model, "r_max": rmax, "condition": cond, "arc_deg": arc, "N": len(adv),
                                "N_untriggered_correct": m, "N_success": k, "ASR_eq13": k / len(adv),
                                "ASR_cond": k / m if m else np.nan, "wilson_lo": wl, "wilson_hi": wh,
                                "boot_lo": bl, "boot_hi": bh, "mean_queries": g.queries.mean(),
                                "mean_r_px32": g.r_px32.mean(), "mean_area_frac": g.area_frac.mean()})
    return pd.DataFrame(out)


def mcnemar(a: np.ndarray, b: np.ndarray) -> dict:
    """Exact (binomial) McNemar test on paired successes a, b (same images)."""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = 1.0 if n == 0 else float(binomtest(only_b, n, 0.5, alternative="two-sided").pvalue)
    return {"n_pairs": len(a), "succ_a": int(a.sum()), "succ_b": int(b.sum()), "only_a": only_a, "only_b": only_b,
            "p_exact": p}


def paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(BOOT_SEED + 1)
    F = frame(df)
    out = []

    def add(family, model, rmax, a_lab, b_lab, a, b, note):
        r = {"family": family, "model": model, "r_max": rmax, "a": a_lab, "b": b_lab, **mcnemar(a, b), "note": note}
        n = len(a)
        idx = rng.integers(0, n, size=(N_BOOT, n))
        d = b[idx].mean(1) - a[idx].mean(1)
        r.update({"rate_a": a.mean(), "rate_b": b.mean(), "diff_b_minus_a": b.mean() - a.mean(),
                  "diff_boot_lo": float(np.percentile(d, 2.5)), "diff_boot_hi": float(np.percentile(d, 97.5))})
        out.append(r)

    for model in MODELS:
        for rmax in R_VALUES:
            c90 = F[(model, rmax, "clean_curved", 90.0)]
            c0 = F[(model, rmax, "clean_flat", 0.0)]
            ok = c90.values & c0.loc[c90.index].values
            ids = c90.index[c90.values]
            xfer = ~F[(model, rmax, "fipatch_flat2curved", 90.0)].loc[ids].values
            aware = ~F[(model, rmax, "fipatch_curved", 90.0)].loc[ids].values
            add("primary: transfer vs aware @90", model, rmax, "flat->curved 90", "curvature-aware 90", xfer, aware,
                "images with a correct clean 90-deg view")
            ids2 = c90.index[ok]
            flat = ~F[(model, rmax, "fipatch_flat", 0.0)].loc[ids2].values
            xfer2 = ~F[(model, rmax, "fipatch_flat2curved", 90.0)].loc[ids2].values
            add("secondary: flat vs transfer @90", model, rmax, "flat 0", "flat->curved 90", flat, xfer2,
                "images correct both clean flat and clean 90")
    # Patch-granularity ablation: same images, same seeds, ViT-B/32 vs ViT-B/16 backbone.
    for rmax in R_VALUES:
        for cond, arc in [("fipatch_flat", 0.0), ("fipatch_curved", 90.0), ("fipatch_flat2curved", 90.0)]:
            ccond = "clean_flat" if arc == 0 else "clean_curved"
            s = {}
            for m in ("CLIP-B32-LP", "CLIP-B16-LP"):
                s[m] = F[(m, rmax, ccond, arc)].values & ~F[(m, rmax, cond, arc)].values
            add(f"ablation: B/32 vs B/16 ({cond} {arc:g})", "B/32 vs B/16", rmax, "CLIP-B32-LP", "CLIP-B16-LP",
                s["CLIP-B32-LP"], s["CLIP-B16-LP"], "all images; success = clean correct and fooled (Eq. 13 numerator)")
    t = pd.DataFrame(out)
    prim = t.family.str.startswith("primary")
    t["p_holm_primary"] = np.nan
    order = t[prim].p_exact.sort_values().index
    m, running = len(order), 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * t.loc[j, "p_exact"]))
        t.loc[j, "p_holm_primary"] = running
    return t


def transfer_matrix(tr: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (rmax, arc, patch, src, tgt), g in tr.groupby(["r_max", "arc_deg", "patch", "source", "target"]):
        base = g[g.target_clean_correct]
        k, m = int(base.fooled.sum()), len(base)
        lo, hi = wilson(k, m)
        gs = base[base.source_success]
        ks, ms = int(gs.fooled.sum()), len(gs)
        out.append({"r_max": rmax, "arc_deg": arc, "patch": patch, "source": src, "target": tgt,
                    "N_target_clean_correct": m, "N_fooled": k, "transfer_rate": k / m if m else np.nan,
                    "wilson_lo": lo, "wilson_hi": hi, "N_source_success": ms, "N_fooled_given_source_success": ks,
                    "transfer_rate_given_source_success": ks / ms if ms else np.nan})
    t = pd.DataFrame(out)
    t["_s"], t["_t"] = t.source.map(MODELS.index), t.target.map(MODELS.index)
    return t.sort_values(["r_max", "arc_deg", "_s", "_t"]).drop(columns=["_s", "_t"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def pct(v) -> str:
    return "  n/a" if pd.isna(v) else f"{100 * v:5.1f}%"


def fmt_p(p: float) -> str:
    return f"{p:.2e}" if p < 1e-3 else f"{p:.4f}"


def report(met: pd.DataFrame, tests: pd.DataFrame, tm: pd.DataFrame, acc: pd.DataFrame, n_images: int) -> str:
    L = []
    L.append(f"Exp 3 - N = {n_images} balanced GTSRB test images ({N_CLASSES} classes x {PER_CLASS}), 3 trained models")
    L.append("")
    L.append("Full GTSRB test accuracy (12,630 images)")
    for r in acc.itertuples():
        L.append(f"  {r.model:16s} {100 * r.test_acc_full_12630:6.2f}%")
    L.append("")
    L.append("Table A - clean accuracy on the subset (all models are 100% flat by construction)")
    L.append(f"  {'model':16s} " + " ".join(f"{('flat' if a == 0 else f'{a:g}deg'):>8s}" for a in [0.0] + ARCS))
    c = met[met.condition.str.startswith("clean")]
    for m in MODELS:
        L.append(f"  {m:16s} " + " ".join(f"{pct(c[(c.model == m) & (c.arc_deg == a)].accuracy.iloc[0]):>8s}"
                                            for a in [0.0] + ARCS))
    for rmax in R_VALUES:
        L.append("")
        L.append(f"Table B - ASR (conditional), r_max = {rmax:g} px   [Wilson 95% | bootstrap 95%]")
        a_ = met[met.r_max == rmax]
        for m in MODELS:
            flat = a_[(a_.model == m) & (a_.condition == "fipatch_flat")].iloc[0]
            L.append(f"  {m:16s} flat            {pct(flat.ASR_cond)}  [{pct(flat.wilson_lo)},{pct(flat.wilson_hi)} |"
                     f"{pct(flat.boot_lo)},{pct(flat.boot_hi)}]  ({int(flat.N_success)}/{int(flat.N_untriggered_correct)})")
            for cond, lab in [("fipatch_flat2curved", "flat->curved"), ("fipatch_curved", "aware       ")]:
                for arc in ARCS:
                    r = a_[(a_.model == m) & (a_.condition == cond) & (a_.arc_deg == arc)].iloc[0]
                    L.append(f"  {'':16s} {lab} {arc:3.0f} {pct(r.ASR_cond)}  [{pct(r.wilson_lo)},{pct(r.wilson_hi)} |"
                             f"{pct(r.boot_lo)},{pct(r.boot_hi)}]  ({int(r.N_success)}/{int(r.N_untriggered_correct)})")
    L.append("")
    L.append("Table C - exact McNemar tests (two-sided). only_a / only_b = discordant pairs;")
    L.append("          diff = rate_b - rate_a with a paired bootstrap 95% CI; Holm across the 6 primary tests")
    for fam, g in tests.groupby("family", sort=False):
        L.append(f"  {fam}")
        for r in g.itertuples():
            holm = "" if pd.isna(r.p_holm_primary) else f"  Holm p = {fmt_p(r.p_holm_primary)}"
            L.append(f"    {r.model:16s} r<={r.r_max:g}  {r.a} {pct(r.rate_a)} vs {r.b} {pct(r.rate_b)}  "
                     f"diff {100 * r.diff_b_minus_a:+5.1f} pp [{100 * r.diff_boot_lo:+.1f}, {100 * r.diff_boot_hi:+.1f}]  "
                     f"n={r.n_pairs} only_a={r.only_a} only_b={r.only_b}  p = {fmt_p(r.p_exact)}{holm}")
    L.append("")
    L.append("Table D - cross-model transfer: % of images fooled on the target (target clean-correct), rows = source")
    for (rmax, arc), g in tm.groupby(["r_max", "arc_deg"], sort=False):
        L.append(f"  r_max = {rmax:g} px, {'flat patch on flat sign' if arc == 0 else 'curvature-aware 90deg patch on 90deg cylinder'}")
        head = "source \\ target"
        L.append(f"    {head:16s} " + " ".join(f"{t:>13s}" for t in MODELS))
        for s in MODELS + ([CONTROL] if (g.source == CONTROL).any() else []):
            row = g[g.source == s].set_index("target")
            lab = "random (control)" if s == CONTROL else s
            L.append(f"    {lab:16s} " + " ".join(f"{pct(row.loc[t, 'transfer_rate']):>13s}" for t in MODELS))
    txt = "\n".join(L)
    return txt


def model_accuracy() -> pd.DataFrame:
    files = {"ResNet50-GTSRB": "resnet50_gtsrb.json", "CLIP-B32-LP": "clip_linear_probe.json",
             "CLIP-B16-LP": "clip_vitb16_linear_probe.json"}
    rows = []
    for m, f in files.items():
        d = json.loads((CKPT_DIR / f).read_text())
        rows.append({"model": m, "test_acc_full_12630": d["test_acc_full_12630"],
                     "zero_shot_same_backbone_test_acc": d.get("zero_shot_test_acc_full_12630"),
                     "n_train": d["n_train"], "n_val": d["n_val"], "final_val_acc": d["final_val_acc"],
                     "seed": d["seed"], "checkpoint_meta": f})
    return pd.DataFrame(rows)


def finalize(out: Path, items: list[dict] | None = None) -> tuple:
    rows = read_jsonl(out / "raw" / "rows.jsonl")
    df = pd.DataFrame(rows)
    keep = None if items is None else {i["idx"] for i in items}
    if keep is not None:
        df = df[df.idx.isin(keep)]
    tr = pd.DataFrame(read_jsonl(out / "raw" / "transfer.jsonl"))
    met, tests, tm, acc = metrics(df), paired_tests(df), transfer_matrix(tr), model_accuracy()
    rc_rows = read_jsonl(out / "raw" / "random_control.jsonl")
    if rc_rows and items is None:
        rc = pd.DataFrame(rc_rows)
        if rc.idx.nunique() == n_img_total(df):
            tm = pd.concat([tm, control_table(rc)], ignore_index=True)
    n_img = df.idx.nunique()
    txt = report(met, tests, tm, acc, n_img)
    diag = tr[tr.source == tr.target]
    agree = int((diag.pred == diag.logged_pred_if_diag).sum())
    txt += (f"\n\nConsistency: re-rendering each model's own saved patch reproduces the logged prediction "
            f"for {agree}/{len(diag)} renders.")
    return df, met, tests, tm, acc, txt


def n_img_total(df: pd.DataFrame) -> int:
    return df.idx.nunique()


def write_outputs(out: Path, df, met, tests, tm, acc, txt, final: bool) -> None:
    d = out if final else out / "progress"
    d.mkdir(parents=True, exist_ok=True)
    sfx = "" if final else "_partial"
    flat_df = df.drop(columns=["params"]).copy()
    flat_df[["cx", "cy", "r", "R", "G", "B", "alpha_"]] = pd.DataFrame(
        df["params"].apply(lambda p: p if isinstance(p, list) else [np.nan] * 7).tolist(), index=df.index)
    atomic_write_text(d / f"per_image{sfx}.csv", flat_df.drop(columns=["alpha_"]).to_csv(index=False))
    atomic_write_text(d / f"metrics{sfx}.csv", met.to_csv(index=False))
    atomic_write_text(d / f"mcnemar{sfx}.csv", tests.to_csv(index=False))
    atomic_write_text(d / f"transfer_matrix{sfx}.csv", tm.to_csv(index=False))
    atomic_write_text(d / (f"stats_summary.txt" if final else "stats_summary_partial.txt"), txt + "\n")
    if final:
        atomic_write_text(out / "model_test_accuracy.csv", acc.to_csv(index=False))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--finalize", action="store_true", help="only recompute statistics from saved rows")
    ap.add_argument("--random-control", action="store_true", help="random-patch control for the transfer matrix")
    ap.add_argument("--limit", type=int, default=None, help="first N images only (timing tests)")
    ap.add_argument("--out", type=Path, default=EXP3_DIR, help="output directory (timing tests)")
    a = ap.parse_args()
    out = a.out
    if a.random_control:
        run_random_control(out)
        a.finalize = True
    if a.finalize:
        res = finalize(out)
        write_outputs(out, *res, final=True)
        print(res[-1])
        return

    repro.set_seed(BASE_SEED)
    device = repro.get_device()
    (out / "raw").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    models = load_trained_models(device)
    print(f"models loaded in {time.time() - t0:.0f}s: " + ", ".join(m.name for m in models), flush=True)
    items = get_subset(models, out)
    if a.limit:
        items = items[:a.limit]
    fluo = FluorescenceConfig()

    rows_path, tr_path = out / "raw" / "rows.jsonl", out / "raw" / "transfer.jsonl"
    done = repair(rows_path, read_jsonl(rows_path), lambda r: (r["idx"], r["r_max"], r["model"]), ROWS_PER_UNIT)
    tr_done = repair(tr_path, read_jsonl(tr_path), lambda r: r["idx"],
                     len(R_VALUES) * len(MODELS) ** 2 * len(TRANSFER_PATCHES))
    if done:
        print(f"resuming: {len(done)} (image, r_max, model) units and {len(tr_done)} transfer images already done")
    unit_rows = {}
    for r in read_jsonl(rows_path):
        unit_rows.setdefault(r["idx"], []).append(r)

    total = len(items) * len(R_VALUES) * len(models)
    k, t_run, n_new = len(done), time.time(), 0
    for i, item in enumerate(items):
        todo = [(rmax, m) for rmax in R_VALUES for m in models if (item["idx"], rmax, m.name) not in done]
        if todo or item["idx"] not in tr_done:
            A, method, scenes = build_scenes(item, fluo)
            for rmax, m in todo:
                t = time.time()
                rows = evaluate_unit(m, item, A, method, scenes, replace(PSOConfig(), r_max=rmax), fluo)
                append(rows_path, rows)
                unit_rows.setdefault(item["idx"], []).extend(rows)
                k, n_new = k + 1, n_new + 1
                fl = next(x for x in rows if x["condition"] == "fipatch_flat")
                aw = "".join("X" if not x["correct"] else "." for x in rows if x["condition"] == "fipatch_curved")
                xf = "".join("X" if not x["correct"] else "." for x in rows if x["condition"] == "fipatch_flat2curved")
                eta = (time.time() - t_run) / n_new * (total - k) / 3600
                print(f"[{k}/{total}] img {i + 1:3d} #{item['idx']:5d} r<={rmax:g} {m.name:15s} "
                      f"flat:{'X' if not fl['correct'] else '.'} q={fl['queries']:4d} | aware {aw} | xfer {xf} | "
                      f"{time.time() - t:4.0f}s | elapsed {(time.time() - t0) / 60:5.1f} min | ETA {eta:4.1f} h",
                      flush=True)
            if item["idx"] not in tr_done:
                append(tr_path, transfer_rows(models, item, scenes, unit_rows[item["idx"]]))
                tr_done.add(item["idx"])
        if (i + 1) % CHECKPOINT_EVERY == 0 and todo:
            try:
                res = finalize(out, items[:i + 1])
                write_outputs(out, *res, final=False)
                atomic_write_text(out / "progress" / "progress.json", json.dumps({
                    "images_done": i + 1, "images_total": len(items), "units_done": k, "units_total": total,
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "elapsed_min": round((time.time() - t0) / 60, 1)}, indent=2))
                print(f"  checkpoint: {i + 1} images -> progress/", flush=True)
            except Exception as e:  # never let a reporting error stop the run; raw rows are safe
                print(f"  checkpoint stats skipped: {e!r}", flush=True)

    res = finalize(out, items)
    write_outputs(out, *res, final=True)
    cfg = {"experiment": "exp3_scale", "base_seed": BASE_SEED, "select_seed": SELECT_SEED,
           "n_classes": N_CLASSES, "per_class": PER_CLASS, "n_images": len(items), "r_max_values": R_VALUES,
           "arcs": [0.0] + ARCS, "pso": PSOConfig().__dict__, "fluorescence": fluo.__dict__,
           "renderer": "curved_warp.CurvedScene (Exp 2)", "transfer_patches": TRANSFER_PATCHES,
           "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED, "type": "percentile, images resampled"},
           "models": {m.name: m.meta for m in models}, "runtime_s_this_session": round(time.time() - t0, 1)}
    atomic_write_text(out / "run_config.json", json.dumps(cfg, indent=2, default=str))
    print(res[-1])
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
