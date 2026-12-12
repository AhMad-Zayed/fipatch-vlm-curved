"""FIPatch evaluation pipeline: clean / flat FIPatch / curved FIPatch for ResNet50 and CLIP.

    python -m src.run_experiments --mode sanity   # 5 images, r_max = 15  -> results/sanity/
    python -m src.run_experiments --mode full     # 50 images, r_max sweep -> results/
    python -m src.plots                           # figures and grids from results/*.csv

Conditions per image, model and radius cap r_max (arc in {15, 30, 45, 60, 90} deg):
  clean_flat              untriggered, flat sign
  fipatch_flat            FIPatch optimised and evaluated on the flat sign (reproduction / VLM transfer)
  clean_curved            untriggered, sign on a cylinder
  fipatch_curved          FIPatch optimised through the cylinder model (curvature-aware)
  fipatch_flat2curved     the flat-optimised patch, viewed on the cylinder (no re-optimisation)

ASR (Eq. 13): ASR = (1/N) * sum 1[F(x_untriggered) = y  and  F(x_triggered) != y].
The untriggered input of a curved condition is the clean sign on the same cylinder.
Reported with the paper's denominator N (ASR_eq13) and conditional on the untriggered
input being correct (ASR_cond, with a Wilson 95% interval).

Raw rows are appended to results/raw/rows.jsonl after every (image, model, r_max), so an
interrupted run resumes where it stopped.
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

from .curved_warp import CURVATURE_ANGLES, get_warp
from .fipatch_core import REF_SIZE, FluorescenceConfig, PSOConfig, fipatch_attack, localize_sign
from .models import (CANON_SIZE, GTSRB_CLASSES, RESULTS_DIR, CLIPZeroShot, ResNetGTSRB,
                     gtsrb, to_canonical)

BASE_SEED = 2025
MIN_SIDE = 40  # px; excludes the tiniest, blurriest GTSRB crops
SANITY_CLASSES = [14, 1, 17, 33, 13]                       # stop, 30, no entry, turn right, yield
FULL_CLASSES = [14, 1, 2, 17, 33, 38, 13, 18, 25, 12]      # fixed a priori; 5 images each
BACKUP_CLASSES = [35, 4, 11, 40, 3, 9]                      # fixed order: ahead only, 70, right-of-way, roundabout, 60, no passing
ARCS = [a for a in CURVATURE_ANGLES if a > 0]
R_MAX_HEADLINE = 15.0
R_MAX_SWEEP = [15.0, 3.0, 5.0, 7.0]                         # headline first

SHORT = {14: "stop", 1: "30", 2: "50", 17: "no entry", 33: "turn right", 38: "keep right",
         13: "yield", 18: "caution", 25: "road work", 12: "priority", 35: "ahead only", 4: "70",
         11: "right-of-way", 40: "roundabout", 3: "60", 9: "no passing"}


def short(c: int) -> str:
    return SHORT.get(c, GTSRB_CLASSES[c])


def select_images(models, classes: list[int], per_class: int, seed: int,
                  backups: list[int] = ()) -> tuple[list[dict], list[dict]]:
    """Per class, sample `per_class` test images from those with min side >= MIN_SIDE px
    that every model classifies correctly when clean and flat. Each class has its own
    seeded shuffle, so one class's outcome never changes another's sample. A class that
    cannot supply `per_class` eligible images is dropped whole (keeping the subset
    balanced) and replaced by the next class of the fixed `backups` list.
    Returns (picked images, per-class selection log)."""
    ds = gtsrb("test")
    picked, log = [], []
    queue, backups = list(classes), list(backups)
    while queue:
        c = queue.pop(0)
        rng = np.random.default_rng(np.random.SeedSequence([seed, c]))
        idx = [i for i, (p, y) in enumerate(ds._samples) if y == c]
        rng.shuffle(idx)
        got, scanned, big, ok = [], 0, 0, {m.name: 0 for m in models}
        for i in idx:
            pil, y = ds[i]
            scanned += 1
            if min(pil.size) < MIN_SIDE:
                continue
            big += 1
            x = to_canonical(pil)
            preds = [int(m.predict_proba(x[None])[0].argmax()) for m in models]
            for m, p in zip(models, preds):
                ok[m.name] += p == y
            if all(p == y for p in preds):
                got.append({"idx": i, "file": Path(ds._samples[i][0]).name, "y": y, "x": x, "size": pil.size})
                if len(got) == per_class:
                    break
        filled = len(got) == per_class
        log.append({"class_id": c, "class_name": GTSRB_CLASSES[c], "selected": len(got), "filled": filled,
                    "scanned": scanned, "of": len(idx), "eligible_size": big,
                    **{f"correct_{k}": v for k, v in ok.items()}})
        note = "" if filled else "  -> DROPPED, " + (f"replaced by class {backups[0]}" if backups else "no backup left")
        print(f"  class {c:2d} ({short(c)}): {len(got)}/{per_class} after scanning {scanned} of {len(idx)} "
              f"(correct among size-eligible: " + ", ".join(f"{k} {v}/{big}" for k, v in ok.items()) + ")" + note)
        if filled:
            picked += got
        elif backups:
            queue.append(backups.pop(0))
    return picked, log


def image_seed(idx: int) -> np.random.SeedSequence:
    # Same initial swarms for every condition, model and r_max of one image (paired design).
    return np.random.SeedSequence([BASE_SEED, idx])


def evaluate_image(model, item: dict, arcs: list[float], pso: PSOConfig, fluo: FluorescenceConfig):
    x, y = item["x"], item["y"]
    A, method = localize_sign(x)
    seed = image_seed(item["idx"])
    images = {}

    def row(cond, arc, probs, attack=None, secs=None):
        pred = int(probs.argmax())
        r = {"idx": item["idx"], "file": item["file"], "class_id": y, "class_name": GTSRB_CLASSES[y],
             "model": model.name, "r_max": pso.r_max, "condition": cond, "arc_deg": arc, "pred": pred,
             "pred_name": GTSRB_CLASSES[pred], "p_true": float(probs[y]), "p_pred": float(probs[pred]),
             "correct": pred == y, "mask_method": method, "mask_frac": float(A.mean())}
        if attack is not None:
            cx, cy, rad, R, G, B, al = (float(v) for v in attack.params)
            r.update({"search_success": attack.success, "queries": attack.queries,
                      "restarts_used": attack.restarts_used, "loss": attack.loss,
                      "r_px32": rad, "area_frac": math.pi * rad ** 2 / REF_SIZE ** 2,
                      "alpha": al, "R": round(R), "G": round(G), "B": round(B),
                      "cx": cx, "cy": cy, "seconds": secs})
        return r

    t = time.time()
    flat = fipatch_attack(x, y, model.predict_log_proba, A, pso=pso, fluo=fluo, seed=seed)
    t_flat = time.time() - t
    batch = [x, flat.adv_view]
    meta = [("clean_flat", 0.0, None, None), ("fipatch_flat", 0.0, flat, t_flat)]
    images["clean_0"], images["adv_0"] = x, flat.adv_view
    for arc in arcs:
        warp = get_warp(CANON_SIZE, CANON_SIZE, arc)
        t = time.time()
        cur = fipatch_attack(x, y, model.predict_log_proba, A, post=warp, pso=pso, fluo=fluo, seed=seed)
        secs = time.time() - t
        xc, xt = warp(x), warp(flat.adv_texture)
        batch += [xc, cur.adv_view, xt]
        meta += [("clean_curved", arc, None, None), ("fipatch_curved", arc, cur, secs),
                 ("fipatch_flat2curved", arc, flat, None)]
        images[f"clean_{arc:g}"], images[f"adv_{arc:g}"], images[f"xfer_{arc:g}"] = xc, cur.adv_view, xt
    # Final, independent predictions on every image (one batch per image/model/r_max),
    # always on full-image renders.
    probs = model.predict_proba(np.stack(batch))
    rows = [row(cond, arc, p, att, secs) for (cond, arc, att, secs), p in zip(meta, probs)]
    for r in rows:  # transfer rows reuse the flat search: its outcome says nothing about the curved view
        if r["condition"] == "fipatch_flat2curved":
            r["search_success"] = None
    return rows, images


def save_panel(path: Path, item: dict, model_name: str, images: dict, rows: list[dict], arcs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by = {(r["condition"], r["arc_deg"]): r for r in rows}
    cols = [0.0] + list(arcs)
    fig, ax = plt.subplots(2, len(cols), figsize=(2.5 * len(cols), 5.8))
    for j, arc in enumerate(cols):
        flat = arc == 0
        for i, (kind, cond) in enumerate([("clean", "clean_flat" if flat else "clean_curved"),
                                          ("adv", "fipatch_flat" if flat else "fipatch_curved")]):
            r = by[(cond, arc)]
            a = ax[i, j]
            a.imshow(images[f"{kind}_{arc:g}"])
            a.set_xticks([]); a.set_yticks([])
            label = ("Clean" if kind == "clean" else "FIPatch") + (" flat" if flat else f" curved {arc:g}°")
            a.set_title(f"{label}\n{short(r['pred'])}  p={r['p_pred']:.2f}  (p_y={r['p_true']:.2f})",
                        fontsize=8.5, color="#1a7f37" if r["correct"] else "#cf222e")
    fig.suptitle(f"{model_name} | GTSRB test #{item['idx']} | true: {GTSRB_CLASSES[item['y']]} | "
                 f"r_max = {rows[0]['r_max']:g} px", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, r_max, condition, arc): accuracy / confidence for clean
    conditions (independent of r_max, reported once), Eq. 13 ASR for attacked ones."""
    out = []
    for model, dm in df.groupby("model", sort=False):
        one = dm[dm.r_max == dm.r_max.iloc[0]]
        clean = {a: one[one.condition.isin(["clean_flat", "clean_curved"]) & (one.arc_deg == a)].set_index("idx")
                 for a in one.arc_deg.unique()}
        for arc, g in clean.items():
            out.append({"model": model, "r_max": np.nan, "condition": g.condition.iloc[0], "arc_deg": arc,
                        "N": len(g), "accuracy": g.correct.mean(),
                        "mean_clean_conf_true": g.p_true.mean(), "median_clean_conf_true": g.p_true.median(),
                        "mean_top1_conf": g.p_pred.mean()})
        att = dm[dm.condition.str.startswith("fipatch")]
        for (rmax, cond, arc), g in att.groupby(["r_max", "condition", "arc_deg"], sort=False):
            g = g.set_index("idx")
            n = len(g)
            untri_ok = clean[arc].loc[g.index, "correct"]
            hit = untri_ok & ~g.correct
            k, m = int(hit.sum()), int(untri_ok.sum())
            lo, hi = wilson(k, m)
            out.append({"model": model, "r_max": rmax, "condition": cond, "arc_deg": arc, "N": n,
                        "N_untriggered_correct": m, "N_success": k,
                        "ASR_eq13": k / n, "ASR_cond": k / m if m else np.nan,
                        "ASR_cond_ci95_lo": lo, "ASR_cond_ci95_hi": hi,
                        "mean_p_true_adv": g.p_true.mean(),
                        "mean_queries": g.queries.mean(), "mean_r_px32": g.r_px32.mean(),
                        "mean_area_frac": g.area_frac.mean(),
                        "search_success_rate": (g.search_success.astype(float).mean()
                                                if cond != "fipatch_flat2curved" else np.nan)})
    s = pd.DataFrame(out)
    order = {"clean_flat": 0, "clean_curved": 1, "fipatch_flat": 2, "fipatch_curved": 3, "fipatch_flat2curved": 4}
    s["_m"] = s.model.map({m: i for i, m in enumerate(df.model.unique())})
    s["_r"] = s.r_max.map(lambda v: -1 if pd.isna(v) else R_MAX_SWEEP.index(v) if v in R_MAX_SWEEP else v)
    s["_c"] = s.condition.map(order)
    return s.sort_values(["_m", "_r", "_c", "arc_deg"]).drop(columns=["_m", "_r", "_c"]).reset_index(drop=True)


def pct(v) -> str:
    return "" if pd.isna(v) else f"{100 * v:.0f}%"


def print_tables(s: pd.DataFrame) -> str:
    lines = []
    models = list(dict.fromkeys(s.model))
    arcs = sorted(a for a in s.arc_deg.unique() if a > 0)

    lines.append("Table 1 - Clean baseline (50 images, all correct when flat by selection)")
    lines.append(f"{'model':16s} " + " ".join(f"{('flat' if a == 0 else f'{a:g}deg'):>14s}" for a in [0.0] + arcs))
    for m in models:
        c = s[(s.model == m) & s.condition.str.startswith("clean")].set_index("arc_deg")
        lines.append(f"{m:16s} " + " ".join(f"{pct(c.loc[a, 'accuracy']):>5s} p_y={c.loc[a, 'mean_clean_conf_true']:.2f}"
                                             for a in [0.0] + arcs))
    lines.append("  (accuracy, mean softmax probability of the true class)")

    for rmax in R_MAX_SWEEP:
        if rmax not in set(s.r_max.dropna()):
            continue
        lines.append("")
        lines.append(f"Table 2{'' if rmax == R_MAX_HEADLINE else 'b'} - ASR (Eq. 13, conditional) at r_max = {rmax:g} px"
                     + ("  [headline]" if rmax == R_MAX_HEADLINE else ""))
        lines.append(f"{'model':16s} {'condition':22s} {'flat':>6s} " + " ".join(f"{a:>5g}d" for a in arcs) + "   mean r")
        for m in models:
            a_ = s[(s.model == m) & (s.r_max == rmax)]
            flat = a_[a_.condition == "fipatch_flat"].iloc[0]
            for cond, lab in [("fipatch_curved", "curved (aware)"), ("fipatch_flat2curved", "flat->curved (transfer)")]:
                c = a_[a_.condition == cond].set_index("arc_deg")
                lines.append(f"{m:16s} {lab:22s} {pct(flat.ASR_cond):>6s} "
                             + " ".join(f"{pct(c.loc[a, 'ASR_cond']):>6s}" for a in arcs)
                             + f"   {(c.mean_r_px32.mean() if cond == 'fipatch_curved' else flat.mean_r_px32):.1f}")

    lines.append("")
    lines.append("Table 3 - Radius sweep: ASR (conditional) vs r_max")
    rs = [r for r in sorted(set(s.r_max.dropna()))]
    lines.append(f"{'model':16s} {'condition':28s} " + " ".join(f"{('r<=' + format(r, 'g')):>7s}" for r in rs))
    for m in models:
        for cond, arc, lab in [("fipatch_flat", 0.0, "flat"), ("fipatch_curved", 45.0, "curved aware 45deg"),
                               ("fipatch_curved", 90.0, "curved aware 90deg"),
                               ("fipatch_flat2curved", 45.0, "flat->curved 45deg"),
                               ("fipatch_flat2curved", 90.0, "flat->curved 90deg")]:
            c = s[(s.model == m) & (s.condition == cond) & (s.arc_deg == arc)].set_index("r_max")
            lines.append(f"{m:16s} {lab:28s} " + " ".join(f"{pct(c.loc[r, 'ASR_cond']) if r in c.index else '':>7s}" for r in rs))
    txt = "\n".join(lines)
    print(txt)
    return txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sanity", "full"], default="sanity")
    ap.add_argument("--limit", type=int, default=None, help="only the first N selected images (timing tests)")
    a = ap.parse_args()
    repro.set_seed(BASE_SEED)
    device = repro.get_device()
    sanity = a.mode == "sanity"
    out = RESULTS_DIR / "sanity" if sanity else RESULTS_DIR
    vis = (out / "visuals") if sanity else (RESULTS_DIR / "visuals" / "per_image")
    raw = out / "raw"
    vis.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    fluo = FluorescenceConfig()
    r_values = [R_MAX_HEADLINE] if sanity else R_MAX_SWEEP

    t0 = time.time()
    models = [ResNetGTSRB(device), CLIPZeroShot(device)]
    print(f"models loaded in {time.time() - t0:.0f}s: " + ", ".join(m.name for m in models))
    classes, per = (SANITY_CLASSES, 1) if sanity else (FULL_CLASSES, 5)
    items, sel_log = select_images(models, classes, per, BASE_SEED, [] if sanity else BACKUP_CLASSES)
    pd.DataFrame([{k: v for k, v in it.items() if k != "x"} for it in items]).to_csv(out / "subset.csv", index=False)
    pd.DataFrame(sel_log).to_csv(out / "selection_log.csv", index=False)
    if a.limit:
        items = items[:a.limit]

    rows_path = raw / "rows.jsonl"
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["idx"], r["model"], r["r_max"]))
        print(f"resuming: {len(done)} (image, model, r_max) units already done")

    total = len(items) * len(models) * len(r_values)
    k = 0
    for rmax in r_values:
        pso = replace(PSOConfig(), r_max=rmax)
        for i, item in enumerate(items):
            for m in models:
                k += 1
                if (item["idx"], m.name, rmax) in done:
                    continue
                t = time.time()
                rows, ims = evaluate_image(m, item, ARCS, pso, fluo)
                with rows_path.open("a") as f:
                    for r in rows:
                        f.write(json.dumps(r, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
                if rmax == R_MAX_HEADLINE:
                    tag = m.name.split("-")[0].lower()
                    save_panel(vis / f"{i:02d}_idx{item['idx']}_{tag}.png", item, m.name, ims, rows, ARCS)
                fa = next(x for x in rows if x["condition"] == "fipatch_flat")
                cur = "".join("X" if not x["correct"] else "." for x in rows if x["condition"] == "fipatch_curved")
                xf = "".join("X" if not x["correct"] else "." for x in rows if x["condition"] == "fipatch_flat2curved")
                el = time.time() - t0
                print(f"[{k}/{total}] r<={rmax:g} #{item['idx']:5d} {short(item['y']):>10} {m.name:15s} "
                      f"flat:{'X' if not fa['correct'] else '.'} q={fa['queries']:4d} r={fa['r_px32']:4.1f} | "
                      f"aware {cur} | xfer {xf} | {time.time() - t:4.0f}s | elapsed {el / 60:5.1f} min", flush=True)

    df = pd.DataFrame([json.loads(l) for l in rows_path.read_text().splitlines()])
    keep = {(it["idx"]) for it in items}
    df = df[df.idx.isin(keep) & df.r_max.isin(r_values)].copy()
    df.loc[df.condition == "fipatch_flat2curved", "search_success"] = np.nan  # see evaluate_image
    df.to_csv(out / ("sanity_per_image.csv" if sanity else "per_image.csv"), index=False)
    summ = summarize(df)
    summ.to_csv(out / ("sanity_metrics.csv" if sanity else "metrics.csv"), index=False)
    cfg = {"mode": a.mode, "base_seed": BASE_SEED, "backup_classes": BACKUP_CLASSES,
           "selected_classes": sorted({it["y"] for it in items}), "pso": PSOConfig().__dict__, "r_max_values": r_values,
           "fluorescence": fluo.__dict__, "arcs": ARCS, "classes": classes, "per_class": per,
           "min_side": MIN_SIDE, "n_images": len(items),
           "models": {m.name: m.meta if m.name.startswith("CLIP") else
                      {kk: v for kk, v in m.meta.items() if kk != "log"} for m in models},
           "runtime_s_this_session": round(time.time() - t0, 1)}
    (out / ("sanity_config.json" if sanity else "run_config.json")).write_text(json.dumps(cfg, indent=2, default=str))
    txt = print_tables(summ)
    (out / ("sanity_tables.txt" if sanity else "tables.txt")).write_text(txt)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
