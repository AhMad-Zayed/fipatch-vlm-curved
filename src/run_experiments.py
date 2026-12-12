"""FIPatch evaluation pipeline, Exp 2 (headline): 3 models x clean / flat / curved FIPatch.

    python -m src.run_experiments --mode sanity   # 5 images, r_max = 15  -> results/exp2_refined/sanity/
    python -m src.run_experiments --mode full     # 50 images, r_max sweep -> results/exp2_refined/
    python -m src.validity                        # clean accuracy vs curvature, Exp 1 vs Exp 2 renderer
    python -m src.plots                           # figures and grids from results/exp2_refined/*.csv

Models: ResNet50-GTSRB (trained), CLIP-LP (frozen CLIP ViT-B/32 + linear head trained on GTSRB),
CLIP-ZS (zero-shot). Images: exactly the 50-image subset of Exp 1 (results/exp1_initial/subset.csv).

Conditions per image, model and radius cap r_max (arc in {15, 30, 45, 60, 90} deg):
  clean_flat              untriggered, flat sign
  fipatch_flat            FIPatch optimised and evaluated on the flat sign
  clean_curved            untriggered, sign on a cylinder
  fipatch_curved          FIPatch optimised through the cylinder scene (curvature-aware)
  fipatch_flat2curved     the flat-optimised patch parameters, rendered on the cylinder

Curved views come from curved_warp.CurvedScene (Exp 2): ink applied in flat sign space,
warped with the surface, then ambient shading and fluorescent glow both scaled by cos t in
one radiometric step with constant (not replicated) borders.

ASR (Eq. 13): ASR = (1/N) * sum 1[F(x_untriggered) = y  and  F(x_triggered) != y].
The untriggered input of a curved condition is the clean sign on the same cylinder.
Reported with the paper's denominator N (ASR_eq13) and conditional on the untriggered
input being correct (ASR_cond, with a Wilson 95% interval).

Raw rows are appended to <out>/raw/rows.jsonl after every (image, model, r_max), in one
fsynced write, so an interrupted run resumes where it stopped (a truncated line or a
half-written unit is dropped on resume and recomputed; the original file is backed up).
After every finished model run, <out>/partial/ holds per_image_partial.csv,
metrics_partial.csv and progress.json, written atomically. Exp 1 (ResNet + CLIP-ZS, legacy renderer) is
archived with its exact source in results/exp1_initial/.
"""
from __future__ import annotations

from . import repro

import argparse
import json
import math
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .curved_warp import CURVATURE_ANGLES, CurvedScene
from .fipatch_core import REF_SIZE, FluorescenceConfig, PSOConfig, fipatch_attack, localize_sign
from .models import GTSRB_CLASSES, RESULTS_DIR, gtsrb, load_models, to_canonical

EXP1_DIR = RESULTS_DIR / "exp1_initial"
EXP2_DIR = RESULTS_DIR / "exp2_refined"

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


def build_scenes(item: dict, fluo: FluorescenceConfig):
    """Localization and one CurvedScene per arc (0 = flat) for an image; shared by all
    models and radius caps, so every model sees exactly the same clean views."""
    A, method = localize_sign(item["x"])
    scenes = {0.0: CurvedScene(item["x"], A, 0.0, fluo)}
    scenes.update({a: CurvedScene(item["x"], A, a, fluo) for a in ARCS})
    return A, method, scenes


def evaluate_image(model, item: dict, A, method: str, scenes: dict, pso: PSOConfig, fluo: FluorescenceConfig):
    x, y = item["x"], item["y"]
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
            r.update({"search_success": attack.success if cond != "fipatch_flat2curved" else None,
                      "queries": attack.queries, "restarts_used": attack.restarts_used, "loss": attack.loss,
                      "r_px32": rad, "area_frac": math.pi * rad ** 2 / REF_SIZE ** 2,
                      "alpha": al, "R": round(R), "G": round(G), "B": round(B),
                      "cx": cx, "cy": cy, "seconds": secs})
        return r

    t = time.time()
    flat = fipatch_attack(x, y, model.predict_log_proba, A, scene=scenes[0.0], pso=pso, fluo=fluo, seed=seed)
    t_flat = time.time() - t
    batch = [scenes[0.0].render(None), flat.adv_view]
    meta = [("clean_flat", 0.0, None, None), ("fipatch_flat", 0.0, flat, t_flat)]
    images["clean_0"], images["adv_0"] = batch[0], flat.adv_view
    for arc in ARCS:
        sc = scenes[arc]
        t = time.time()
        cur = fipatch_attack(x, y, model.predict_log_proba, A, scene=sc, pso=pso, fluo=fluo, seed=seed)
        secs = time.time() - t
        xc, xt = sc.render(None), sc.render(flat.params)   # transfer: flat parameters, bent with the surface
        batch += [xc, cur.adv_view, xt]
        meta += [("clean_curved", arc, None, None), ("fipatch_curved", arc, cur, secs),
                 ("fipatch_flat2curved", arc, flat, None)]
        images[f"clean_{arc:g}"], images[f"adv_{arc:g}"], images[f"xfer_{arc:g}"] = xc, cur.adv_view, xt
    # Final, independent predictions on every image (one batch per image/model/r_max),
    # always on full renders.
    probs = model.predict_proba(np.stack(batch))
    rows = [row(cond, arc, p, att, secs) for (cond, arc, att, secs), p in zip(meta, probs)]
    return rows, images


def load_subset(path: Path) -> list[dict]:
    """The fixed image subset (same images as Exp 1)."""
    ds = gtsrb("test")
    sub = pd.read_csv(path)
    items = []
    for r in sub.itertuples():
        pil, y = ds[int(r.idx)]
        assert y == int(r.y) and Path(ds._samples[int(r.idx)][0]).name == r.file, f"subset mismatch at {r.idx}"
        items.append({"idx": int(r.idx), "file": r.file, "y": y, "x": to_canonical(pil), "size": pil.size})
    return items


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

    lines.append("Table 1 - Clean baseline on the fixed 50-image subset (selected in Exp 1 with ResNet50 + CLIP-ZS)")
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


ROWS_PER_UNIT = 2 + 3 * len(ARCS)  # clean_flat, fipatch_flat, then clean/aware/transfer per arc


def _jdump(r: dict) -> str:
    return json.dumps(r, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file + fsync + rename, so a crash never leaves a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_unit(rows_path: Path, rows: list[dict]) -> None:
    """Append one finished (image, model, r_max) unit in a single write, flushed to disk."""
    with rows_path.open("a", encoding="utf-8") as f:
        f.write("".join(_jdump(r) + "\n" for r in rows))
        f.flush()
        os.fsync(f.fileno())


def load_done(rows_path: Path) -> set:
    """Completed units in rows.jsonl. A truncated last line or a unit with fewer than
    ROWS_PER_UNIT rows (crash mid-write) is dropped: the file is backed up and rewritten
    with complete units only, and the dropped units are recomputed."""
    if not rows_path.exists():
        return set()
    lines = rows_path.read_text(encoding="utf-8").splitlines()
    parsed, bad = [], 0
    for l in lines:
        try:
            parsed.append(json.loads(l))
        except json.JSONDecodeError:
            bad += 1
    count: dict = {}
    for r in parsed:
        key = (r["idx"], r["model"], r["r_max"])
        count[key] = count.get(key, 0) + 1
    done = {k for k, n in count.items() if n == ROWS_PER_UNIT}
    partial = set(count) - done
    if bad or partial:
        backup = rows_path.with_name(f"rows.jsonl.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        rows_path.replace(backup)
        atomic_write_text(rows_path, "".join(_jdump(r) + "\n" for r in parsed
                                             if (r["idx"], r["model"], r["r_max"]) in done))
        print(f"repaired {rows_path.name}: dropped {bad} unparsable line(s) and {len(partial)} incomplete "
              f"unit(s) {sorted(partial)}; original kept as {backup.name}")
    return done


def collect(rows_path: Path, items: list[dict], r_values: list[float]) -> pd.DataFrame:
    df = pd.DataFrame([json.loads(l) for l in rows_path.read_text(encoding="utf-8").splitlines()])
    keep = {it["idx"] for it in items}
    df = df[df.idx.isin(keep) & df.r_max.isin(r_values)].copy()
    df.loc[df.condition == "fipatch_flat2curved", "search_success"] = np.nan
    return df


def write_snapshot(out: Path, rows_path: Path, items, r_values, k: int, total: int, t0: float) -> None:
    """Intermediate results after every finished model run: per-image rows, metrics over
    what is done so far, and a progress file. All writes are atomic."""
    snap = out / "partial"
    snap.mkdir(exist_ok=True)
    df = collect(rows_path, items, r_values)
    atomic_write_text(snap / "per_image_partial.csv", df.to_csv(index=False))
    try:
        atomic_write_text(snap / "metrics_partial.csv", summarize(df).to_csv(index=False))
    except Exception as e:  # partial data can be too thin for some groupings; raw rows are still safe
        print(f"  (partial metrics skipped: {e!r})")
    units = df.groupby(["model", "r_max"]).idx.nunique()
    atomic_write_text(snap / "progress.json", json.dumps({
        "units_done": k, "units_total": total, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "session_elapsed_min": round((time.time() - t0) / 60, 1),
        "images_done_per_model_rmax": {f"{m} r<={r:g}": int(n) for (m, r), n in units.items()},
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sanity", "full"], default="full")
    ap.add_argument("--limit", type=int, default=None, help="only the first N subset images (timing tests)")
    a = ap.parse_args()
    repro.set_seed(BASE_SEED)
    device = repro.get_device()
    sanity = a.mode == "sanity"
    out = EXP2_DIR / "sanity" if sanity else EXP2_DIR
    vis = (out / "visuals") if sanity else (EXP2_DIR / "visuals" / "per_image")
    raw = out / "raw"
    vis.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    fluo = FluorescenceConfig()
    r_values = [R_MAX_HEADLINE] if sanity else R_MAX_SWEEP

    t0 = time.time()
    models = load_models(device)
    print(f"models loaded in {time.time() - t0:.0f}s: " + ", ".join(m.name for m in models))
    subset_src = (EXP1_DIR / "sanity" / "subset.csv") if sanity else (EXP1_DIR / "subset.csv")
    items = load_subset(subset_src)
    if a.limit:
        items = items[:a.limit]
    pd.read_csv(subset_src).to_csv(out / "subset.csv", index=False)

    # Clean-flat check of every model on the fixed subset (Exp 1 selected it with ResNet + CLIP-ZS).
    chk = []
    for it in items:
        rec = {"idx": it["idx"], "class_id": it["y"], "class_name": GTSRB_CLASSES[it["y"]]}
        for m in models:
            p = m.predict_proba(it["x"][None])[0]
            rec[f"{m.tag}_pred"] = GTSRB_CLASSES[int(p.argmax())]
            rec[f"{m.tag}_correct"] = int(p.argmax()) == it["y"]
            rec[f"{m.tag}_p_true"] = float(p[it["y"]])
        chk.append(rec)
    chk = pd.DataFrame(chk)
    chk.to_csv(out / "subset_clean_check.csv", index=False)
    for m in models:
        bad = chk[~chk[f"{m.tag}_correct"]]
        print(f"  clean flat on subset: {m.name:15s} {len(chk) - len(bad)}/{len(chk)} correct"
              + ("" if bad.empty else "  wrong: " + ", ".join(f"#{r.idx} {r.class_name} -> {r[m.tag + '_pred']}"
                                                         for _, r in bad.iterrows())))

    rows_path = raw / "rows.jsonl"
    done = load_done(rows_path)
    if done:
        print(f"resuming: {len(done)} (image, model, r_max) units already done")

    total = len(items) * len(models) * len(r_values)
    k = 0
    for rmax in r_values:
        pso = replace(PSOConfig(), r_max=rmax)
        for i, item in enumerate(items):
            todo = [m for m in models if (item["idx"], m.name, rmax) not in done]
            k += len(models) - len(todo)
            if not todo:
                continue
            A, method, scenes = build_scenes(item, fluo)
            for m in todo:
                k += 1
                t = time.time()
                rows, ims = evaluate_image(m, item, A, method, scenes, pso, fluo)
                append_unit(rows_path, rows)
                write_snapshot(out, rows_path, items, r_values, k, total, t0)
                if rmax == R_MAX_HEADLINE:
                    save_panel(vis / f"{i:02d}_idx{item['idx']}_{m.tag}.png", item, m.name, ims, rows, ARCS)
                fa = next(x for x in rows if x["condition"] == "fipatch_flat")
                cur = "".join("X" if not x["correct"] else "." for x in rows if x["condition"] == "fipatch_curved")
                xf = "".join("X" if not x["correct"] else "." for x in rows if x["condition"] == "fipatch_flat2curved")
                print(f"[{k}/{total}] r<={rmax:g} #{item['idx']:5d} {short(item['y']):>10} {m.name:15s} "
                      f"flat:{'X' if not fa['correct'] else '.'} q={fa['queries']:4d} r={fa['r_px32']:4.1f} | "
                      f"aware {cur} | xfer {xf} | {time.time() - t:4.0f}s | elapsed {(time.time() - t0) / 60:5.1f} min",
                      flush=True)

    df = collect(rows_path, items, r_values)
    df.to_csv(out / ("sanity_per_image.csv" if sanity else "per_image.csv"), index=False)
    summ = summarize(df)
    summ.to_csv(out / ("sanity_metrics.csv" if sanity else "metrics.csv"), index=False)
    cfg = {"experiment": "exp2_refined", "mode": a.mode, "base_seed": BASE_SEED, "pso": PSOConfig().__dict__,
           "r_max_values": r_values, "fluorescence": fluo.__dict__, "arcs": ARCS,
           "subset_source": str(subset_src.relative_to(RESULTS_DIR.parent)), "n_images": len(items),
           "renderer": "curved_warp.CurvedScene (constant border = mean 1-px frame colour; "
                       "L = clip(L(B_w) * G_w * cos t))",
           "models": {m.name: m.meta for m in models},
           "runtime_s_this_session": round(time.time() - t0, 1)}
    (out / ("sanity_config.json" if sanity else "run_config.json")).write_text(json.dumps(cfg, indent=2, default=str))
    txt = print_tables(summ)
    (out / ("sanity_tables.txt" if sanity else "tables.txt")).write_text(txt)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
