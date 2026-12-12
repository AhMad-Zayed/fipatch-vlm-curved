"""Publication figures and image grids from results/per_image.csv and results/metrics.csv.

    python -m src.plots

Adversarial images are re-rendered deterministically from the logged patch parameters
(the same render_fipatch / CylindricalWarp code used during evaluation), so no attack
is re-run. Figures are written as PNG (200 dpi) and PDF to results/visuals/.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .curved_warp import get_warp  # noqa: E402
from .fipatch_core import localize_sign, render_fipatch  # noqa: E402
from .models import CANON_SIZE, GTSRB_CLASSES, RESULTS_DIR, gtsrb, to_canonical  # noqa: E402
from .run_experiments import short  # noqa: E402

VIS = RESULTS_DIR / "visuals"
# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLOR = {"ResNet50-GTSRB": BLUE, "CLIP-ViT-B/32": ORANGE}
MODEL_MARK = {"ResNet50-GTSRB": "o", "CLIP-ViT-B/32": "s"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight",
})


def save(fig, name: str):
    VIS.mkdir(parents=True, exist_ok=True)
    fig.savefig(VIS / f"{name}.png", dpi=200)
    fig.savefig(VIS / f"{name}.pdf")
    plt.close(fig)
    print(f"  -> visuals/{name}.png / .pdf")


def series(ax, x, y, lo, hi, color, ls, marker, label, filled=True):
    ax.fill_between(x, lo, hi, color=color, alpha=0.10, linewidth=0)
    ax.plot(x, y, color=color, ls=ls, lw=2, marker=marker, ms=7,
            mfc=color if filled else "white", mec=color, mew=1.6, label=label, clip_on=False, zorder=3)


def end_label(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8, color=INK)


def pct_axis(ax):
    ax.set_ylim(-2, 104)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels([f"{v}%" for v in [0, 25, 50, 75, 100]])


def _get(m, model, cond, arc, rmax):
    return m[(m.model == model) & (m.condition == cond) & (m.arc_deg == arc) & (m.r_max == rmax)]


def fig_asr_vs_radius(m: pd.DataFrame):
    models = list(dict.fromkeys(m.model))
    rs = sorted(m.r_max.dropna().unique())
    arcs = [45.0, 90.0]
    fig, axes = plt.subplots(len(models), len(arcs), figsize=(9.4, 6.4), sharex=True, sharey=True)
    for i, model in enumerate(models):
        for j, arc in enumerate(arcs):
            ax = axes[i, j]
            for cond, a, color, ls, mk, lab in [
                ("fipatch_flat", 0.0, BLUE, "-", "o", "Flat"),
                ("fipatch_curved", arc, ORANGE, "--", "s", f"Curved {arc:g}° (aware)"),
                ("fipatch_flat2curved", arc, AQUA, ":", "^", f"Flat → curved {arc:g}°")]:
                d = pd.concat([_get(m, model, cond, a, r) for r in rs])
                series(ax, d.r_max, 100 * d.ASR_cond, 100 * d.ASR_cond_ci95_lo, 100 * d.ASR_cond_ci95_hi,
                       color, ls, mk, lab)
                if j == len(arcs) - 1:
                    end_label(ax, d.r_max.iloc[-1], 100 * d.ASR_cond.iloc[-1], lab.split(" ")[0] if cond != "fipatch_flat2curved" else "Flat→curved",
                              dy={"fipatch_flat": 9, "fipatch_curved": 0, "fipatch_flat2curved": -9}[cond])
            ax.set_title(f"{model}  ·  curvature {arc:g}°", loc="left")
            ax.set_xticks(rs)
            ax.set_xticklabels([f"{r:g}" for r in rs])
            pct_axis(ax)
            if j == 0:
                ax.set_ylabel("ASR (Eq. 13, conditional)")
            if i == len(models) - 1:
                ax.set_xlabel("max. circle radius r_max (px at 32×32)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, [x.replace("45°", "θ") for x in l], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("FIPatch ASR vs. patch radius — flat, curvature-aware and flat→curved transfer "
                 "(N = 50, bands = Wilson 95% CI)", y=1.08, fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig_asr_vs_radius")


def fig_asr_vs_curvature(m: pd.DataFrame):
    models = list(dict.fromkeys(m.model))
    rs = sorted(m.r_max.dropna().unique())
    arcs = [0.0] + sorted(a for a in m.arc_deg.unique() if a > 0)
    fig, axes = plt.subplots(1, len(rs), figsize=(3.0 * len(rs) + 1.2, 3.6), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), rs):
        for model in models:
            c, mk = MODEL_COLOR[model], MODEL_MARK[model]
            flat = _get(m, model, "fipatch_flat", 0.0, r).iloc[0]
            for cond, ls, filled, lab in [("fipatch_curved", "-", True, "aware"),
                                          ("fipatch_flat2curved", "--", False, "flat→curved")]:
                d = pd.concat([_get(m, model, cond, a, r) for a in arcs[1:]])
                x = [0.0] + list(d.arc_deg)
                y = [flat.ASR_cond] + list(d.ASR_cond)
                lo = [flat.ASR_cond_ci95_lo] + list(d.ASR_cond_ci95_lo)
                hi = [flat.ASR_cond_ci95_hi] + list(d.ASR_cond_ci95_hi)
                series(ax, x, 100 * np.array(y), 100 * np.array(lo), 100 * np.array(hi), c, ls, mk,
                       f"{model.split('-')[0]} · {lab}", filled)
        ax.set_title(f"r_max = {r:g} px" + ("  (headline)" if r == 15 else ""), loc="left")
        ax.set_xticks(arcs)
        ax.set_xticklabels([f"{a:g}°" for a in arcs])
        ax.set_xlabel("cylinder arc (0° = flat)")
        pct_axis(ax)
    np.atleast_1d(axes)[0].set_ylabel("ASR (Eq. 13, conditional)")
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("FIPatch ASR vs. surface curvature — ResNet50 vs. CLIP; solid = curvature-aware, "
                 "dashed = flat patch transferred (N = 50, Wilson 95% CI)", y=1.13, fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig_asr_vs_curvature")


def fig_clean_vs_curvature(m: pd.DataFrame):
    models = list(dict.fromkeys(m.model))
    c = m[m.condition.str.startswith("clean")].sort_values("arc_deg")
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for model in models:
        d = c[c.model == model]
        for ax, col in zip(axes, ["accuracy", "mean_clean_conf_true"]):
            ax.plot(d.arc_deg, 100 * d[col] if col == "accuracy" else d[col], color=MODEL_COLOR[model], lw=2,
                    marker=MODEL_MARK[model], ms=7, label=model, clip_on=False)
            v = d[col].iloc[-1]
            end_label(ax, d.arc_deg.iloc[-1], 100 * v if col == "accuracy" else v, model.split("-")[0])
    arcs = sorted(c.arc_deg.unique())
    for ax in axes:
        ax.set_xticks(arcs)
        ax.set_xticklabels([f"{a:g}°" for a in arcs])
        ax.set_xlabel("cylinder arc (0° = flat)")
    pct_axis(axes[0])
    axes[0].set_title("Clean accuracy (untriggered)", loc="left")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Mean softmax probability of true class", loc="left")
    axes[0].legend(loc="lower left")
    fig.suptitle("Clean behaviour on the 50-image subset (selected: both models correct when flat)", y=1.04, fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig_clean_vs_curvature")


# ---------------------------------------------------------------------------
# Image grids (re-rendered from logged parameters)
# ---------------------------------------------------------------------------
_DS = None
_IMG: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def base_image(idx: int):
    global _DS
    if _DS is None:
        _DS = gtsrb("test")
    if idx not in _IMG:
        x = to_canonical(_DS[idx][0])
        _IMG[idx] = (x, localize_sign(x)[0])
    return _IMG[idx]


def rerender(row: pd.Series) -> np.ndarray:
    x, A = base_image(int(row.idx))
    if row.condition.startswith("clean"):
        tex = x
    else:
        tex = render_fipatch(x, A, np.array([row.cx, row.cy, row.r_px32, row.R, row.G, row.B, row.alpha]))
    return get_warp(CANON_SIZE, CANON_SIZE, row.arc_deg)(tex) if row.arc_deg > 0 else tex


def label(c: int, n: int = 16) -> str:
    t = short(c)
    return t if len(t) <= n else t[: n - 1] + "…"


def cell(ax, img, title, correct):
    ax.imshow(img)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GRID)
    ax.grid(False)
    ax.set_title(("✓ " if correct else "✗ ") + title, fontsize=7.5, color=INK if correct else "#b42318", pad=3)


def grid_overview(df: pd.DataFrame, model: str, rmax: float = 15.0):
    d = df[(df.model == model) & (df.r_max == rmax)]
    firsts = d.drop_duplicates("class_id")[["idx", "class_id"]].values.tolist()
    cols = [("clean_flat", 0.0, "Clean"), ("fipatch_flat", 0.0, "FIPatch flat"),
            ("clean_curved", 45.0, "Clean 45°"), ("fipatch_curved", 45.0, "FIPatch 45° aware"),
            ("clean_curved", 90.0, "Clean 90°"), ("fipatch_curved", 90.0, "FIPatch 90° aware"),
            ("fipatch_flat2curved", 90.0, "Flat→90°")]
    fig, axes = plt.subplots(len(firsts), len(cols), figsize=(1.6 * len(cols), 1.95 * len(firsts)), squeeze=False)
    for i, (idx, cls) in enumerate(firsts):
        for j, (cond, arc, lab) in enumerate(cols):
            r = d[(d.idx == idx) & (d.condition == cond) & (d.arc_deg == arc)].iloc[0]
            if cond == "fipatch_flat2curved":  # parameters of the flat attack, viewed on the cylinder
                fr = d[(d.idx == idx) & (d.condition == "fipatch_flat")].iloc[0]
                img = get_warp(CANON_SIZE, CANON_SIZE, arc)(rerender(fr))
            else:
                img = rerender(r)
            cell(axes[i, j], img, f"{label(int(r.pred))}\np={r.p_pred:.2f}", bool(r.correct))
            if i == 0:
                axes[i, j].annotate(lab, (0.5, 1.45), xycoords="axes fraction", ha="center", fontsize=8.5,
                                    fontweight="bold")
        axes[i, 0].set_ylabel(f"#{idx}\n{short(int(cls))}", fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle(f"{model} · r_max = {rmax:g} px · one image per class (prediction, top-1 probability; "
                 f"✓ = correct, ✗ = fooled)", fontsize=9.5, y=1.0)
    fig.tight_layout()
    save(fig, f"grid_overview_{model.split('-')[0].lower()}")


def grid_radius(df: pd.DataFrame, model: str, arc: float = 0.0, n: int = 6):
    d = df[df.model == model]
    rs = sorted(d.r_max.unique())
    firsts = d.drop_duplicates("class_id")[["idx", "class_id"]].values.tolist()[:n]
    cond = "fipatch_flat" if arc == 0 else "fipatch_curved"
    fig, axes = plt.subplots(len(firsts), len(rs) + 1, figsize=(1.7 * (len(rs) + 1), 1.95 * len(firsts)), squeeze=False)
    for i, (idx, cls) in enumerate(firsts):
        c = d[(d.idx == idx) & (d.condition == ("clean_flat" if arc == 0 else "clean_curved")) & (d.arc_deg == arc)].iloc[0]
        cell(axes[i, 0], rerender(c), f"{label(int(c.pred))}\np={c.p_pred:.2f}", bool(c.correct))
        for j, r in enumerate(rs, start=1):
            row = d[(d.idx == idx) & (d.r_max == r) & (d.condition == cond) & (d.arc_deg == arc)].iloc[0]
            cell(axes[i, j], rerender(row), f"{label(int(row.pred))}\np={row.p_pred:.2f} r={row.r_px32:.1f}", bool(row.correct))
        axes[i, 0].set_ylabel(f"#{idx}\n{short(int(cls))}", fontsize=8, rotation=0, ha="right", va="center")
    for j, lab in enumerate(["Clean"] + [f"r_max={r:g}" for r in rs]):
        axes[0, j].annotate(lab, (0.5, 1.45), xycoords="axes fraction", ha="center", fontsize=8.5, fontweight="bold")
    where = "flat sign" if arc == 0 else f"curved {arc:g}° (aware)"
    fig.suptitle(f"{model} · {where} · FIPatch vs. radius cap", fontsize=9.5, y=1.0)
    fig.tight_layout()
    save(fig, f"grid_radius_{model.split('-')[0].lower()}{'' if arc == 0 else f'_curved{arc:g}'}")


def main():
    df = pd.read_csv(RESULTS_DIR / "per_image.csv")
    m = pd.read_csv(RESULTS_DIR / "metrics.csv")
    print("figures:")
    fig_asr_vs_radius(m)
    fig_asr_vs_curvature(m)
    fig_clean_vs_curvature(m)
    print("grids:")
    for model in dict.fromkeys(df.model):
        grid_overview(df, model)
        grid_radius(df, model)
    verify(df)
    print("done")


def verify(df: pd.DataFrame, n: int = 60, seed: int = 0):
    """Re-render n random logged conditions, re-run the models and check that the
    predicted class and p_true match the logged values (figures show what was measured)."""
    from . import repro
    from .models import CLIPZeroShot, ResNetGTSRB
    dev = repro.get_device()
    models = {m.name: m for m in (ResNetGTSRB(dev), CLIPZeroShot(dev))}
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    flat = df[df.condition == "fipatch_flat"].set_index(["idx", "model", "r_max"], drop=False)
    bad, max_dp = 0, 0.0
    for _, r in sample.iterrows():
        if r.condition == "fipatch_flat2curved":
            img = get_warp(CANON_SIZE, CANON_SIZE, r.arc_deg)(rerender(flat.loc[(r.idx, r.model, r.r_max)]))
        else:
            img = rerender(r)
        p = models[r.model].predict_proba(img[None])[0]
        max_dp = max(max_dp, abs(p[int(r.class_id)] - r.p_true))
        bad += int(p.argmax()) != int(r.pred)
    print(f"verify: {n - bad}/{n} re-rendered conditions reproduce the logged prediction; "
          f"max |p_true diff| = {max_dp:.2e}")
    (RESULTS_DIR / "verify.txt").write_text(f"{n - bad}/{n} reproduced; max |p_true diff| {max_dp:.3e}\n")


if __name__ == "__main__":
    main()
