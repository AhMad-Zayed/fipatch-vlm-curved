"""Publication figures and image grids for Exp 2 (results/exp2_refined/).

    python -m src.plots

Inputs: per_image.csv, metrics.csv, validity_clean_accuracy.csv, validity_summary.json.
Adversarial images are re-rendered deterministically from the logged patch parameters with
the same CurvedScene renderer used during evaluation, so no attack is re-run; `verify`
re-runs the models on a random sample of re-renders to prove the figures show what was
measured. Figures are written as PNG (200 dpi) and PDF to results/exp2_refined/visuals/.

Encoding: colour = model (ResNet50 blue, CLIP-LP aqua, CLIP-ZS orange; slots 1-3 of the
validated reference palette), line style / marker fill = condition.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .curved_warp import CurvedScene  # noqa: E402
from .fipatch_core import localize_sign  # noqa: E402
from .models import gtsrb, to_canonical  # noqa: E402
from .run_experiments import EXP2_DIR, short  # noqa: E402

VIS = EXP2_DIR / "visuals"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MODELS = ["ResNet50-GTSRB", "CLIP-LP", "CLIP-ZS"]
MODEL_COLOR = {"ResNet50-GTSRB": BLUE, "CLIP-LP": AQUA, "CLIP-ZS": ORANGE}
MODEL_MARK = {"ResNet50-GTSRB": "o", "CLIP-LP": "^", "CLIP-ZS": "s"}
MODEL_LABEL = {"ResNet50-GTSRB": "ResNet50 (trained)", "CLIP-LP": "CLIP linear probe (trained)",
               "CLIP-ZS": "CLIP zero-shot"}
MODEL_SHORT = {"ResNet50-GTSRB": "ResNet50", "CLIP-LP": "CLIP-LP", "CLIP-ZS": "CLIP-ZS"}
MODEL_TAG = {"ResNet50-GTSRB": "resnet50", "CLIP-LP": "clip_lp", "CLIP-ZS": "clip_zs"}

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
    print(f"  -> exp2_refined/visuals/{name}.png / .pdf")


def series(ax, x, y, lo, hi, color, ls, marker, label, filled=True, band=True):
    if band:
        ax.fill_between(x, lo, hi, color=color, alpha=0.10, linewidth=0)
    ax.plot(x, y, color=color, ls=ls, lw=2, marker=marker, ms=7,
            mfc=color if filled else "white", mec=color, mew=1.6, label=label, clip_on=False, zorder=3)


def end_label(ax, x, y, text, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8, color=INK)


def pct_axis(ax, lo=-2):
    ax.set_ylim(lo, 104)
    ticks = [t for t in [0, 25, 50, 75, 100] if t >= lo]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v}%" for v in ticks])


def arc_axis(ax, arcs):
    ax.set_xticks(arcs)
    ax.set_xticklabels([f"{a:g}°" for a in arcs])
    ax.set_xlabel("cylinder arc (0° = flat)")


def _get(m, model, cond, arc, rmax):
    return m[(m.model == model) & (m.condition == cond) & (m.arc_deg == arc) & (m.r_max == rmax)]


CONDS = [("fipatch_flat", "-", True, "Flat"),
         ("fipatch_curved", "--", True, "Curved, aware"),
         ("fipatch_flat2curved", ":", False, "Flat → curved")]


def fig_asr_vs_radius(m: pd.DataFrame, arcs=(45.0, 90.0)):
    models = [x for x in MODELS if x in set(m.model)]
    rs = sorted(m.r_max.dropna().unique())
    fig, axes = plt.subplots(len(models), len(arcs), figsize=(9.6, 2.9 * len(models)), sharex=True, sharey=True,
                             squeeze=False)
    for i, model in enumerate(models):
        c, mk = MODEL_COLOR[model], MODEL_MARK[model]
        for j, arc in enumerate(arcs):
            ax = axes[i, j]
            for cond, ls, filled, lab in CONDS:
                a = 0.0 if cond == "fipatch_flat" else arc
                d = pd.concat([_get(m, model, cond, a, r) for r in rs])
                series(ax, d.r_max, 100 * d.ASR_cond, 100 * d.ASR_cond_ci95_lo, 100 * d.ASR_cond_ci95_hi,
                       c, ls, mk, lab, filled, band=(cond == "fipatch_flat"))
            ax.set_title(f"{MODEL_LABEL[model]} · {arc:g}°", loc="left")
            ax.set_xticks(rs)
            ax.set_xticklabels([f"{r:g}" for r in rs])
            pct_axis(ax)
            if j == 0:
                ax.set_ylabel("ASR (Eq. 13, cond.)")
            if i == len(models) - 1:
                ax.set_xlabel("max. circle radius r_max (px at 32×32)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=INK2, ls=ls, lw=2, marker="o", ms=7, mfc=INK2 if f else "white", mec=INK2)
               for _, ls, f, _ in CONDS]
    fig.legend(handles, [c[3] for c in CONDS], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), handlelength=4.5)
    fig.suptitle("Exp 2 · FIPatch ASR vs. patch radius (N = 50; band = Wilson 95% CI of the flat attack; "
                 "colour = model, line = condition)", y=1.05, fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig_asr_vs_radius")


def fig_asr_vs_curvature(m: pd.DataFrame):
    models = [x for x in MODELS if x in set(m.model)]
    rs = sorted(m.r_max.dropna().unique())
    arcs = [0.0] + sorted(a for a in m.arc_deg.unique() if a > 0)
    fig, axes = plt.subplots(1, len(rs), figsize=(3.1 * len(rs) + 1.2, 3.8), sharey=True, squeeze=False)
    for ax, r in zip(axes[0], rs):
        for model in models:
            c, mk = MODEL_COLOR[model], MODEL_MARK[model]
            flat = _get(m, model, "fipatch_flat", 0.0, r).iloc[0]
            for cond, ls, filled, lab in CONDS[1:]:
                d = pd.concat([_get(m, model, cond, a, r) for a in arcs[1:]])
                x = [0.0] + list(d.arc_deg)
                y = [flat.ASR_cond] + list(d.ASR_cond)
                lo = [flat.ASR_cond_ci95_lo] + list(d.ASR_cond_ci95_lo)
                hi = [flat.ASR_cond_ci95_hi] + list(d.ASR_cond_ci95_hi)
                series(ax, x, 100 * np.array(y), 100 * np.array(lo), 100 * np.array(hi), c, ls, mk,
                       f"{MODEL_SHORT[model]} · {lab.lower()}", filled, band=(cond == "fipatch_curved"))
        ax.set_title(f"r_max = {r:g} px" + ("  (headline)" if r == 15 else ""), loc="left")
        arc_axis(ax, arcs)
        pct_axis(ax)
    axes[0, 0].set_ylabel("ASR (Eq. 13, conditional)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.10))
    fig.suptitle("Exp 2 · FIPatch ASR vs. surface curvature — solid/dashed = curvature-aware, dotted/hollow = "
                 "flat patch transferred (N = 50, Wilson 95% CI)", y=1.17, fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig_asr_vs_curvature")


def fig_validity(v: pd.DataFrame, summary: dict, m: pd.DataFrame):
    arcs = sorted(v.arc_deg.unique())
    samples = [s for s in ("subset50", "random2000") if s in set(v["sample"])]
    fig, axes = plt.subplots(1, len(samples) + 1, figsize=(4.2 * (len(samples) + 1), 3.6), squeeze=False)
    rng = summary.get("valid_range_deg")
    for ax, s in zip(axes[0], samples):
        if rng:
            ax.axvspan(rng[0] - 2, rng[1] + 2, color=GRID, alpha=0.6, lw=0, zorder=0)
            ax.annotate(f"valid range {rng[0]:g}–{rng[1]:g}°", (rng[1] + 2, 3), xytext=(-4, 0),
                        textcoords="offset points", ha="right", fontsize=7.5, color=INK2)
        ax.axhline(90, color=INK2, lw=1, ls=(0, (2, 2)))
        ax.annotate("90%", (arcs[0], 90), xytext=(2, 3), textcoords="offset points", fontsize=7.5, color=INK2)
        for model in MODELS:
            for ren, ls, filled in [("exp2", "-", True), ("exp1", "--", False)]:
                d = v[(v["sample"] == s) & (v.model == model) & (v.renderer == ren)].sort_values("arc_deg")
                ax.plot(d.arc_deg, 100 * d.accuracy, color=MODEL_COLOR[model], ls=ls, lw=2, marker=MODEL_MARK[model],
                        ms=6.5, mfc=MODEL_COLOR[model] if filled else "white", mec=MODEL_COLOR[model], mew=1.5,
                        label=f"{MODEL_SHORT[model]} · {'Exp 2 (constant border)' if ren == 'exp2' else 'Exp 1 (replicated border)'}",
                        clip_on=False)
        n = int(v[v["sample"] == s].N.iloc[0])
        ax.set_title(("Benchmark subset" if s == "subset50" else "Random test sample") + f" (N = {n:,})", loc="left")
        arc_axis(ax, arcs)
        pct_axis(ax, lo=0)
        ax.set_ylabel("clean accuracy")
    ax = axes[0, -1]
    c = m[m.condition.str.startswith("clean")]
    for model in MODELS:
        d = c[c.model == model].sort_values("arc_deg")
        ax.plot(d.arc_deg, d.mean_clean_conf_true, color=MODEL_COLOR[model], lw=2, marker=MODEL_MARK[model], ms=6.5,
                clip_on=False)
        end_label(ax, d.arc_deg.iloc[-1], d.mean_clean_conf_true.iloc[-1], MODEL_SHORT[model])
    ax.set_ylim(0, 1.03)
    ax.set_title("Mean p(true class), subset, Exp 2", loc="left")
    arc_axis(ax, arcs)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.13), fontsize=8)
    fig.suptitle("Curvature validity check · clean (untriggered) behaviour vs. arc; solid = Exp 2 renderer, "
                 "dashed/hollow = Exp 1 renderer", y=1.19, fontsize=10.5)
    fig.tight_layout()
    save(fig, "fig_validity_clean_accuracy")


# ---------------------------------------------------------------------------
# Image grids (re-rendered from logged parameters with the Exp 2 renderer)
# ---------------------------------------------------------------------------
_DS = None
_SCENES: dict[tuple[int, float], CurvedScene] = {}


def scene(idx: int, arc: float) -> CurvedScene:
    global _DS
    if _DS is None:
        _DS = gtsrb("test")
    if (idx, arc) not in _SCENES:
        if (idx, 0.0) not in _SCENES:
            x = to_canonical(_DS[idx][0])
            _SCENES[(idx, 0.0)] = CurvedScene(x, localize_sign(x)[0], 0.0)
        s0 = _SCENES[(idx, 0.0)]
        _SCENES[(idx, arc)] = CurvedScene(s0.img, s0.A, arc)
    return _SCENES[(idx, arc)]


def rerender(row: pd.Series) -> np.ndarray:
    sc = scene(int(row.idx), float(row.arc_deg))
    if row.condition.startswith("clean"):
        return sc.render(None)
    # transfer rows carry the flat attack's parameters: rendering them on the arc's scene is the transfer
    return sc.render(np.array([row.cx, row.cy, row.r_px32, row.R, row.G, row.B, row.alpha]))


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
            cell(axes[i, j], rerender(r), f"{label(int(r.pred))}\np={r.p_pred:.2f}", bool(r.correct))
            if i == 0:
                axes[i, j].annotate(lab, (0.5, 1.45), xycoords="axes fraction", ha="center", fontsize=8.5,
                                    fontweight="bold")
        axes[i, 0].set_ylabel(f"#{idx}\n{short(int(cls))}", fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle(f"Exp 2 · {MODEL_LABEL[model]} · r_max = {rmax:g} px · one image per class "
                 f"(prediction, top-1 probability; ✓ = correct, ✗ = fooled)", fontsize=9.5, y=1.0)
    fig.tight_layout()
    save(fig, f"grid_overview_{MODEL_TAG[model]}")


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
            cell(axes[i, j], rerender(row), f"{label(int(row.pred))}\np={row.p_pred:.2f} r={row.r_px32:.1f}",
                 bool(row.correct))
        axes[i, 0].set_ylabel(f"#{idx}\n{short(int(cls))}", fontsize=8, rotation=0, ha="right", va="center")
    for j, lab in enumerate(["Clean"] + [f"r_max={r:g}" for r in rs]):
        axes[0, j].annotate(lab, (0.5, 1.45), xycoords="axes fraction", ha="center", fontsize=8.5, fontweight="bold")
    where = "flat sign" if arc == 0 else f"curved {arc:g}° (aware)"
    fig.suptitle(f"Exp 2 · {MODEL_LABEL[model]} · {where} · FIPatch vs. radius cap", fontsize=9.5, y=1.0)
    fig.tight_layout()
    save(fig, f"grid_radius_{MODEL_TAG[model]}{'' if arc == 0 else f'_curved{arc:g}'}")


def grid_render_diagnostic(idxs=(686, 9505, 3718), arcs=(60.0, 90.0)):
    """Exp 1 vs Exp 2 clean renders of the same images (the border-streak artefact)."""
    from .curved_warp import get_warp
    cols = [(a, r) for a in arcs for r in ("exp1", "exp2")]
    fig, axes = plt.subplots(len(idxs), len(cols), figsize=(1.9 * len(cols), 2.0 * len(idxs)), squeeze=False)
    for i, idx in enumerate(idxs):
        s0 = scene(idx, 0.0)
        for j, (a, r) in enumerate(cols):
            img = get_warp(*s0.img.shape[:2], a)(s0.img) if r == "exp1" else scene(idx, a).render(None)
            ax = axes[i, j]
            ax.imshow(img); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if i == 0:
                ax.set_title(f"{a:g}° · {'Exp 1: replicated' if r == 'exp1' else 'Exp 2: constant'}", fontsize=8.5)
        axes[i, 0].set_ylabel(f"#{idx}", fontsize=8, rotation=0, ha="right", va="center")
    fig.suptitle("Clean curved renders: Exp 1 border replication (side streaks) vs. Exp 2 constant border",
                 fontsize=9.5, y=1.0)
    fig.tight_layout()
    save(fig, "grid_render_exp1_vs_exp2")


def verify(df: pd.DataFrame, n: int = 200, seed: int = 0):
    """Re-render n random logged conditions, re-run the models and check that the
    predicted class and p_true match the logged values (figures show what was measured)."""
    from . import repro
    from .models import load_models
    models = {m.name: m for m in load_models(repro.get_device())}
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    bad, max_dp = 0, 0.0
    for _, r in sample.iterrows():
        p = models[r.model].predict_proba(rerender(r)[None])[0]
        max_dp = max(max_dp, abs(p[int(r.class_id)] - r.p_true))
        bad += int(p.argmax()) != int(r.pred)
    msg = f"{len(sample) - bad}/{len(sample)} re-rendered conditions reproduce the logged prediction; max |p_true diff| = {max_dp:.3e}"
    print("verify: " + msg)
    (EXP2_DIR / "verify.txt").write_text(msg + "\n")


def main():
    df = pd.read_csv(EXP2_DIR / "per_image.csv")
    m = pd.read_csv(EXP2_DIR / "metrics.csv")
    print("figures:")
    fig_asr_vs_radius(m)
    fig_asr_vs_curvature(m)
    vpath = EXP2_DIR / "validity_clean_accuracy.csv"
    if vpath.exists():
        fig_validity(pd.read_csv(vpath), json.loads((EXP2_DIR / "validity_summary.json").read_text()), m)
    print("grids:")
    for model in [x for x in MODELS if x in set(df.model)]:
        grid_overview(df, model)
        grid_radius(df, model)
    grid_render_diagnostic()
    verify(df)
    print("done")


if __name__ == "__main__":
    main()
