"""Publication figures for Exp 3 (results/exp3_scale/).

    python -m src.exp3_plots              # from the final CSVs
    python -m src.exp3_plots --partial    # from the latest progress/ checkpoint (preview)

Figures (PNG at 200 dpi + PDF) in results/exp3_scale/visuals/:
  fig_asr_ci             ASR vs. arc per model, Wilson 95% error bars, aware vs. transfer
  fig_paired_mcnemar     paired difference (aware - transfer at 90 deg) with bootstrap CI, exact p
  fig_transfer_heatmap   3x3 cross-model transfer, flat and 90 deg, r <= 3 and r <= 5

Colour = model: ResNet50 blue, CLIP ViT-B/32 LP aqua (as in Exp 2), CLIP ViT-B/16 LP orange
(slots 1-3 of the validated reference palette); marker shape and fill carry the same
information, so identity never rests on colour alone. Heatmap: one-hue blue ramp.
"""
from __future__ import annotations

import argparse

import matplotlib
from matplotlib.colors import LinearSegmentedColormap, to_rgb

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .exp3_scale import ARCS, CONTROL, EXP3_DIR, MODELS, R_VALUES  # noqa: E402
from .plots import AQUA, BLUE, GRID, INK, INK2, ORANGE, arc_axis, pct_axis  # noqa: E402  (also sets rcParams)

VIS = EXP3_DIR / "visuals"
COLOR = {"ResNet50-GTSRB": BLUE, "CLIP-B32-LP": AQUA, "CLIP-B16-LP": ORANGE}
MARK = {"ResNet50-GTSRB": "o", "CLIP-B32-LP": "^", "CLIP-B16-LP": "s"}
LABEL = {"ResNet50-GTSRB": "ResNet50", "CLIP-B32-LP": "CLIP ViT-B/32 LP", "CLIP-B16-LP": "CLIP ViT-B/16 LP"}
# Sequential blue ramp of the reference palette, steps 100 -> 650.
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac",
                                                    "#0f4a96"])


def save(fig, name: str):
    VIS.mkdir(parents=True, exist_ok=True)
    fig.savefig(VIS / f"{name}.png", dpi=200)
    fig.savefig(VIS / f"{name}.pdf")
    plt.close(fig)
    print(f"  -> {VIS.relative_to(EXP3_DIR.parent)}/{name}.png / .pdf")


def fig_asr_ci(m: pd.DataFrame, n_img: int):
    """Small multiples: rows = r_max, columns = model; aware (solid, filled) vs. transfer (dotted, hollow)."""
    fig, axes = plt.subplots(len(R_VALUES), len(MODELS), figsize=(11, 6.6), sharex=True, sharey=True)
    arcs = [0.0] + ARCS
    lo_y = 100
    for i, rmax in enumerate(R_VALUES):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            g = m[(m.model == model) & (m.r_max == rmax)]
            flat = g[g.condition == "fipatch_flat"].iloc[0]
            col = COLOR[model]
            for cond, ls, filled, dx in [("fipatch_curved", "-", True, -1.6), ("fipatch_flat2curved", ":", False, 1.6)]:
                c = g[g.condition == cond].set_index("arc_deg")
                y = np.array([flat.ASR_cond] + [c.loc[a, "ASR_cond"] for a in ARCS]) * 100
                lo = np.array([flat.wilson_lo] + [c.loc[a, "wilson_lo"] for a in ARCS]) * 100
                hi = np.array([flat.wilson_hi] + [c.loc[a, "wilson_hi"] for a in ARCS]) * 100
                lo_y = min(lo_y, lo.min())
                x = np.array(arcs) + np.array([0] + [dx] * len(ARCS))
                ax.errorbar(x, y, yerr=[np.clip(y - lo, 0, None), np.clip(hi - y, 0, None)], color=col, ls=ls,
                            lw=2, marker=MARK[model], ms=7, mfc=col if filled else "white", mec=col, mew=1.6,
                            capsize=3, elinewidth=1.2, zorder=3, clip_on=False,
                            label="curvature-aware" if filled else "flat patch → curved")
            if i == 0:
                ax.set_title(LABEL[model], loc="left", color=INK)
            if j == 0:
                ax.set_ylabel(f"r_max = {rmax:g} px\nASR (Eq. 13, conditional)")
            arc_axis(ax, arcs)
            if i == 0:
                ax.set_xlabel("")
            ax.set_xlim(-8, 98)
    for ax in axes.flat:
        pct_axis(ax, lo=max(0, 10 * np.floor(lo_y / 10) - 5))
    h, l = axes[0, 0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    keys = [Line2D([], [], color=INK2, ls="-", lw=2, marker="o", mfc=INK2, mec=INK2, label="curvature-aware"),
            Line2D([], [], color=INK2, ls=":", lw=2, marker="o", mfc="white", mec=INK2, label="flat patch → curved")]
    fig.legend(handles=keys, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=9)
    fig.suptitle(f"Exp 3 · FIPatch ASR vs. curvature (N = {n_img} images; error bars = Wilson 95% CI; "
                 "0° = flat attack)", y=1.05, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig_asr_ci")


def fig_paired(t: pd.DataFrame):
    p = t[t.family.str.startswith("primary")].copy()
    fig, ax = plt.subplots(figsize=(7.8, 3.6))
    rows = [(mo, r) for mo in MODELS for r in R_VALUES]
    for i, (mo, r) in enumerate(rows):
        q = p[(p.model == mo) & (p.r_max == r)].iloc[0]
        y = len(rows) - 1 - i
        d, lo, hi = 100 * q.diff_b_minus_a, 100 * q.diff_boot_lo, 100 * q.diff_boot_hi
        ax.plot([lo, hi], [y, y], color=COLOR[mo], lw=2, solid_capstyle="round", zorder=2)
        ax.plot(d, y, marker=MARK[mo], color=COLOR[mo], ms=8, mec="white", mew=1.5, zorder=3)
        pstr = f"p = {q.p_exact:.1e}" if q.p_exact < 1e-3 else f"p = {q.p_exact:.3f}"
        ax.annotate(f"{100 * q.rate_a:.0f}% → {100 * q.rate_b:.0f}%   {q.only_b} aware-only, {q.only_a} transfer-only   {pstr}",
                    (1.01, y), xycoords=("axes fraction", "data"), va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{LABEL[mo]} · r ≤ {r:g}" for mo, r in reversed(rows)])
    ax.set_xlabel("ASR gain from curvature-aware optimisation at 90° (pp, paired bootstrap 95% CI)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Curvature-aware vs. flat → curved at 90°: exact McNemar test on the same images", loc="left")
    fig.tight_layout()
    save(fig, "fig_paired_mcnemar")


def _ink_for(rgba) -> str:
    r, g, b = to_rgb(rgba)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else INK


def fig_transfer(tm: pd.DataFrame):
    fig, axes = plt.subplots(len(R_VALUES), 2, figsize=(8.8, 10.4), gridspec_kw={"wspace": 0.08, "hspace": 0.26})
    short = [LABEL[m].replace("CLIP ", "") for m in MODELS]
    has_ctrl = (tm.source == CONTROL).any()
    sources = MODELS + ([CONTROL] if has_ctrl else [])
    ylabels = short + (["random patch\n(control)"] if has_ctrl else [])
    ns = len(sources)
    for i, rmax in enumerate(R_VALUES):
        for j, arc in enumerate([0.0, 90.0]):
            ax = axes[i, j]
            g = tm[(tm.r_max == rmax) & (tm.arc_deg == arc)]
            M = np.array([[g[(g.source == s) & (g.target == t)].transfer_rate.iloc[0] for t in MODELS] for s in sources])
            N = np.array([[g[(g.source == s) & (g.target == t)].N_target_clean_correct.iloc[0] for t in MODELS]
                          for s in sources])
            ax.imshow(M * 100, cmap=BLUES, vmin=0, vmax=100, aspect="auto")
            for a in range(ns):
                for b in range(3):
                    col = BLUES(M[a, b])
                    ax.text(b, a - 0.1, f"{100 * M[a, b]:.0f}%", ha="center", va="center", fontsize=11.5,
                            fontweight="bold" if a == b else "normal", color=_ink_for(col))
                    nlab = f"n={N[a, b]}" if sources[a] != CONTROL else f"n={N[a, b]} draws"
                    ax.text(b, a + 0.27, nlab, ha="center", va="center", fontsize=6.5, color=_ink_for(col))
            for k in range(3):  # outline the diagonal (own-model ASR)
                ax.add_patch(plt.Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False, ec=INK, lw=1.4))
            if has_ctrl:  # separate the control row
                ax.axhline(2.5, color=INK, lw=1.2, ls=(0, (3, 2)))
            ax.set_xticks(range(3))
            ax.set_xticklabels(short, fontsize=8.5)
            ax.set_yticks(range(ns))
            ax.set_yticklabels(ylabels if j == 0 else [], fontsize=8.5)
            ax.set_xticks(np.arange(-0.5, 3), minor=True)
            ax.set_yticks(np.arange(-0.5, ns), minor=True)
            ax.grid(which="minor", color="white", lw=2)
            ax.grid(which="major", visible=False)
            ax.tick_params(which="both", length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"r_max = {rmax:g} px · " + ("flat patch, flat sign" if arc == 0 else
                                                       "curvature-aware patch, 90° cylinder"), loc="left", fontsize=9.5)
            if j == 0:
                ax.set_ylabel("source model (patch optimised on)")
            if i == len(R_VALUES) - 1:
                ax.set_xlabel("target model (evaluated on)")
    sm = plt.cm.ScalarMappable(cmap=BLUES, norm=plt.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", shrink=0.55, pad=0.08, aspect=35)
    cb.set_label("images fooled on the target (%, of target-correct clean views)")
    cb.outline.set_visible(False)
    fig.suptitle("Exp 3 · Cross-model transferability of FIPatch, N = 200 (outlined diagonal = own-model ASR;\n"
                 "bottom row = unoptimised random patches of the same size, the baseline to compare transfer against)",
                 fontsize=10.5, y=0.95)
    save(fig, "fig_transfer_heatmap")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    global VIS
    if a.partial:
        VIS = EXP3_DIR / "progress" / "visuals"
    d, sfx =(EXP3_DIR / "progress", "_partial") if a.partial else (EXP3_DIR, "")
    m = pd.read_csv(d / f"metrics{sfx}.csv")
    t = pd.read_csv(d / f"mcnemar{sfx}.csv")
    tm = pd.read_csv(d / f"transfer_matrix{sfx}.csv")
    n_img = int(m[m.condition == "clean_flat"].N.iloc[0])
    fig_asr_ci(m, n_img)
    fig_paired(t)
    fig_transfer(tm)


if __name__ == "__main__":
    main()
