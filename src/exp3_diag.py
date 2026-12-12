"""Exp 3 diagnostics from the saved results (no new PSO search), ~1 min on a GPU.

    python -m src.exp3_diag     -> results/exp3_scale/diagnostics/{diagnostic_report.txt, patch_offsign.csv}
                                   results/exp3_scale/visuals/grid_exp3_r3_clip_b32.png, grid_exp3_r5_overview.png

1. Mask audit: localize_sign method per image (colour / Canny / central-box fallback), and the share of
   each patch's ink that lies outside a ground-truth sign shape (GTSRB ROI box + class shape: circle,
   octagon, triangle, inverted triangle, diamond). ASR and exact McNemar (aware vs. transfer @ 90 deg)
   are recomputed on (a) all 200 images, (b) no fallback, (c) strict: no fallback and no r <= 3 flat or
   aware-90 patch of any model with > 50% of its ink off-sign. ASRs here are Eq. 13 (% of N).
2. l2 sensitivity: the saved r <= 3 patches (optimised at l2 = 1.35) re-rendered at l2 = 1.0 and
   re-scored; plus how often Eq. 6's L-gain saturates L at 100 across all 4,800 saved patches.
3. Two image grids from the saved patch parameters.

Inputs are the tracked per_image.csv and subset.csv, the GTSRB test set and GT-final_test.csv
(data/, see README "Reproduce") and the three trained checkpoints.
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

from . import repro  # noqa: F401,E402  (determinism settings, as in exp3_scale)
import numpy as np, pandas as pd, cv2
from scipy.stats import binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .fipatch_core import FluorescenceConfig, localize_sign, REF_SIZE
from .curved_warp import CurvedScene
from .models import gtsrb, to_canonical, GTSRB_CLASSES, CANON_SIZE
from .exp3_scale import load_trained_models, MODELS

E3 = REPO / "results" / "exp3_scale"
OUT = E3 / "diagnostics"; OUT.mkdir(exist_ok=True)
VIS = E3 / "visuals"
S = CANON_SIZE
SHORT = {"ResNet50-GTSRB": "ResNet50", "CLIP-B32-LP": "B/32 LP", "CLIP-B16-LP": "B/16 LP"}
log_lines = []
def log(s=""):
    print(s); log_lines.append(str(s))

# ---------------------------------------------------------------- data
rows = pd.read_csv(E3 / "per_image.csv")   # identical to raw/rows.jsonl, params split into columns
_pc = ["cx", "cy", "r", "R", "G", "B", "alpha"]
rows["params"] = [list(v) if not np.isnan(v).any() else None for v in rows[_pc].to_numpy(float)]
sub = pd.read_csv(E3 / "subset.csv")
gt = pd.read_csv(REPO / "data" / "gtsrb" / "GT-final_test.csv", sep=";").set_index("Filename")
ds = gtsrb("test")
imgs = {int(i): to_canonical(ds[int(i)][0]) for i in sub.idx}
masks = {i: localize_sign(x) for i, x in imgs.items()}

# ---------------------------------------------------------------- 1a. mask method
meth = rows.drop_duplicates("idx").set_index("idx").mask_method
recomp = pd.Series({i: m for i, (_, m) in masks.items()})
log("=== 1a. localize_sign method over the N = 200 Exp 3 images ===")
log(meth.value_counts().to_string())
log(f"re-computed now, identical to logged: {bool((recomp.loc[meth.index] == meth).all())}")
fb = set(meth.index[meth == "fallback"])

# ---------------------------------------------------------------- GT sign shape from GTSRB ROI
ROUND = set(range(0, 11)) | {15, 16, 17} | set(range(32, 43))
TRI_UP = {11} | set(range(18, 32))
def shape_of(c): return ("octagon" if c == 14 else "diamond" if c == 12 else "tri_down" if c == 13
                         else "tri_up" if c in TRI_UP else "circle")
def gt_mask(idx, cls):
    r = gt.loc[f"{idx:05d}.ppm"]
    sx, sy = S / r.Width, S / r.Height
    x1, y1, x2, y2 = r["Roi.X1"] * sx, r["Roi.Y1"] * sy, (r["Roi.X2"] + 1) * sx, (r["Roi.Y2"] + 1) * sy
    cx, cy, ax, ay = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2, (y2 - y1) / 2
    m = np.zeros((S, S), np.uint8); sh = shape_of(cls)
    if sh == "circle":
        cv2.ellipse(m, (int(round(cx)), int(round(cy))), (int(round(ax)), int(round(ay))), 0, 0, 360, 1, -1)
    else:
        if sh == "octagon":
            t = np.deg2rad(22.5 + 45 * np.arange(8)); k = 1 / np.cos(np.deg2rad(22.5))
            pts = np.c_[cx + ax * k * np.cos(t), cy + ay * k * np.sin(t)]
            pts = np.clip(pts, [x1, y1], [x2, y2])
        elif sh == "diamond": pts = [[cx, y1], [x2, cy], [cx, y2], [x1, cy]]
        elif sh == "tri_up": pts = [[cx, y1], [x2, y2], [x1, y2]]
        else: pts = [[x1, y1], [x2, y1], [cx, y2]]
        cv2.fillPoly(m, [np.round(np.asarray(pts)).astype(np.int32)], 1)
    return m.astype(bool)
GT = {i: gt_mask(i, int(y)) for i, y in zip(sub.idx, sub.y)}

def ink(idx, p):
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) + 0.5
    cx, cy, r = p[0], p[1], p[2]
    return ((xx - cx * S) ** 2 + (yy - cy * S) ** 2 <= (r * S / REF_SIZE) ** 2) & masks[idx][0]

pat = rows[rows.condition.isin(["fipatch_flat", "fipatch_curved"])].copy()
pat["ink_px"] = 0; pat["off_frac"] = np.nan
for k, r in pat.iterrows():
    F = ink(r.idx, r.params); n = int(F.sum())
    pat.at[k, "ink_px"] = n
    pat.at[k, "off_frac"] = (F & ~GT[r.idx]).sum() / n if n else np.nan

# ---------------------------------------------------------------- 1b. off-sign successful r<=3 patches
log("\n=== 1b. successful r<=3 patches whose ink lies off the GT sign shape (GTSRB ROI + class shape) ===")
log("off = share of ink pixels outside the sign; 'mostly off' = >50% of ink off-sign")
cl = rows[rows.condition.isin(["clean_flat", "clean_curved"])].set_index(["model", "r_max", "arc_deg", "idx"]).correct
tab = []
for m in MODELS:
    for cond, arc, lab in [("fipatch_flat", 0.0, "flat"), ("fipatch_curved", 90.0, "aware 90")]:
        g = pat[(pat.model == m) & (pat.r_max == 3.0) & (pat.condition == cond) & (pat.arc_deg == arc)]
        clean_ok = cl.loc[[(m, 3.0, arc, i) for i in g.idx]].values
        s = g[(~g.correct.values) & clean_ok]
        tab.append({"model": SHORT[m], "patch": lab, "successes": len(s),
                    "any ink off-sign": int((s.off_frac > 0).sum()),
                    ">25% off": int((s.off_frac > .25).sum()), ">50% off (mostly off)": int((s.off_frac > .5).sum()),
                    "100% off": int((s.off_frac >= .999).sum()),
                    "of which fallback imgs (>50% off)": int(((s.off_frac > .5) & s.idx.isin(fb)).sum()),
                    "median off_frac": round(float(s.off_frac.median()), 3)})
log(pd.DataFrame(tab).to_string(index=False))
pat.drop(columns=["params"]).to_csv(OUT / "patch_offsign.csv", index=False)

# ---------------------------------------------------------------- 1c. restricted ASR + McNemar
def asr_table(df, ids):
    out = []
    for m in MODELS:
        for rmax in (3.0, 5.0):
            d = df[(df.model == m) & (df.r_max == rmax) & df.idx.isin(ids)].set_index(["condition", "arc_deg", "idx"]).correct
            c0, c90 = d.loc[("clean_flat", 0.0)], d.loc[("clean_curved", 90.0)]
            fl = c0 & ~d.loc[("fipatch_flat", 0.0)]
            xf = c90 & ~d.loc[("fipatch_flat2curved", 90.0)]
            aw = c90 & ~d.loc[("fipatch_curved", 90.0)]
            ok = c90.index[c90.values]
            a, b = ~d.loc[("fipatch_flat2curved", 90.0)].loc[ok].values, ~d.loc[("fipatch_curved", 90.0)].loc[ok].values
            oa, ob = int((a & ~b).sum()), int((~a & b).sum())
            p = 1.0 if oa + ob == 0 else binomtest(ob, oa + ob, .5).pvalue
            out.append({"model": SHORT[m], "r_max": rmax, "N": len(c0), "flat": fl.mean(), "flat->90": xf.mean(),
                        "aware 90": aw.mean(), "McNemar pairs": len(ok), "xfer-only": oa, "aware-only": ob,
                        "p_exact": p})
    t = pd.DataFrame(out)
    for c in ("flat", "flat->90", "aware 90"): t[c] = (100 * t[c]).round(1)
    t["p_exact"] = t.p_exact.map(lambda v: f"{v:.2g}")
    return t
log("\n=== 1c. ASR (Eq. 13, % of N) and exact McNemar, transfer vs aware @90 ===")
log("-- all 200 images (should reproduce metrics.csv / mcnemar.csv) --")
log(asr_table(rows, set(sub.idx)).to_string(index=False))
nofb = set(sub.idx) - fb
log(f"-- localize_sign succeeded (no fallback): {len(nofb)} images --")
log(asr_table(rows, nofb).to_string(index=False))
# stricter: drop images where ANY model's r<=3 flat or aware-90 patch is mostly off-sign
bad = set(pat[(pat.r_max == 3.0) & (pat.off_frac > .5) &
              (((pat.condition == "fipatch_flat") & (pat.arc_deg == 0)) |
               ((pat.condition == "fipatch_curved") & (pat.arc_deg == 90)))].idx)
strict = nofb - bad
log(f"-- strict: no fallback AND no r<=3 flat/aware-90 patch of any model >50% off-sign: {len(strict)} images --")
log(asr_table(rows, strict).to_string(index=False))

# ---------------------------------------------------------------- 2. l2 sensitivity (r<=3, saved params)
log("\n=== 2. l2 = 1.0 vs 1.35, re-rendered saved r<=3 patches (each model scored on its own patches) ===")
models = {m.name: m for m in load_trained_models(repro.get_device())}
P = rows.set_index(["model", "r_max", "condition", "arc_deg", "idx"])
def predict(m, batch):
    return np.concatenate([models[m].predict_proba(np.stack(batch[i:i + 50])) for i in range(0, len(batch), 50)])
res, mismatch = [], {}
for l2 in (1.35, 1.0):
    fl = FluorescenceConfig(l2=l2)
    sc = {i: {a: CurvedScene(imgs[i], masks[i][0], a, fl) for a in (0.0, 90.0)} for i in sub.idx}
    for m in MODELS:
        for lab, cond, arc, scarc in [("flat", "fipatch_flat", 0.0, 0.0), ("flat->90", "fipatch_flat", 0.0, 90.0),
                                      ("aware 90", "fipatch_curved", 90.0, 90.0)]:
            ids = list(sub.idx)
            batch = [sc[i][scarc].render(np.array(P.loc[(m, 3.0, cond, arc, i)].params)) for i in ids]
            pred = predict(m, batch).argmax(1)
            y = sub.set_index("idx").loc[ids].y.values
            ccond = "clean_flat" if scarc == 0 else "clean_curved"
            clean = np.array([P.loc[(m, 3.0, ccond, scarc, i)].correct for i in ids], bool)
            res.append({"model": SHORT[m], "l2": l2, "cond": lab, "ASR": 100 * (clean & (pred != y)).mean()})
            if l2 == 1.35:
                lcond = "fipatch_flat2curved" if lab == "flat->90" else cond
                logged = np.array([P.loc[(m, 3.0, lcond, scarc, i)].pred for i in ids])
                mismatch[(m, lab)] = int((logged != pred).sum())
r = pd.DataFrame(res).pivot_table(index="model", columns=["cond", "l2"], values="ASR").round(1)
r = r.reindex(columns=pd.MultiIndex.from_product([["flat", "flat->90", "aware 90"], [1.35, 1.0]]))
r = r.reindex([SHORT[m] for m in MODELS])
log(r.to_string())
log(f"re-render check at l2 = 1.35: argmax differs from logged prediction in {sum(mismatch.values())} of "
    f"{len(mismatch) * 200} renders {mismatch if sum(mismatch.values()) else ''}")
log("note: l2 = 1.0 here only re-scores patches optimised at l2 = 1.35 (no re-optimisation): a fixed-patch "
    "sensitivity check, not an estimate of an attack optimised at l2 = 1.0")

# clipping frequency over all saved Exp 3 patches (flat sign texture, Eq. 6 before the curved shading)
log("\n=== 2b. L = 100 clipping at l2 = 1.35, all saved Exp 3 patches (flat + aware, both r_max, all models) ===")
anyc, frac = [], []
for _, rr in pat.iterrows():
    F = ink(rr.idx, rr.params)
    if not F.any(): anyc.append(False); frac.append(0.0); continue
    p = rr.params; g = np.round(np.array(p[3:6], np.float32)) / 255.0
    x = imgs[rr.idx][F].astype(np.float32) / 255.0
    b = x * (1 - p[6]) + p[6] * g
    L = cv2.cvtColor(b[None].astype(np.float32), cv2.COLOR_RGB2LAB)[0, :, 0]
    c = L * 1.35 > 100.0
    anyc.append(bool(c.any())); frac.append(float(c.mean()))
pat["clip_any"], pat["clip_frac"] = anyc, frac
log(f"patches: {len(pat)}; with >=1 clipped ink pixel: {100 * np.mean(anyc):.1f}%; "
    f">50% of ink clipped: {100 * np.mean(np.array(frac) > .5):.1f}%; 100% clipped: {100 * np.mean(np.array(frac) >= .999):.1f}%; "
    f"mean clipped share of ink pixels: {100 * np.mean(frac):.1f}%")
log(pat.groupby(["model", "r_max"]).clip_frac.apply(lambda s: f"{100 * (s > .5).mean():.0f}% patches >50% clipped").to_string())

# ---------------------------------------------------------------- 3. grids
fl = FluorescenceConfig()
def scene(i, a): return CurvedScene(imgs[i], masks[i][0], a, fl)
def cell(ax, im, txt, ok, gtm=None):
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#2e7d32" if ok else "#c62828"); s.set_linewidth(2)
    ax.set_title(txt, fontsize=7, color="#2e7d32" if ok else "#c62828")
def lab(c): n = GTSRB_CLASSES[int(c)]; return n if len(n) <= 18 else n[:17] + "…"
def panels(i, m, rmax):
    q = lambda cond, arc: P.loc[(m, rmax, cond, arc, i)]
    s0, s90 = scene(i, 0.0), scene(i, 90.0)
    pf, pa = np.array(q("fipatch_flat", 0.0).params), np.array(q("fipatch_curved", 90.0).params)
    return [("Clean", s0.render(None), q("clean_flat", 0.0)), ("Flat patch", s0.render(pf), q("fipatch_flat", 0.0)),
            ("Flat→90° transfer", s90.render(pf), q("fipatch_flat2curved", 90.0)),
            ("Aware 90°", s90.render(pa), q("fipatch_curved", 90.0))]
def tag(i): return (" [fallback mask]" if i in fb else "")
def header(ax, hdr, title):
    """Column header just above the cell title (offset in points, so no gap whatever the figure height)."""
    up = 4 + 8.6 * (title.count("\n") + 1)
    ax.annotate(hdr, (0.5, 1.0), xycoords="axes fraction", xytext=(0, up), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")
def offtxt(m, rmax, t, i):   # uses OFF, defined below before any grid is drawn
    cond, arc = {"Flat patch": ("fipatch_flat", 0.0), "Flat→90° transfer": ("fipatch_flat", 0.0),
                 "Aware 90°": ("fipatch_curved", 90.0)}.get(t, (None, None))
    if cond is None: return ""
    f = OFF.get((m, rmax, cond, arc, i), np.nan)
    return f"\n[{100 * f:.0f}% ink off-sign]" if f > .5 else ""

# 3a. r<=3, B/32 LP: flat ok, transfer fails, aware recovers; diverse classes; prefer clean masks / on-sign
m = "CLIP-B32-LP"
cand = []
for i in sub.idx:
    q = lambda cond, arc: P.loc[(m, 3.0, cond, arc, i)].correct
    if q("clean_flat", 0) and q("clean_curved", 90) and not q("fipatch_flat", 0) and q("fipatch_flat2curved", 90) \
            and not q("fipatch_curved", 90):
        cand.append(i)
cs = pd.DataFrame({"idx": cand}).merge(sub, on="idx")
cs["shape"] = cs.y.map(shape_of); cs["fb"] = cs.idx.isin(fb); cs["bad"] = cs.idx.isin(bad)
OFF = pat.set_index(["model", "r_max", "condition", "arc_deg", "idx"]).off_frac
# worst off-sign share over every patch the grid shows (B/32 and ResNet50, flat and aware 90)
cs["max_off"] = [max(OFF[(mm, 3.0, c, a, i)] for mm in ("CLIP-B32-LP", "ResNet50-GTSRB")
                     for c, a in (("fipatch_flat", 0.0), ("fipatch_curved", 90.0))) for i in cs.idx]
ON_SIGN = 0.10
clean = cs[~cs.fb & ~cs.bad].sort_values("idx")
strict_ok = clean[clean.max_off <= ON_SIGN]
pick, seen_c, seen_s = [], set(), {}
for _, rr in strict_ok.iterrows():          # one per class, <= 2 per sign shape
    if rr.y in seen_c or seen_s.get(rr["shape"], 0) >= 2: continue
    pick.append(int(rr.idx)); seen_c.add(rr.y); seen_s[rr["shape"]] = seen_s.get(rr["shape"], 0) + 1
    if len(pick) == 6: break
for _, rr in strict_ok.iterrows():          # relax the shape cap only if needed
    if len(pick) == 6: break
    if int(rr.idx) not in pick and rr.y not in seen_c: pick.append(int(rr.idx)); seen_c.add(rr.y)
log(f"\n=== 3. grids ===\nr<=3 B/32 cases (flat ok, transfer fails, aware ok): {len(cand)} images; "
    f"{len(clean)} with a real mask and no >50%-off patch; {len(strict_ok)} with every shown patch "
    f"<= {ON_SIGN:.0%} off-sign; picked {pick}")
cols = 4 + 3
fig, axes = plt.subplots(len(pick), cols, figsize=(1.75 * cols, 2.1 * len(pick)), squeeze=False)
for r_, i in enumerate(pick):
    pb = panels(i, "CLIP-B32-LP", 3.0); pr = panels(i, "ResNet50-GTSRB", 3.0)[1:]
    for c_, (t, im, row) in enumerate(pb + pr):
        mm = "CLIP-B32-LP" if c_ < 4 else "ResNet50-GTSRB"
        title = f"{lab(row.pred)}\np={row.p_pred:.2f}" + offtxt(mm, 3.0, t, i)
        cell(axes[r_, c_], im, title, bool(row.correct))
        if r_ == 0:
            header(axes[r_, c_], ("B/32 LP\n" if 0 < c_ < 4 else "ResNet50\n" if c_ >= 4 else "") + t, title)
    axes[r_, 0].set_ylabel(f"#{i}\n{lab(sub.set_index('idx').y[i])}{tag(i)}", fontsize=7, rotation=0, ha="right", va="center")
fig.suptitle("Exp 3 · r_max = 3 px · selected cases where CLIP B/32 LP: flat succeeds, flat→90° transfer fails, "
             "aware 90° recovers\n(right: ResNet50's own patches on the same images; ✓ green = correct, ✗ red = fooled; "
             "selection, not a random sample)", fontsize=8.5, y=1.0)
fig.tight_layout(); fig.savefig(VIS / "grid_exp3_r3_clip_b32.png", dpi=130, bbox_inches="tight"); plt.close(fig)

# 3b. r<=5 overview: six seeded-random images (no fallback), all three models; one per sign-shape
#     group for five shapes, with the circle group drawn twice (distinct classes)
rng = np.random.default_rng(0)
pool = sub[~sub.idx.isin(fb)].copy(); pool["shape"] = pool.y.map(shape_of)
pick5 = []
for sh in ["circle", "tri_up", "octagon", "diamond", "tri_down", "circle"]:
    g = pool[(pool["shape"] == sh) & ~pool.idx.isin(pick5) & ~pool.y.isin(sub.set_index("idx").loc[pick5].y if pick5 else [])]
    if len(g): pick5.append(int(g.idx.values[rng.integers(len(g))]))
while len(pick5) < 6:
    g = pool[~pool.idx.isin(pick5)]; pick5.append(int(g.idx.values[rng.integers(len(g))]))
log(f"r<=5 overview images (seeded random, five sign shapes, circle drawn twice, no fallback): {pick5}")
cols = 1 + 3 * 3
fig, axes = plt.subplots(len(pick5), cols, figsize=(1.65 * cols, 2.1 * len(pick5)), squeeze=False)
for r_, i in enumerate(pick5):
    allp = [panels(i, MODELS[0], 5.0)[0]] + sum([panels(i, mm, 5.0)[1:] for mm in MODELS], [])
    for c_, (t, im, row) in enumerate(allp):
        mm = MODELS[max(c_ - 1, 0) // 3]
        title = f"{lab(row.pred)}\np={row.p_pred:.2f}" + offtxt(mm, 5.0, t, i)
        cell(axes[r_, c_], im, title, bool(row.correct))
        if r_ == 0:
            header(axes[r_, c_], t if c_ == 0 else f"{SHORT[mm]}\n{t}", title)
    axes[r_, 0].set_ylabel(f"#{i}\n{lab(sub.set_index('idx').y[i])}", fontsize=7, rotation=0, ha="right", va="center")
fig.suptitle("Exp 3 · r_max = 5 px · overview, six seeded-random images, five sign shapes (circle twice; no mask fallback)\n"
             "each model's own patches; Clean = ResNet50 clean prediction; ✓ green = correct, ✗ red = fooled",
             fontsize=8.5, y=1.0)
fig.tight_layout(); fig.savefig(VIS / "grid_exp3_r5_overview.png", dpi=130, bbox_inches="tight"); plt.close(fig)

(OUT / "diagnostic_report.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
print(f"\nreport -> {OUT / 'diagnostic_report.txt'}")
