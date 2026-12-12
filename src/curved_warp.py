"""Cylindrical curved-surface model (extension of FIPatch, Sec. 7 "curved surfaces").

The flat sign image is wrapped onto a convex vertical cylinder that bulges toward the
camera and is viewed with a pinhole camera on the cylinder's axis of symmetry.

Geometry (all lengths in pixels of the W x H texture):
  * arc_deg  = total angle the sign subtends on the cylinder (0 deg = flat sign).
  * Arc length is preserved: the sign's width W is the arc, so R = W / phi.
  * A texture column at arc position u (from the centre) sits at angle t = u / R:
        X = R sin t,   Z = R (1 - cos t)   (depth behind the front-most line)
  * Perspective from distance d = cam_dist * W in front of the front-most line:
        x' = X * d / (d + Z),   y' = Y * d / (d + Z)
    Scale at the centre column is 1, so the sign is not zoomed; it only foreshortens
    toward the sides.

Two renderers share this geometry:

  CylindricalWarp (Exp 1, kept for diagnostics). Warps an already-rendered uint8 image
    (ink and glow applied and clipped in flat space), replicates the border, then
    multiplies LAB L by cos t and clips again.

  CurvedScene (Exp 2). One radiometric step in the camera view:
      1. flat sign space: ink-blended reflectance B (Eq. 3) and L-gain map G (Eq. 6:
         l2 on the ink, l1 on the rest of the sign, 1 elsewhere);
      2. B and G are warped with the surface (float, bilinear), so the patch bends;
      3. L_view = clip(L(B_w) * G_w * cos t, 0, 100): ambient reflection and the
         fluorescent glow are both Lambertian (light and UV lamp at the camera), so
         both scale with cos t and the glow attenuates toward the curved edges;
         a single clip, as at a camera sensor; one rounding to uint8.
    Outside the projected sign the view shows a constant fill (cv2.BORDER_CONSTANT)
    equal to the mean colour of the clean image's 1-px frame, with no shading,
    instead of replicated edge streaks. At 0 deg it reduces exactly to Eq. 6-7.

The output has the same size as the input, so it plugs into the same classifiers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

CURVATURE_ANGLES = (0.0, 15.0, 30.0, 45.0, 60.0, 90.0)


@dataclass(frozen=True)
class CylinderConfig:
    arc_deg: float
    cam_dist: float = 3.0   # camera distance in units of sign width (assumption)
    lambert: bool = True


class CylindricalWarp:
    def __init__(self, h: int, w: int, cfg: CylinderConfig):
        self.h, self.w, self.cfg = h, w, cfg
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        xc = xx + 0.5 - w / 2.0   # output pixel centres, origin at the image centre
        yc = yy + 0.5 - h / 2.0
        phi = math.radians(cfg.arc_deg)
        if phi <= 0:
            self.map_x = (xx).astype(np.float32)
            self.map_y = (yy).astype(np.float32)
            self.shade = np.ones((h, w), np.float32)
            self.identity = True
            return
        self.identity = False
        R = w / phi
        d = cfg.cam_dist * w
        t = np.linspace(-phi / 2, phi / 2, 16385)
        Z = R * (1.0 - np.cos(t))
        s = d / (d + Z)
        xp = R * np.sin(t) * s                    # monotonic in t for phi < pi
        theta = np.interp(xc, xp, t)              # invert x'(t); clamps outside the sign
        s_at = d / (d + R * (1.0 - np.cos(theta)))
        u = R * theta                             # arc length = texture x offset
        self.map_x = (u + w / 2.0 - 0.5).astype(np.float32)
        self.map_y = (yc / s_at + h / 2.0 - 0.5).astype(np.float32)
        self.shade = np.cos(theta).astype(np.float32) if cfg.lambert else np.ones((h, w), np.float32)

    def _render(self, img: np.ndarray, sl=(slice(None), slice(None))) -> np.ndarray:
        warped = cv2.remap(img, self.map_x[sl], self.map_y[sl], interpolation=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        if not self.cfg.lambert:
            return warped
        lab = cv2.cvtColor(warped.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        lab[..., 0] = np.clip(lab[..., 0] * self.shade[sl], 0.0, 100.0)
        rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)
        return np.round(rgb * 255.0).astype(np.uint8)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        if self.identity:
            return img.copy()
        return self._render(img)

    def apply_delta(self, base_view: np.ndarray, tex: np.ndarray, box) -> np.ndarray:
        """== self(tex), given base_view = self(img) and tex differing from img only inside
        box = (y0, y1, x0, x1). Recomputes only output pixels whose bilinear footprint can
        reach the box (border replication is accounted for at image edges)."""
        if box is None:
            return base_view.copy()
        if self.identity:
            return tex.copy()
        y0, y1, x0, x1 = box
        lo_x = -np.inf if x0 == 0 else x0 - 1
        hi_x = np.inf if x1 == self.w else x1
        lo_y = -np.inf if y0 == 0 else y0 - 1
        hi_y = np.inf if y1 == self.h else y1
        m = (self.map_x >= lo_x) & (self.map_x <= hi_x) & (self.map_y >= lo_y) & (self.map_y <= hi_y)
        rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        out = base_view.copy()
        if rows.size:
            sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
            out[sl] = self._render(tex, sl)
        return out


_CACHE: dict[tuple[int, int, CylinderConfig], CylindricalWarp] = {}


def get_warp(h: int, w: int, arc_deg: float, cam_dist: float = 3.0, lambert: bool = True) -> CylindricalWarp:
    key = (h, w, CylinderConfig(float(arc_deg), cam_dist, lambert))
    if key not in _CACHE:
        _CACHE[key] = CylindricalWarp(h, w, key[2])
    return _CACHE[key]


# ---------------------------------------------------------------------------
# Exp 2: physically consistent ink + lighting in one radiometric step
# ---------------------------------------------------------------------------
class CylinderGeometry:
    """Backward maps (view -> flat sign) with out-of-sign pixels sent outside the image,
    so cv2.BORDER_CONSTANT fills them; per-pixel cos t shading (1 off the sign)."""

    def __init__(self, h: int, w: int, arc_deg: float, cam_dist: float = 3.0):
        self.h, self.w, self.arc_deg = h, w, arc_deg
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        xc, yc = xx + 0.5 - w / 2.0, yy + 0.5 - h / 2.0
        phi = math.radians(arc_deg)
        R, d = w / phi, cam_dist * w
        t = np.linspace(-phi / 2, phi / 2, 16385)
        xp = R * np.sin(t) * d / (d + R * (1.0 - np.cos(t)))
        inside_x = np.abs(xc) <= xp[-1]
        theta = np.interp(xc, xp, t)
        s_at = d / (d + R * (1.0 - np.cos(theta)))
        map_x = R * theta + w / 2.0 - 0.5
        map_y = yc / s_at + h / 2.0 - 0.5
        on_sign = inside_x & (map_y >= -0.5) & (map_y <= h - 0.5)
        map_x[~inside_x] = -8.0          # -> BORDER_CONSTANT (well outside the bilinear footprint)
        self.map_x, self.map_y = map_x.astype(np.float32), map_y.astype(np.float32)
        self.shade = np.where(on_sign, np.cos(theta), 1.0).astype(np.float32)
        self.on_sign = on_sign
        self.edge_shade = math.cos(phi / 2)


_GEOM: dict[tuple, CylinderGeometry] = {}


def get_geometry(h: int, w: int, arc_deg: float, cam_dist: float = 3.0) -> CylinderGeometry:
    key = (h, w, float(arc_deg), cam_dist)
    if key not in _GEOM:
        _GEOM[key] = CylinderGeometry(h, w, arc_deg, cam_dist)
    return _GEOM[key]


def border_fill(img: np.ndarray) -> tuple[float, float, float]:
    """Mean colour of the image's 1-px frame (float RGB in [0, 1]); computed from the clean
    image only, so it never depends on the patch."""
    f = np.concatenate([img[0], img[-1], img[1:-1, 0], img[1:-1, -1]]).astype(np.float64) / 255.0
    return tuple(float(v) for v in f.mean(0))


class CurvedScene:
    """One clean sign image (with its legal region A) on a cylinder of a given arc.

    render(params) -> uint8 camera view of the sign with the FIPatch circle `params`;
    render(None)   -> clean (untriggered) view. arc 0 delegates to render_fipatch (Eq. 7)."""

    def __init__(self, img: np.ndarray, mask_a: np.ndarray, arc_deg: float, fluo=None, cam_dist: float = 3.0):
        from .fipatch_core import FluorescenceConfig
        self.img, self.A = img, mask_a
        self.fluo = fluo or FluorescenceConfig()
        self.arc_deg = float(arc_deg)
        self.flat = self.arc_deg <= 0
        if self.flat:
            self.clean = img.copy()
            return
        h, w = img.shape[:2]
        self.g = get_geometry(h, w, self.arc_deg, cam_dist)
        self.fill = border_fill(img)
        self.xf = img.astype(np.float32) / 255.0
        self.ones = np.ones((h, w), np.float32)
        self.clean = self._view(self.xf, self.ones)

    def _view(self, B: np.ndarray, G: np.ndarray, sl=(slice(None), slice(None))) -> np.ndarray:
        g = self.g
        mx, my = g.map_x[sl], g.map_y[sl]
        Bw = cv2.remap(B, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=self.fill)
        Gw = cv2.remap(G, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                       borderValue=1.0)
        lab = cv2.cvtColor(Bw, cv2.COLOR_RGB2LAB)
        lab[..., 0] = np.clip(lab[..., 0] * Gw * g.shade[sl], 0.0, 100.0)
        rgb = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0.0, 1.0)
        return np.round(rgb * 255.0).astype(np.uint8)

    def render(self, params=None, fast: bool = False) -> np.ndarray:
        from .fipatch_core import ink_components_box, render_fipatch
        if params is None:
            return self.clean.copy()
        if self.flat:
            return render_fipatch(self.img, self.A, params, self.fluo)
        blend, gain, box = ink_components_box(self.img, self.A, params, self.fluo)
        if box is None:
            return self.clean.copy()
        y0, y1, x0, x1 = box
        B = self.xf.copy()
        B[y0:y1, x0:x1] = blend
        G = self.ones.copy()
        G[y0:y1, x0:x1] = gain
        if not fast:
            return self._view(B, G)
        # Only view pixels whose bilinear footprint reaches the changed box can differ.
        g = self.g
        m = (g.map_x >= x0 - 1) & (g.map_x <= x1) & (g.map_y >= y0 - 1) & (g.map_y <= y1)
        rows, cols = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
        out = self.clean.copy()
        if rows.size:
            sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
            out[sl] = self._view(B, G, sl)
        return out
