"""Cylindrical curved-surface model (extension of FIPatch, Sec. 7 "curved surfaces").

The flat sign image (texture, perturbation included) is wrapped onto a convex vertical
cylinder that bulges toward the camera and is viewed with a pinhole camera on the
cylinder's axis of symmetry.

Geometry (all lengths in pixels of the W x H texture):
  * arc_deg  = total angle the sign subtends on the cylinder (0 deg = flat sign).
  * Arc length is preserved: the sign's width W is the arc, so R = W / phi.
  * A texture column at arc position u (from the centre) sits at angle t = u / R:
        X = R sin t,   Z = R (1 - cos t)   (depth behind the front-most line)
  * Perspective from distance d = cam_dist * W in front of the front-most line:
        x' = X * d / (d + Z),   y' = Y * d / (d + Z)
    Scale at the centre column is 1, so the sign is not zoomed; it only foreshortens
    toward the sides. Pixels beyond the projected edges replicate the border.
  * Shading: Lambert's cosine law. Ambient light and UV excitation come from the
    camera direction, so the surface normal at angle t gives a luminance factor cos t.
    It multiplies the LAB L channel of the warped image (sign, ink and glow alike).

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
