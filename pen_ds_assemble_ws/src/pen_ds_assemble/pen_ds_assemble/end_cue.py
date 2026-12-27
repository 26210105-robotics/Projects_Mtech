"""Which end of a cap is OPEN, from the colour image: the open end is flat (the silhouette stops sharply),
the closed top is a dome (the darkness fades out over the dome radius, ~5 mm = ~2.5 px at 1.1 m).

Vision_assembly's own end-shape test works on the binary mask and needs ~0.5 mm/px; at the overhead
camera's ~1.9 mm/px it gives 'unknown'. Here the grey levels are sampled sub-pixel along the part axis,
summed across it, and the 20 %->80 % rise distance of that profile is compared at the two ends.
Measured 2026-12-14 on the real cap: flat end 1.31 px, dome end 2.45 px.
"""
from __future__ import annotations

import cv2
import numpy as np


def axis_profile(color, p0, p1, half_w_px=6.0, ext_px=5.0, step=0.25):
    """(s, darkness summed across the axis, axis length) along p0 -> p1 (pixels), extended ext_px each side."""
    g = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY).astype(np.float32)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    u = (p1 - p0) / L
    n = np.array([-u[1], u[0]])
    s = np.arange(-ext_px, L + ext_px + 1e-6, step)
    t = np.arange(-half_w_px, half_w_px + 1e-6, step)
    S, T = np.meshgrid(s, t, indexing="ij")
    X = (p0[0] + S * u[0] + T * n[0]).astype(np.float32)
    Y = (p0[1] + S * u[1] + T * n[1]).astype(np.float32)
    v = cv2.remap(g, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    edge = np.r_[v[:, :4].ravel(), v[:, -4:].ravel(), v[:6].ravel(), v[-6:].ravel()]
    B = max(float(np.percentile(edge, 75)), 1.0)                 # local sheet brightness
    d = np.clip((B - v) / B, 0, 1)
    return s, d.sum(1) * step, L


def rise_widths(s, prof, L):
    """20->80 % rise distance (px) of the profile at the p0 end and at the p1 end."""
    mid = (s > 0.3 * L) & (s < 0.7 * L)
    body = float(np.median(prof[mid])) if mid.any() else 0.0
    if body <= 0:
        raise ValueError("no dark part along the axis")
    out = []
    for side in (0, 1):
        sel = s < 0.5 * L if side == 0 else s > 0.5 * L
        inward = s[sel] if side == 0 else L - s[sel]
        o = np.argsort(inward)
        x, y = inward[o], np.maximum.accumulate(prof[sel][o] / body)
        out.append(float(np.interp(0.8, y, x) - np.interp(0.2, y, x)))
    return out[0], out[1]


def flat_end(color, p0_px, p1_px, min_ratio=1.3, min_diff_px=0.4):
    """Returns (index of the flat end: 0 = p0, 1 = p1, or None if unclear, (rise0, rise1))."""
    s, prof, L = axis_profile(color, p0_px, p1_px)
    r0, r1 = rise_widths(s, prof, L)
    lo, hi = sorted((r0, r1))
    if hi - lo < min_diff_px or hi < min_ratio * lo:
        return None, (r0, r1)
    return (0 if r0 < r1 else 1), (r0, r1)
