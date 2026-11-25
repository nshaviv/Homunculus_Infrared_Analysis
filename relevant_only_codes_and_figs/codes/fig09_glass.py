#!/usr/bin/env python3
"""Figure 9 (v7): illustration of the model geometry.  Claude (Anthropic), 2026-11-22.

The Homunculus is drawn as a clean, transparent shell (the Smith 2006 shape fitted to
the HST lobes, R(lat) = v(lat) t_kin), seen from the side so that the lines of sight
are visible.  The hidden hot component and its heated foreground are shell-shaped
caps on the line of sight through the star: the hot component at R_h, and the
foreground on the near-lobe wall in front of it, coloured from hot (inner face) to
cool (outer face).  Writes glass_render.npz."""
import os, time
from pathlib import Path
import numpy as np
import model3d as M

HERE = Path(__file__).resolve().parent
PHI = np.radians(float(os.environ.get("PHI_DEG", "-90")))
SC = float(os.environ.get("RENDER_SCALE", "1"))
S = M.TEX_SCALE                                       # HST-matched scale (arcsec)
RH = M.RH * S
CAP = 0.42                                            # angular half-size of the hidden cap (rad)
LAT_H = np.radians(float(os.environ.get("LAT_H", "68")))   # illustrative direction of the hidden component
U = np.array([np.cos(LAT_H), 0.0, np.sin(LAT_H)])            # in the plane of the line of sight and the axis
PH = RH * U                                                  # its centre (arcsec, HST scale)
RD = M.RDISK * S

def camera(phi=PHI):
    c = np.cos(phi) * M.n + np.sin(phi) * M.ex
    return c, np.cross(M.ey, c), M.ey

def fields(p):
    q = p / S
    r = np.sqrt((q**2).sum(0)) + 1e-6
    lat = np.degrees(np.arcsin(np.clip(q[2] / r, -1, 1)))
    R = M.R_of(lat); w = 0.028 * R + 0.06
    d = r - R
    shell = np.exp(-0.5 * (d / w) ** 2)
    sh = (1,) + (1,) * (p.ndim - 1)
    uu = U.reshape(3, *[1] * (p.ndim - 1)); nn = M.n.reshape(3, *[1] * (p.ndim - 1))
    rr = np.sqrt((p**2).sum(0)) + 1e-6
    ang = np.arccos(np.clip((p * uu).sum(0) / rr, -1, 1))
    capw = np.clip(1 - (ang / CAP) ** 4, 0, 1)
    # hidden hot component: a shell-shaped cap at R_h
    hid = np.exp(-0.5 * ((rr - RH) / 0.30) ** 2) * capw
    # heated foreground: the patch of lobe wall on the line of sight in front of it
    rel = p - PH.reshape(3, *[1] * (p.ndim - 1))
    along = (rel * nn).sum(0); perp = np.sqrt(np.clip((rel**2).sum(0) - along**2, 0, None))
    fg_w = 2.2 * w
    fgw = np.clip(1 - (perp / RD) ** 4, 0, 1) * (along > 0.3)
    fg = np.exp(-0.5 * (d / fg_w) ** 6) * fgw
    zz = np.clip((d + fg_w * 1.2) / (2.4 * fg_w), 0, 1)   # 0 inner (hot) -> 1 outer (cool)
    return shell, fg, zz, hid

def main():
    c, h, v = camera()
    NH, NV, ND = int(1500 * SC), int(1220 * SC), int(460 * max(SC, 0.5))
    hh = np.linspace(-13.0, 13.0, NH); vv = np.linspace(-10.0, 11.2, NV); dd = np.linspace(12.5, -12.5, ND)
    step = abs(dd[1] - dd[0])
    Hh, Vv = np.meshgrid(hh, vv)
    I = np.zeros((NV, NH, 3), np.float32); Tr = np.ones((NV, NH), np.float32)
    glass = np.array([0.70, 0.82, 0.95], np.float32)
    hot = np.array([1.00, 0.86, 0.45]); warm = np.array([1.0, 0.45, 0.12]); cool = np.array([0.62, 0.06, 0.12])
    t0 = time.time()
    for k, d in enumerate(dd):
        p = Hh[None] * h[:, None, None] + Vv[None] * v[:, None, None] + d * c[:, None, None]
        shell, fg, zz, hid = fields(p)
        x = zz[..., None]
        ramp = np.where(x < 0.5, (1 - 2 * x) * hot + 2 * x * warm, (2 - 2 * x) * warm + (2 * x - 1) * cool)
        e = (shell * (1 - fg))[..., None] * glass * 0.55 + (fg * 1.3)[..., None] * ramp \
            + (hid * 2.4)[..., None] * np.array([1.0, 0.78, 0.40])
        dtau = (shell * 0.25 + fg * 0.9 + hid * 0.5) * step
        a_ = 1 - np.exp(-dtau)
        I += (Tr * np.where(dtau > 1e-6, a_ / np.maximum(dtau, 1e-6), 1.0) * step)[..., None] * e
        Tr *= np.exp(-dtau)
        if k % 100 == 0: print(k, round(time.time() - t0, 1), flush=True)
    np.savez_compressed(HERE / os.environ.get("RENDER_OUT", "glass_render.npz"), image=I, h=hh, v=vv, c=c, hvec=h, vvec=v)
    print("done", round(time.time() - t0, 1))

if __name__ == "__main__":
    main()
