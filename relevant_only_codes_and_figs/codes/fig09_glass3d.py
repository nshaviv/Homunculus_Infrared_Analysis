#!/usr/bin/env python3
"""Figure 9 (v8): transparent-shell illustration with the two lines of sight rendered
inside the volume.  Claude (Anthropic), 2026-11-22.

Rays (model geometry, scaled to the HST lobes):
  Area 2: in the plane of the line of sight and the axis, crossing the front wall at
          latitude 80 deg, then the empty interior, then the rear wall.
  Area 1: tangent to the inner surface of the wall at latitude 60 deg (limb): it
          crosses a single wall and never enters the interior.
The aperture footprints (the patch of wall seen through each aperture) are marked
on the walls.  The hidden hot component and its heated foreground are shell-shaped
caps inside the near lobe.  Oblique camera: azimuth AZ about the projected polar
axis, elevation EL.  Writes glass3d_render.npz."""
import os, time
from pathlib import Path
import numpy as np
import model3d as M
import glass as G

HERE = Path(__file__).resolve().parent
AZ = np.radians(float(os.environ.get("AZ_DEG", "-55")))
EL = np.radians(float(os.environ.get("EL_DEG", "18")))
SC = float(os.environ.get("RENDER_SCALE", "1"))
S = M.TEX_SCALE

# rays: (X, Y) on the sky in model arcsec, from the latitude search
RAYS = {
    "Area 2": dict(X=0.0, Y=4.92, half=0.95),
    "Area 1": dict(X=-3.95, Y=5.00, half=0.45),
}
for r in RAYS.values():
    r["P"] = (r["X"] * M.ex + r["Y"] * M.ey) * S
LINE_R = 0.05

def camera(az=AZ, el=EL):
    c0 = np.cos(az) * M.n + np.sin(az) * M.ex
    h = np.cross(M.ey, c0)
    v0 = M.ey
    c = np.cos(el) * c0 + np.sin(el) * v0
    v = np.cross(c, h)
    return c, h, v

def extra(p):
    """Line tubes and aperture footprints on the walls."""
    sh = p.shape[1:]
    nn = M.n.reshape(3, *[1] * len(sh))
    q = p / S
    r = np.sqrt((q**2).sum(0)) + 1e-6
    lat = np.degrees(np.arcsin(np.clip(q[2] / r, -1, 1)))
    R = M.R_of(lat); w = 0.028 * R + 0.06
    wall = np.exp(-0.5 * ((r - R) / (1.7 * w)) ** 2)
    x = (p * M.ex.reshape(3, *[1] * len(sh))).sum(0); y = (p * M.ey.reshape(3, *[1] * len(sh))).sum(0)
    tube = np.zeros(sh, np.float32); foot = np.zeros(sh, np.float32); edge = np.zeros(sh, np.float32)
    for name, rr in RAYS.items():
        dx = x - rr["P"] @ M.ex; dy = y - rr["P"] @ M.ey
        tube += np.exp(-0.5 * (dx**2 + dy**2) / LINE_R**2)
        m = np.maximum(np.abs(dx), np.abs(dy)) / rr["half"]
        if name == "Area 1":            # grazing: the seen area is a soft patch along the limb
            foot += wall * np.exp(-0.5 * (np.maximum(m - 0.6, 0) / 0.25) ** 2)
        else:
            edge += wall * np.exp(-0.5 * ((m - 1.0) / 0.03) ** 2)
    return tube, foot, edge

def main():
    c, h, v = camera()
    NH, NV, ND = int(1600 * SC), int(1350 * SC), int(520 * max(SC, 0.5))
    hh = np.linspace(-10.5, 11.5, NH); vv = np.linspace(-8.0, 10.6, NV); dd = np.linspace(13.0, -13.0, ND)
    step = abs(dd[1] - dd[0])
    Hh, Vv = np.meshgrid(hh, vv)
    I = np.zeros((NV, NH, 3), np.float32); Tr = np.ones((NV, NH), np.float32); Lc = np.zeros((NV, NH), np.float32)
    glass = np.array([0.70, 0.82, 0.95], np.float32)
    hot = np.array([1.00, 0.86, 0.45]); warm = np.array([1.0, 0.45, 0.12]); cool = np.array([0.62, 0.06, 0.12])
    t0 = time.time()
    for k, d in enumerate(dd):
        p = Hh[None] * h[:, None, None] + Vv[None] * v[:, None, None] + d * c[:, None, None]
        shell, fg, zz, hid = G.fields(p)
        tube, foot, edge = extra(p)
        x = zz[..., None]
        rn = np.sqrt((p**2).sum(0)) + 1e-6
        rim = (1 - np.abs((p * c[:, None, None]).sum(0) / rn)) ** 2.5     # glassy edges
        ramp = np.where(x < 0.5, (1 - 2 * x) * hot + 2 * x * warm, (2 - 2 * x) * warm + (2 * x - 1) * cool)
        e = (shell * (1 - fg) * (0.25 + 1.6 * rim))[..., None] * glass * 0.6 + (fg * 1.3)[..., None] * ramp \
            + (hid * 2.4)[..., None] * np.array([1.0, 0.78, 0.40]) \
            + (foot * 0.55 + edge * 2.8)[..., None] * np.array([0.92, 0.97, 1.0])
        dtau = (shell * 0.9 + fg * 0.9 + hid * 0.5) * step
        Lc += Tr * tube * step
        a_ = 1 - np.exp(-dtau)
        I += (Tr * np.where(dtau > 1e-6, a_ / np.maximum(dtau, 1e-6), 1.0) * step)[..., None] * e
        Tr *= np.exp(-dtau)
        if k % 100 == 0: print(k, round(time.time() - t0, 1), flush=True)
    np.savez_compressed(HERE / os.environ.get("RENDER_OUT", "glass3d_render.npz"), image=I, lines=Lc, h=hh, v=vv, c=c, hvec=h, vvec=v)
    print("done", round(time.time() - t0, 1))

if __name__ == "__main__":
    main()
