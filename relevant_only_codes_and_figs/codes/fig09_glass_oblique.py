#!/usr/bin/env python3
"""Figure 9 (v8b): the v7 transparent-shell illustration seen from an oblique 3D camera,
so that both lines of sight (at their correct latitudes) can be drawn in perspective.
Claude (Anthropic), 2026-11-22.  Writes glass_oblique_render.npz."""
import os, time
from pathlib import Path
import numpy as np
import model3d as M
import glass as G
import glass3d as G3

HERE = Path(__file__).resolve().parent
SC = float(os.environ.get("RENDER_SCALE", "1"))

def main():
    c, h, v = G3.camera()
    NH, NV, ND = int(1600 * SC), int(1350 * SC), int(460 * max(SC, 0.5))
    hh = np.linspace(-10.5, 11.5, NH); vv = np.linspace(-8.0, 10.6, NV); dd = np.linspace(13.0, -13.0, ND)
    step = abs(dd[1] - dd[0])
    Hh, Vv = np.meshgrid(hh, vv)
    I = np.zeros((NV, NH, 3), np.float32); Tr = np.ones((NV, NH), np.float32)
    glass = np.array([0.70, 0.82, 0.95], np.float32)
    hot = np.array([1.00, 0.86, 0.45]); warm = np.array([1.0, 0.45, 0.12]); cool = np.array([0.62, 0.06, 0.12])
    t0 = time.time()
    for k, d in enumerate(dd):
        p = Hh[None] * h[:, None, None] + Vv[None] * v[:, None, None] + d * c[:, None, None]
        shell, fg, zz, hid = G.fields(p)
        x = zz[..., None]
        ramp = np.where(x < 0.5, (1 - 2 * x) * hot + 2 * x * warm, (2 - 2 * x) * warm + (2 * x - 1) * cool)
        e = (shell * (1 - fg))[..., None] * glass * 0.55 + (fg * 1.3)[..., None] * ramp \
            + (hid * 2.4)[..., None] * np.array([1.0, 0.78, 0.40])
        dtau = (shell * 0.25 + fg * 0.9 + hid * 0.5) * step
        a_ = 1 - np.exp(-dtau)
        I += (Tr * np.where(dtau > 1e-6, a_ / np.maximum(dtau, 1e-6), 1.0) * step)[..., None] * e
        Tr *= np.exp(-dtau)
        if k % 100 == 0: print(k, round(time.time() - t0, 1), flush=True)
    np.savez_compressed(HERE / os.environ.get("RENDER_OUT", "glass_oblique_render.npz"), image=I, h=hh, v=vv, c=c, hvec=h, vvec=v)
    print("done", round(time.time() - t0, 1))

if __name__ == "__main__":
    main()
