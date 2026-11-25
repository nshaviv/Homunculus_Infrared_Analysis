#!/usr/bin/env python3
"""Figure 9 (v8b) layout: lines of sight and aperture squares projected in 3D.  Each
point of a line is classified (outside the shell / inside a wall / in the empty
interior) and dimmed by the shell material between it and the camera.
Claude (Anthropic), 2026-11-22."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
import model3d as M
import glass as G
import glass3d as G3

HERE = M.HERE
d = np.load(HERE / os.environ.get("RENDER_IN", "glass_oblique_render.npz"))
I, hh, vv, c, hv, vv_ = d["image"], d["h"], d["v"], d["c"], d["hvec"], d["vvec"]
k = np.percentile(I.max(-1), 99.6)
neb = np.clip(1 - np.exp(-1.6 * I / k), 0, 1)
H, W, _ = neb.shape
yy, xx = np.mgrid[0:H, 0:W]
rad = np.hypot((xx - W * 0.55) / W, (yy - H * 0.5) / H)
bgc = np.array([0.035, 0.05, 0.10])[None, None] * (1.25 - 0.9 * rad[..., None])
img = np.clip(bgc * (1 - neb.max(-1, keepdims=True)) + neb, 0, 1)
S = M.TEX_SCALE
proj = lambda p: (p @ hv, p @ vv_)

def wallf(p):
    q = p / S; r = np.linalg.norm(q, axis=-1); lat = np.degrees(np.arcsin(np.clip(q[..., 2] / np.maximum(r, 1e-9), -1, 1)))
    R = M.R_of(lat); return (r - R) * S, (0.028 * R + 0.06) * S

def transmission(p, ds=0.05, dmax=16.0):
    s = np.arange(ds / 2, dmax, ds)
    q = p[:, None, :] + s[None, :, None] * c[None, None, :]
    shell, fg, zz, hid = G.fields(np.moveaxis(q, -1, 0))
    return np.exp(-((shell * 0.25 + fg * 0.9 + hid * 0.5) * ds).sum(-1) * 3.0)   # exaggerated for legibility

plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "Times New Roman"],
                     "mathtext.fontset": "stix", "font.size": 9})
FW = 7.0; FH = FW * (vv[-1] - vv[0]) / (hh[-1] - hh[0])
fig = plt.figure(figsize=(FW, FH), facecolor="#090d1a")
ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
ax.imshow(img, extent=(hh[0], hh[-1], vv[0], vv[-1]), origin="lower", interpolation="lanczos")
ax.set_xlim(hh[0], hh[-1]); ax.set_ylim(vv[0], vv[-1])
TXT = "#ece9e2"; LC = np.array(matplotlib.colors.to_rgb("#f7f5f0"))
halo = [pe.withStroke(linewidth=2.6, foreground="#090d1a")]

def draw_ray(name, s0, s1):
    r = G3.RAYS[name]
    s = np.linspace(s0, s1, 1600)
    P = r["P"][None] + s[:, None] * M.n[None]
    f, w = wallf(P)
    inwall = np.abs(f) < 1.6 * w
    void = (f < 0) & ~inwall
    T = transmission(P)
    h, v = proj(P)
    seg = np.stack([np.column_stack([h[:-1], v[:-1]]), np.column_stack([h[1:], v[1:]])], 1)
    Tm = 0.5 * (T[:-1] + T[1:]); wm = inwall[:-1] | inwall[1:]; vm = void[:-1] & void[1:]
    base = np.zeros((len(seg), 4)); base[:, :3] = LC
    base[:, 3] = np.where(vm, 0.30, 1.0) * (0.25 + 0.75 * Tm)
    lw = np.where(wm, 2.0, np.where(vm, 0.55, 0.75))
    glow = base.copy(); glow[:, 3] *= 0.18
    ax.add_collection(LineCollection(seg, colors=glow, linewidths=lw * 4.0, capstyle="round"))
    ax.add_collection(LineCollection(seg, colors=base, linewidths=lw, capstyle="round"))
    # arrow toward the observer
    ax.annotate("", xy=(h[-1], v[-1]), xytext=(h[-25], v[-25]),
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.2", color=LC, lw=0.75))
    return h, v, s, f

def square_on_wall(name, which):
    """Aperture square lifted onto the wall crossing (which = 'front' | 'rear' | 'tangent')."""
    r = G3.RAYS[name]; half = r["half"] * S
    t = np.linspace(-1, 1, 40)
    sq = np.concatenate([np.column_stack([t, -np.ones(40)]), np.column_stack([np.ones(40), t]),
                         np.column_stack([-t, np.ones(40)]), np.column_stack([-np.ones(40), -t])]) * half
    pts = []
    for a, b in sq:
        base = r["P"] + a * M.ex + b * M.ey
        s = np.linspace(-14, 14, 2801); P = base[None] + s[:, None] * M.n[None]
        f, _ = wallf(P); kk = np.where(np.sign(f[:-1]) != np.sign(f[1:]))[0]
        if which == "tangent":
            sw = s[kk.max()] if len(kk) else s[np.argmin(f)]
        elif len(kk) == 0:
            continue
        else:
            sw = s[kk.max()] if which == "front" else s[kk.min()]
        pts.append(base + sw * M.n)
    P = np.array(pts); T = transmission(P); h, v = proj(P)
    seg = np.stack([np.column_stack([h[:-1], v[:-1]]), np.column_stack([h[1:], v[1:]])], 1)
    rgba = np.zeros((len(seg), 4)); rgba[:, :3] = LC; rgba[:, 3] = 0.35 + 0.65 * 0.5 * (T[:-1] + T[1:])
    ax.add_collection(LineCollection(seg, colors=rgba, linewidths=0.7))

h2, v2, s2, f2 = draw_ray("Area 2", -6.0, 12.6)
h1, v1, s1, f1 = draw_ray("Area 1", -2.0, 12.6)
square_on_wall("Area 2", "front"); square_on_wall("Area 2", "rear"); square_on_wall("Area 1", "tangent")
ax.text(h2[0] - 0.2, v2[0], r"Area 2 ($|\theta|\simeq80^\circ$)", color=TXT, ha="right", va="center", path_effects=halo)
ax.text(h1[0] - 0.2, v1[0], r"Area 1 ($|\theta|\simeq60^\circ$)", color=TXT, ha="right", va="center", path_effects=halo)
hx, hy = proj(G.PH)
ax.annotate("hot hidden\ncomponent", xy=(hx, hy - 0.4), xytext=(hx - 2.8, hy - 4.0), color="#ffd58f", ha="center",
            path_effects=halo, arrowprops=dict(arrowstyle="-", color="#ffd58f", lw=0.5, shrinkA=2, shrinkB=1))
sF = np.linspace(0, 10, 5001); Pf = G.PH[None] + sF[:, None] * M.n[None]
ff, _ = wallf(Pf); fx, fy = proj(Pf[np.argmin(np.abs(ff))])
ax.annotate("heated\nforeground", xy=(fx, fy - 0.3), xytext=(fx + 2.0, fy - 3.6), color="#ff9b6b", ha="center",
            path_effects=halo, arrowprops=dict(arrowstyle="-", color="#ff9b6b", lw=0.5, shrinkA=2, shrinkB=1))
sx, sy = proj(np.zeros(3))
ax.plot(sx, sy, marker="*", ms=7, color="white", zorder=7)
ax.text(sx - 0.3, sy - 0.6, r"$\eta$ Car", color=TXT, ha="right", path_effects=halo)
for ext in ("pdf", "png"):
    fig.savefig(M.ROOT / "figures" / f"homunculus_model_schematic.{ext}", dpi=600, facecolor=fig.get_facecolor())
print("ok")
