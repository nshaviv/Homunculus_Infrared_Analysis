"""Shared 3D model for Figure 9 (HST-textured Homunculus).  Claude (Anthropic), 2026-11-21.
Model frame: z = polar axis.  n = toward observer (inclination 41 deg), ey = projected polar
axis on the sky (toward the approaching SE lobe), ex = ey x n.  Lengths in arcsec at 2.3 kpc."""
import csv, json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
rows = list(csv.DictReader(open(ROOT / "data/smith_geometry/profiles_smooth.csv")))
LAT = np.array([float(r["theta_deg"]) for r in rows])
VEL = np.array([float(r["velocity_kms"]) for r in rows])
AS = 2300 * 3.0857e18 / 206264.8
RL = VEL * 1e5 * 160 * 3.15576e7 / AS
INC = np.radians(41.0)
n = np.array([np.sin(INC), 0, np.cos(INC)]); ey = np.array([-np.cos(INC), 0, np.sin(INC)]); ex = np.array([0, 1.0, 0])
prof = json.loads((HERE / "screen_temperature_profile.json").read_text())
RH = prof["R_hidden_cm"] / AS                      # 5.0 arcsec
RDISK = np.sqrt(prof["area_arcsec2"] / np.pi)      # 1.36 arcsec
S_WALL = float(np.interp(49.0, LAT, RL))           # near-lobe wall on the line of sight through the star
ZP = np.array(prof["depth_fraction_from_hidden_face"]); TP = np.array(prof["temperature_K"])
TEX_SCALE = 1.055                                  # HST lobe tips at 8.9" vs model limb 8.43"

_t = np.load(HERE / "hst_texture.npz"); TEX = _t["rgb"]; TX = _t["x"]
_tex_s = np.stack([gaussian_filter(TEX[..., k], 1.2) for k in range(3)], -1)

def texture(p):
    """HST colour at the sky projection of model points p (3, ...)."""
    x = (p * ex.reshape(3, *[1] * (p.ndim - 1))).sum(0) * TEX_SCALE
    y = (p * ey.reshape(3, *[1] * (p.ndim - 1))).sum(0) * TEX_SCALE
    j = (x - TX[0]) / (TX[1] - TX[0]); i = (y - TX[0]) / (TX[1] - TX[0])
    return np.stack([map_coordinates(_tex_s[..., k], [i, j], order=1, cval=0.0) for k in range(3)], -1)

def R_of(lat_deg):
    return np.interp(np.abs(lat_deg), LAT, RL)

def screen_ramp(T):
    x = np.clip((T - 150.0) / (212.0 - 150.0), 0, 1)[..., None]
    hot = np.array([1.0, 0.86, 0.45]); warm = np.array([1.0, 0.50, 0.12]); cool = np.array([0.70, 0.08, 0.10])
    return np.where(x > 0.5, (x - 0.5) * 2 * hot + (1 - (x - 0.5) * 2) * warm, x * 2 * warm + (1 - x * 2) * cool)

def fields(p):
    """Return extinction density rho, RGB emissivity em for points p (3, ...)."""
    shp = p.shape[1:]
    r = np.sqrt((p**2).sum(0)) + 1e-6
    lat = np.degrees(np.arcsin(np.clip(p[2] / r, -1, 1)))
    R = R_of(lat); wth = 0.05 * R + 0.12
    shell = np.exp(-0.5 * ((r - R) / wth) ** 2)
    tex = texture(p)
    lum = tex.mean(-1)
    rho = 0.9 * shell * (0.6 + 1.2 * (1 - np.clip(lum, 0, 1)))       # dark lanes are dusty
    em = shell[..., None] * tex * 1.15
    along = (p * n.reshape(3, *[1] * len(shp))).sum(0)
    perp = np.sqrt(np.clip(r**2 - along**2, 0, None))
    # light from the hidden component warms the inside of the lobe walls
    dh = np.sqrt(perp**2 + (along - RH) ** 2)
    em += (shell * 1.3 / (1 + (dh / 1.6) ** 2))[..., None] * np.array([1.0, 0.55, 0.2]) * (r < R)[..., None]
    # heated screen: the near-lobe wall in front of the hidden component
    scr = (perp < RDISK * 1.05) & (along > RH + 0.3) & (along < S_WALL + 1.2) & (np.abs(r - R) < 2.0 * wth)
    if scr.any():
        zz = np.clip((r - (R - 2.0 * wth)) / (4.0 * wth), 0, 1)
        Tz = np.interp(zz, ZP, TP)
        soft = np.clip(1 - (perp / (RDISK * 1.05)) ** 4, 0, 1)
        glow = screen_ramp(Tz) * (2.2 * shell * soft)[..., None]
        em = np.where(scr[..., None], em * 0.35 + glow, em)
    # hidden component: luminous, clumpy, inside the lobe
    hid = np.exp(-0.5 * ((along - RH) / 0.45) ** 2) * np.exp(-0.5 * (perp / (0.7 * RDISK)) ** 2)
    em += (hid * 3.2)[..., None] * np.array([1.0, 0.68, 0.32])
    rho = rho + 0.6 * hid
    return rho, em
