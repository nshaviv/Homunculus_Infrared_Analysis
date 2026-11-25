#!/usr/bin/env python3
"""Thickness-aware placement of the Figure-2 column for the Figure-7 map.

Claude (Anthropic), 2026-11-23.  src/ is imported unmodified.

The Fig-7 map (build_figure2_2d_emission_no_rescaling.py) takes the AMOUNT of
dust per pixel from the finite-duration (20 yr, 101 layers) Figure-2 column,
but PLACES it (radius -> temperature, latitude -> opacity) at only two points,
the front and rear crossings of the central-age thin surface.  Here the
placement uses the same 101-layer shell that built the Figure-2 column: every
shell element is deposited with exactly the Figure-2 cloud-in-cell weights into
(sky pixel, depth bin).  Summing over depth recovers the Figure-2 column; each
depth bin keeps its own mass-weighted latitude and temperature.  The 18-um
emission is then integrated front-to-back through the occupied depth bins with
the same two-phase covering-fraction transfer used for the two walls.

At the limb the line of sight runs along the wall and the dust is a continuous
chord; across the lobe it is two separated walls.  Nothing is imposed: the
distinction follows from the shell geometry.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

PKG = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PKG / "src"))
import build_figure2_2d_emission_no_rescaling as fig2  # noqa: E402
from scipy.interpolate import PchipInterpolator  # noqa: E402

universal = fig2.universal
HERE = Path(__file__).resolve().parent
CACHE = HERE / "depth_cube.npz"
NBINS = 40
KM, YR, MSUN = 1e5, 365.25 * 24 * 3600.0, 1.98847e33


def build_depth_cube(pixels=650, lat_step=0.25, n_phi=1440, layers=101, incl=41.0,
                     age=2000.0 - 1847.1, duration=20.0, nbins=NBINS):
    tab = np.genfromtxt(fig2.FIGURE2_PROFILE, delimiter=",", names=True)
    lat_p, v_p, m_p = (np.asarray(tab[k], float) for k in
                       ("theta_deg", "velocity_kms", "mass_per_solid_angle_fraction_per_sr"))
    edges_lat = np.arange(-90.0, 90.0 + lat_step, lat_step)
    lat_deg = 0.5 * (edges_lat[:-1] + edges_lat[1:]); lat = np.deg2rad(lat_deg)
    phi = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
    absl = np.abs(lat_deg)
    vel = np.interp(absl, lat_p, v_p); msr = np.interp(absl, lat_p, m_p)
    w = msr * np.cos(lat) * np.deg2rad(lat_step) * (2 * np.pi / n_phi)
    amass = np.repeat(w, n_phi); amass /= amass.sum()
    latf = np.repeat(lat, n_phi); phif = np.tile(phi, lat.size)
    velf = np.repeat(vel, n_phi); absf = np.repeat(absl, n_phi)
    ux, uy, uz = np.cos(latf) * np.cos(phif), np.cos(latf) * np.sin(phif), np.sin(latf)
    i = np.deg2rad(incl)
    sx, sy = uy, -np.cos(i) * ux + np.sin(i) * uz
    depth_u = np.sin(i) * ux + np.cos(i) * uz          # along the line of sight
    rmax = v_p.max() * KM * (age + duration / 2) * YR
    ext = 1.045 * rmax
    npx = pixels * pixels
    M = np.zeros(npx * nbins); MT = np.zeros(npx * nbins); ML = np.zeros(npx * nbins)
    for k in range(layers):
        a = age - ((k + 0.5) / layers - 0.5) * duration
        r = velf * KM * a * YR
        x, y, d = r * sx, r * sy, r * depth_u
        kb = np.clip(((d + ext) / (2 * ext) * nbins).astype(np.int64), 0, nbins - 1)
        cf = (x + ext) / (2 * ext) * pixels - 0.5; rf = (y + ext) / (2 * ext) * pixels - 0.5
        c0 = np.floor(cf).astype(np.int64); r0 = np.floor(rf).astype(np.int64)
        fx, fy = cf - c0, rf - r0
        m = amass * (MSUN / layers)
        rinv = r ** -0.5
        for dc, dr, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                           (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            cc, rr = c0 + dc, r0 + dr
            ok = (cc >= 0) & (cc < pixels) & (rr >= 0) & (rr < pixels)
            idx = ((rr[ok] * pixels + cc[ok]) * nbins + kb[ok])
            mw = m[ok] * wt[ok]
            M += np.bincount(idx, mw, npx * nbins)
            MT += np.bincount(idx, mw * rinv[ok], npx * nbins)
            ML += np.bincount(idx, mw * absf[ok], npx * nbins)
        print("layer", k, flush=True) if k % 20 == 0 else None
    pix_cm = 2 * ext / pixels
    shape = (pixels, pixels, nbins)
    np.savez_compressed(CACHE, mass=M.reshape(shape), m_rinvsqrt=MT.reshape(shape),
                        m_abslat=ML.reshape(shape), pixel_cm=pix_cm, extent_cm=ext,
                        depth_edges_cm=np.linspace(-ext, ext, nbins + 1))


def load_cube():
    if not CACHE.exists():
        build_depth_cube()
    with np.load(CACHE) as z:
        M = z["mass"]; pix = float(z["pixel_cm"])
        good = M > 0
        rinv = np.divide(z["m_rinvsqrt"], M, out=np.zeros_like(M), where=good)
        lat = np.divide(z["m_abslat"], M, out=np.zeros_like(M), where=good)
    column = M.sum(axis=2) / pix**2                     # g cm^-2 per Msun
    frac = np.divide(M, M.sum(axis=2, keepdims=True), out=np.zeros_like(M),
                     where=M.sum(axis=2, keepdims=True) > 0)
    return {"column": column, "frac": frac, "rinvsqrt": rinv, "abslat": lat}


def thick_fields(config, tref, state, cube, total_column, aperture, vcurve, mcurve,
                 front_first=True):
    """Same physics as fig2.prepare_area_fields, with N depth bins instead of 2 walls."""
    lat_grid = np.arange(0.0, 90.0001, 0.05)
    t_c = 152.9 * YR
    radius_curve = PchipInterpolator(lat_grid, np.asarray(vcurve(lat_grid)) * KM * t_c, extrapolate=True)
    kd, kr, _ = universal.kappa_latitude_curve(
        lat_grid, mcurve, radius_curve, float(config["anchor_latitude_deg"]),
        float(config["a_dense_anchor_micron"]), float(config["a_rare_anchor_micron"]),
        float(state["p_size"]), float(state["q_density_size"]), float(config["corundum_fraction"]))
    R_anchor = float(radius_curve(float(tref["anchor_latitude_deg"])))
    tscale = cube["rinvsqrt"] * R_anchor**0.5            # (R_anchor/r)^0.5, mass weighted
    lat = np.clip(cube["abslat"], 0, 90)
    order = slice(None) if front_first else slice(None, None, -1)
    anchor = float(np.mean(total_column[aperture]))
    return {"column_ratio": total_column / anchor,
            "frac": cube["frac"][..., order], "tscale": tscale[..., order],
            "kappa_dense": np.interp(lat, lat_grid, kd)[..., order],
            "kappa_rare": np.interp(lat, lat_grid, kr)[..., order],
            "T_dense": float(tref["T_dense_anchor_K"]), "T_rare": float(tref["T_rare_anchor_K"]),
            "f": float(config["fraction"]),
            "sig_d": float(config["sigma_dense_total_LOS_g_cm2"]),
            "sig_r": float(config["sigma_rare_total_LOS_g_cm2"]),
            "A": float(state["global_calibration_amplitude"])}


def thick_brightness(F, sel=None):
    g = (lambda a: a) if sel is None else (lambda a: a[sel])
    f = F["f"]; cr = g(F["column_ratio"])
    frac, ts, kd, kr = g(F["frac"]), g(F["tscale"]), g(F["kappa_dense"]), g(F["kappa_rare"])
    I = np.zeros(cr.shape); trans = np.ones(cr.shape)
    for k in range(frac.shape[-1]):
        fk = frac[..., k]
        if not np.any(fk > 0):
            continue
        td = kd[..., k] * F["sig_d"] * cr * fk
        tr = kr[..., k] * F["sig_r"] * cr * fk
        Td = np.where(fk > 0, F["T_dense"] * ts[..., k], 1.0)
        Tr = np.where(fk > 0, F["T_rare"] * ts[..., k], 1.0)
        E = (f * universal.planck_nu(fig2.WAVELENGTH_MICRON, Td) * -np.expm1(-td)
             + (1 - f) * universal.planck_nu(fig2.WAVELENGTH_MICRON, Tr) * -np.expm1(-tr))
        I += trans * E
        trans = trans * (f * np.exp(-td) + (1 - f) * np.exp(-tr))
    return F["A"] * I * universal.ARCSEC2_SR / universal.JY_CGS


if __name__ == "__main__":
    build_depth_cube()
    cube = load_cube()
    total, centers, edges = fig2.load_figure2(fig2.FIGURE2_COLUMN_MAP)
    d = np.abs(cube["column"] - total); print("max |cube column - Fig2 column| / max:", d.max() / total.max())
