#!/usr/bin/env python3
"""Effective anchor radius R_eff for the Area-1-anchored temperature field.

Claude (Anthropic), 2026-11-17.  Read-only analysis: imports the map builder
build_figure2_2d_emission_no_rescaling.py and evaluates it with every map
temperature multiplied by g.  With T = T_fit (R_eff/R)^0.5 the map field is
g * T_fit (R_anchor/R)^0.5 with g = (R_eff/R_anchor)^0.5, so R_eff/R_anchor = g^2.
Nothing in src/ is modified.
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import brentq

PKG = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PKG / "src"))
import build_figure2_2d_emission_no_rescaling as fig2  # noqa: E402

universal, calibrated = fig2.universal, fig2.calibrated
OUT = Path(__file__).resolve().parent
MEDIAN_INDEX = 11155
N_DRAWS = 200
SEED = 20261117
TKEYS = ("temperature_dense_front", "temperature_dense_back",
         "temperature_rare_front", "temperature_rare_back")


def setup():
    post = PKG / "results/two_phase_ratio_global_calibration_3jy/exact_lognormal"
    total, centers, edges = fig2.load_figure2(fig2.FIGURE2_COLUMN_MAP)
    tr, po = np.meshgrid(centers, centers)
    obs, fp, ox, oy = fig2.reproject_observed_map(
        fig2.OBSERVED_DATA_DIR / "i18_map.npz",
        fig2.OBSERVED_DATA_DIR / "i18_map_decisions.json", tr, po)
    geom, _ = fig2.resample_geometry_to_figure2(
        universal.load_geometry(fig2.WHOLE_NEBULA_GEOMETRY), ox, oy, tr, po)
    vcurve, mcurve = fig2.read_figure2_profiles(fig2.FIGURE2_PROFILE)
    front, back, _ = fig2.split_figure2_column(total, geom, mcurve)
    aps = fig2.transformed_apertures(fig2.read_velocity_curve(fig2.SMITH_GEOMETRY_DIR / "v_vs_theta.csv"))
    masks = {"area1": fig2.polygon_mask(aps["Area 1"], tr, po),
             "area2": fig2.polygon_mask(aps["Area 2"], tr, po)}
    with np.load(post / "posterior_samples.npz") as p:
        samples = np.asarray(p["samples"], float)
    # wavelengths nearest 18 um in each area's observed table
    import csv
    rows = list(csv.DictReader(open(post / "posterior_predictive_at_observed_wavelengths.csv")))
    wl = {}
    for key, lab in (("area1", "Area 1"), ("area2", "Area 2")):
        c = [float(r["wavelength_micron"]) for r in rows if r["area"] == lab]
        wl[key] = min(c, key=lambda w: abs(w - 18.0))
    observed_in_support = None
    pix_area = float(edges[1] - edges[0]) ** 2
    universal.configure_temperature_beta(0.0)
    return dict(total=total, front=front, back=back, geom=geom, vcurve=vcurve,
                mcurve=mcurve, masks=masks, samples=samples, wl=wl,
                pix_area=pix_area, obs=obs, fp=fp)


def fields_for(S, theta):
    state = calibrated.derive_state(theta)
    cfg = {a: universal.area_configuration(a, state) for a in ("area1", "area2")}
    F = {}
    for a in ("area1", "area2"):
        F[a], _ = fig2.prepare_area_fields(cfg[a], cfg["area1"], state, S["geom"],
                                           S["total"], S["front"], S["back"],
                                           S["masks"][a], S["vcurve"], S["mcurve"])
    # Local MCMC intensity at exactly 18.0 um (the map wavelength); the value at
    # the nearest observed wavelength is kept for reference.
    m1, m2, _, _ = calibrated.evaluate_models(
        theta, np.array([18.0, S["wl"]["area1"]]), np.array([18.0, S["wl"]["area2"]]))
    local = {"area1": float(m1[0]) / 1e-23, "area2": float(m2[0]) / 1e-23}
    state["_local_nearest_obs_wl"] = {"area1": float(m1[1]) / 1e-23,
                                      "area2": float(m2[1]) / 1e-23}
    return state, cfg, F, local


def scaled(fields, g):
    out = dict(fields)
    for k in TKEYS:
        out[k] = np.asarray(fields[k]) * g
    return out


def ap_mean(S, F, area, g):
    sel = S["masks"][area]
    return float(np.mean(fig2.evaluate_surface_brightness(scaled(F[area], g), sel)))


def column_weighted_g(S, cfg, F):
    """g such that column-weighted mean T over both walls & aperture = T_fit."""
    f = F["area1"]; sel = S["masks"]["area1"]
    cr = np.asarray(f["column_ratio"])[sel]
    ff = np.asarray(f["front_fraction"])[sel]; bf = np.asarray(f["back_fraction"])[sel]
    res = {}
    for ph, tfit in (("dense", cfg["area1"]["T_dense_anchor_K"]),
                     ("rare", cfg["area1"]["T_rare_anchor_K"])):
        sig = float(f[f"sigma_{ph}_total_LOS_g_cm2"])
        wf, wb = sig * cr * ff, sig * cr * bf
        tf = np.asarray(f[f"temperature_{ph}_front"])[sel]
        tb = np.asarray(f[f"temperature_{ph}_back"])[sel]
        tmean = float((np.sum(wf * tf) + np.sum(wb * tb)) / (np.sum(wf) + np.sum(wb)))
        g = float(tfit) / tmean
        res[ph] = {"T_fit_K": float(tfit), "map_column_weighted_mean_T_K": tmean,
                   "g": g, "R_eff_over_R_anchor": g ** 2}
    return res


def flux_g(S, F, local):
    target = local["area1"]
    fun = lambda g: ap_mean(S, F, "area1", g) - target
    return brentq(fun, 0.3, 3.0, xtol=1e-12, rtol=1e-12)


def analyse(S, theta, full=False):
    state, cfg, F, local = fields_for(S, theta)
    cw = column_weighted_g(S, cfg, F)
    gf = flux_g(S, F, local)
    r = {"A": float(state["global_calibration_amplitude"]),
         "T_dense_1": float(cfg["area1"]["T_dense_anchor_K"]),
         "T_rare_1": float(cfg["area1"]["T_rare_anchor_K"]),
         "local_jy_arcsec2": local,
         "local_at_nearest_observed_wavelength_jy_arcsec2": state["_local_nearest_obs_wl"],
         "column_weighted": cw,
         "flux": {"g": gf, "R_eff_over_R_anchor": gf ** 2}}
    for tag, g in (("unshifted", 1.0), ("flux_shifted", gf)):
        d = {}
        for a in ("area1", "area2"):
            m = ap_mean(S, F, a, g)
            d[a] = {"aperture_mean_jy_arcsec2": m, "map_over_local": m / local[a]}
            if full:
                mp = fig2.evaluate_surface_brightness(scaled(F[a], g))
                d[a]["whole_map_integrated_flux_jy"] = float(np.sum(mp) * S["pix_area"])
        r[tag] = d
    if full:
        gc = cw["dense"]["g"]
        d = {}
        for a in ("area1", "area2"):
            m = ap_mean(S, F, a, gc)
            mp = fig2.evaluate_surface_brightness(scaled(F[a], gc))
            d[a] = {"aperture_mean_jy_arcsec2": m, "map_over_local": m / local[a],
                    "whole_map_integrated_flux_jy": float(np.sum(mp) * S["pix_area"])}
        r["column_weighted_shifted"] = d
    return r


_S = None


def _init():
    global _S
    _S = setup()


def _worker(k):
    try:
        r = analyse(_S, _S["samples"][k]); r["index"] = k; return r
    except Exception as e:  # noqa: BLE001
        return {"index": k, "error": repr(e)}


def q(x):
    x = np.asarray(x, float)
    a, b, c = np.percentile(x, [16, 50, 84])
    return {"q16": float(a), "median": float(b), "q84": float(c)}


def main():
    t0 = time.time()
    S = setup()
    med = analyse(S, S["samples"][MEDIAN_INDEX], full=True)
    print(json.dumps(med, indent=1)); sys.stdout.flush()
    print("median draw done in", time.time() - t0, "s"); sys.stdout.flush()
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(S["samples"]), N_DRAWS, replace=False)
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=7, initializer=_init) as ex:
        per = []
        for i, r in enumerate(ex.map(_worker, [int(k) for k in idx])):
            per.append(r)
            if i % 10 == 0:
                print(i, time.time() - t0); sys.stdout.flush()
    ok = [r for r in per if "error" not in r]
    summ = {
        "n_draws_requested": N_DRAWS, "n_ok": len(ok), "seed": SEED,
        "R_eff_over_R_anchor_column_weighted_dense": q([r["column_weighted"]["dense"]["R_eff_over_R_anchor"] for r in ok]),
        "R_eff_over_R_anchor_column_weighted_rare": q([r["column_weighted"]["rare"]["R_eff_over_R_anchor"] for r in ok]),
        "R_eff_over_R_anchor_flux": q([r["flux"]["R_eff_over_R_anchor"] for r in ok]),
        "g_flux": q([r["flux"]["g"] for r in ok]),
        "area1_map_over_local_unshifted": q([r["unshifted"]["area1"]["map_over_local"] for r in ok]),
        "area2_map_over_local_unshifted": q([r["unshifted"]["area2"]["map_over_local"] for r in ok]),
        "area2_map_over_local_with_area1_flux_g": q([r["flux_shifted"]["area2"]["map_over_local"] for r in ok]),
    }
    result = {
        "author": "Claude (Anthropic), 2026-11-17",
        "map_builder": "publication_code/src/build_figure2_2d_emission_no_rescaling.py (imported, unmodified)",
        "convention": "T(x,y) = g * T_fit (R_anchor/R)^0.5 with g = (R_eff/R_anchor)^0.5, beta = 0; R_eff/R_anchor = g^2",
        "local_18um_wavelengths_micron": S["wl"],
        "median_draw_index": MEDIAN_INDEX, "median_draw": med,
        "posterior": summ, "per_draw": per,
        "runtime_s": time.time() - t0,
    }
    (OUT / "claude_reff_results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
