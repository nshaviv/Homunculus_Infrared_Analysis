#!/usr/bin/env python3
"""Area-2 two-wall constants for a sight line through the centre of the Smith (2003)
Area-2 box, on (a) the Smith v(theta) t surface and (b) the Steffen (2014) STL.
Claude (Anthropic), 2026-11-23. Same conventions as calculate_area2_two_wall_los_response.py
(STL: latitude/radius ratio from the mesh; columns and normals from Smith at that latitude)."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
import calculate_area2_two_wall_los_response as g  # noqa: E402
import stl_ray  # noqa: E402
sm = ROOT / "homunculus-IR-smith"
mass, _ = g.normalized_mass_curve(sm / "Mass-per-SolidAngle.csv")
vel = g.read_named_curve(sm / "v_vs_theta.csv", "v")
T = g.AGE_YR * g.SECONDS_PER_YEAR
Rs = lambda lat: float(vel(abs(lat))) * 1e5 * T
L, P, Y, ARC = stl_ray.L, stl_ray.P, stl_ray.Y, stl_ray.ARC
R1 = 2.7970595086102778e17

def lat_of(X):
    return np.degrees(np.arcsin(X[2] / np.linalg.norm(X)))

def constants(front, back, f_lat, b_lat, temp_ratio):
    F = g.crossing_response(front, f_lat, mass, vel)
    B = g.crossing_response(back, b_lat, mass, vel)
    q = B["K_radial_g_cm2_per_Msun"] / F["K_radial_g_cm2_per_Msun"]
    tot = 1 / F["los_to_radial_C"] + q / B["los_to_radial_C"]
    return {"front_latitude_deg": abs(f_lat), "back_latitude_deg": abs(b_lat),
            "front_temperature_radius_cm": Rs(np.radians(f_lat)),
            "front_to_back_temperature_radius_ratio": temp_ratio,
            "AREA2_FRONT_K_RADIAL": F["K_radial_g_cm2_per_Msun"], "AREA2_BACK_K_RADIAL": B["K_radial_g_cm2_per_Msun"],
            "AREA2_FRONT_LOS_TO_RADIAL": F["los_to_radial_C"], "AREA2_BACK_LOS_TO_RADIAL": B["los_to_radial_C"],
            "back_to_front_radial_ratio": q, "back_LOS_fraction": (q / B["los_to_radial_C"]) / tot,
            "back_temperature_radius_over_R1": Rs(np.radians(f_lat)) / temp_ratio / R1}

def smith_ray(p, t):
    o = (p * P + t * Y) * ARC * 1e17
    h = lambda s: np.linalg.norm(o + s * L) - Rs(np.radians(lat_of(o + s * L)))
    ss = np.linspace(-8e17, 8e17, 16001); hv = np.array([h(s) for s in ss])
    idx = np.where(np.sign(hv[:-1]) != np.sign(hv[1:]))[0]
    roots = [brentq(h, ss[k], ss[k + 1]) for k in idx]
    return o + roots[0] * L, o + roots[-1] * L

out = {}
# baseline check: GPT's STL ray
Fp = np.array([0.471913140, -0.365572188, -3.385451418]); Bp = np.array([2.312908973, -0.365572188, -1.267627974])
out["baseline_gpt_stl_ray"] = constants(Fp, Bp, lat_of(Fp), lat_of(Bp), np.linalg.norm(Fp) / np.linalg.norm(Bp))
# box centre
pc, tc = -5.04, 0.0
o = (pc * P + tc * Y) * ARC - 6 * L; hs = stl_ray.hits(o)
Fs, Bs = o + hs[0] * L, o + hs[-1] * L
out["stl_box_centre"] = constants(Fs, Bs, lat_of(Fs), lat_of(Bs), np.linalg.norm(Fs) / np.linalg.norm(Bs))
Fm, Bm = smith_ray(pc, tc)
out["smith_box_centre"] = constants(Fm, Bm, lat_of(Fm), lat_of(Bm), np.linalg.norm(Fm) / np.linalg.norm(Bm))
json.dump(out, open(HERE / "area2_box_geometry.json", "w"), indent=1)
for k, v in out.items():
    print(k, {a: round(b, 4) if abs(b) > 1e-3 else float("%.4g" % b) for a, b in v.items()})
