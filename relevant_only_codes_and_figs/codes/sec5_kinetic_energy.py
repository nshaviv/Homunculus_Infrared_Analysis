#!/usr/bin/env python3
"""Sec 5.6 kinetic energy (Claude, 2026-11-25).
Lobes: mass-weighted <v^2> of Smith (2006) v(theta) and dM/dOmega, E = M <v^2>/2 per Msun.
Hidden background: trapped-radiation radius R_b = (L*/(2 pi sigma T_b^4))^1/2, v = R_b / 160 yr, E = M_b v^2/2,
per posterior draw of the Fig-8 refit (fig8_trapped)."""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[3]
prof = np.genfromtxt(ROOT / "publication_code/data/smith_geometry/profiles_smooth.csv", delimiter=",", names=True)
th, vv, pp = prof["theta_deg"], prof["velocity_kms"], prof["mass_per_solid_angle_fraction_per_sr"]
w = pp * np.cos(np.radians(th))                       # dM/dtheta up to a constant (same profiles as Fig 2)
v2 = np.trapezoid(vv**2 * w, th) / np.trapezoid(w, th)
MSUN = 1.98847e33
out = {"lobes_mean_v2_km2_s2": float(v2), "lobes_v_rms_km_s": float(np.sqrt(v2)),
       "lobes_E_per_Msun_erg": float(0.5 * MSUN * v2 * 1e10)}
c = np.load(HERE / "fig8_trapped/chain.npz"); d = np.load(HERE / "fig8_trapped/posterior_derived.npz")
T = c["samples"][d["sample_indices"], 1]
R = np.sqrt(5e6 * 3.828e33 / (2 * np.pi * 5.670374e-5 * T**4)); t = 160 * 3.15576e7
E = 0.5 * d["background_factor100_mass_Msun"] * MSUN * (R / t) ** 2
q = lambda x: [float(y) for y in np.percentile(x, [16, 50, 84])]
out.update(hidden_R_b_cm=q(R), hidden_v_km_s=q(R / t / 1e5), hidden_E_erg=q(E))
json.dump(out, open(HERE / "sec5_kinetic_energy.json", "w"), indent=1); print(json.dumps(out, indent=1))
