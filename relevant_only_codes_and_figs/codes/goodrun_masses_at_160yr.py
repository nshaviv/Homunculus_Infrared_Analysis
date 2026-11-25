"""Masses with t = 160 yr instead of 152.9 yr (Claude, 2026-11-23).
All radii scale as R = v t, so temperatures (R1/r), C factors and density ratios are unchanged and the
posterior is identical. Only K_radial and K_LOS (both prop. to 1/R^2) change, so masses scale by (160/152.9)^2.
Verified here by recomputing the masses with every K constant rescaled."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
import two_phase_ratio_global_calibration_model as M  # noqa: E402
G, base = M.geometry, M.physical.base
s = (152.9 / 160.0) ** 2
runs = {"paper": (ROOT / "results/two_phase_ratio_global_calibration_3jy/exact_lognormal", None),
        "smith_rear_front80": (HERE.parent / "smith_rear/mcmc_smith_rear_front80", "smith_rear_front80")}
out = {}
for name, (d, key) in runs.items():
    if key:
        src = open(HERE.parent / "smith_rear/run_sensitivity.py").read()
        exec(src.split("G = R.model.geometry", 1)[1].split("print(variant", 1)[0],
             {"G": G, "c": json.load(open(HERE.parent / "smith_rear/area2_box_geometry.json"))[key]})
    with np.load(d / "posterior_samples.npz") as p:
        smp = np.asarray(p["samples"], float)
    old = M.calculate_mass_arrays(smp)
    keep = (base.AREA1_K_RADIAL_G_CM2_PER_MSUN, G.AREA2_FRONT_K_RADIAL_G_CM2_PER_MSUN, G.AREA2_BACK_K_RADIAL_G_CM2_PER_MSUN,
            G.AREA2_FRONT_K_LOS_G_CM2_PER_MSUN, G.AREA2_BACK_K_LOS_G_CM2_PER_MSUN)
    base.AREA1_K_RADIAL_G_CM2_PER_MSUN *= s
    for k in ("AREA2_FRONT_K_RADIAL_G_CM2_PER_MSUN", "AREA2_BACK_K_RADIAL_G_CM2_PER_MSUN",
              "AREA2_FRONT_K_LOS_G_CM2_PER_MSUN", "AREA2_BACK_K_LOS_G_CM2_PER_MSUN"):
        setattr(G, k, getattr(G, k) * s)
    new = M.calculate_mass_arrays(smp)
    (base.AREA1_K_RADIAL_G_CM2_PER_MSUN, G.AREA2_FRONT_K_RADIAL_G_CM2_PER_MSUN, G.AREA2_BACK_K_RADIAL_G_CM2_PER_MSUN,
     G.AREA2_FRONT_K_LOS_G_CM2_PER_MSUN, G.AREA2_BACK_K_LOS_G_CM2_PER_MSUN) = keep
    q = lambda x: [float(v) for v in np.percentile(x, [16, 50, 84])]
    # reported masses in the pipeline are 100 x dust (gas+dust); use its own mass_rows convention via ratio
    out[name] = {f"{k}_{a}": q(v[k]) for v, a in ((old, "152.9yr"), (new, "160yr")) for k in ("dust_corrected_1", "dust_corrected_2_front")}
    out[name]["scale"] = float(np.median(new["dust_corrected_1"] / old["dust_corrected_1"]))
json.dump(out, open(HERE / "masses_at_160yr.json", "w"), indent=1); print(json.dumps(out, indent=1))
