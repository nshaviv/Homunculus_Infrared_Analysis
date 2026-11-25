#!/usr/bin/env python3
"""Sensitivity rerun of the 3-Jy globally calibrated joint two-phase MCMC with the
Area-2 two-wall geometry taken on the sight line through the Area-2 box centre.
Claude (Anthropic), 2026-11-23. src/ is imported unmodified; only the Area-2
geometry constants in two_phase_geometry are replaced in memory before the run.
Area-1 and Area-2 are refitted jointly (Area-2 temperatures and grain sizes remain
tied to Area 1 exactly as in the paper).
usage: run_sensitivity.py {smith_box_centre|stl_box_centre|baseline_gpt_stl_ray} [runner args]"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
variant = sys.argv.pop(1)
c = json.load(open(HERE / "area2_box_geometry.json"))[variant]
import run_two_phase_ratio_global_calibration as R  # noqa: E402
G = R.model.geometry
G.AREA2_FRONT_LATITUDE_DEG = c["front_latitude_deg"]
G.AREA2_BACK_LATITUDE_DEG = c["back_latitude_deg"]
G.AREA2_FRONT_RADIUS_CM = c["front_temperature_radius_cm"]
G.AREA2_FRONT_TO_BACK_RADIUS_RATIO = c["front_to_back_temperature_radius_ratio"]
G.AREA2_BACK_TEMPERATURE_RADIUS_CM = G.AREA2_FRONT_RADIUS_CM / G.AREA2_FRONT_TO_BACK_RADIUS_RATIO
G.AREA2_FRONT_K_RADIAL_G_CM2_PER_MSUN = c["AREA2_FRONT_K_RADIAL"]
G.AREA2_BACK_K_RADIAL_G_CM2_PER_MSUN = c["AREA2_BACK_K_RADIAL"]
G.AREA2_FRONT_LOS_TO_RADIAL = c["AREA2_FRONT_LOS_TO_RADIAL"]
G.AREA2_BACK_LOS_TO_RADIAL = c["AREA2_BACK_LOS_TO_RADIAL"]
G.AREA2_FRONT_K_LOS_G_CM2_PER_MSUN = G.AREA2_FRONT_K_RADIAL_G_CM2_PER_MSUN / G.AREA2_FRONT_LOS_TO_RADIAL
G.AREA2_BACK_K_LOS_G_CM2_PER_MSUN = G.AREA2_BACK_K_RADIAL_G_CM2_PER_MSUN / G.AREA2_BACK_LOS_TO_RADIAL
G.AREA2_BACK_TO_FRONT_RADIAL_COLUMN_RATIO = G.AREA2_BACK_K_RADIAL_G_CM2_PER_MSUN / G.AREA2_FRONT_K_RADIAL_G_CM2_PER_MSUN
G.AREA2_BACK_TO_FRONT_LOS_COLUMN_RATIO = G.AREA2_BACK_K_LOS_G_CM2_PER_MSUN / G.AREA2_FRONT_K_LOS_G_CM2_PER_MSUN
G.AREA2_TOTAL_LOS_PER_FRONT_RADIAL = 1 / G.AREA2_FRONT_LOS_TO_RADIAL + G.AREA2_BACK_TO_FRONT_RADIAL_COLUMN_RATIO / G.AREA2_BACK_LOS_TO_RADIAL
G.AREA2_FRONT_LOS_FRACTION_OF_TOTAL = (1 / G.AREA2_FRONT_LOS_TO_RADIAL) / G.AREA2_TOTAL_LOS_PER_FRONT_RADIAL
G.AREA2_BACK_LOS_FRACTION_OF_TOTAL = (G.AREA2_BACK_TO_FRONT_RADIAL_COLUMN_RATIO / G.AREA2_BACK_LOS_TO_RADIAL) / G.AREA2_TOTAL_LOS_PER_FRONT_RADIAL
G.configure_temperature_beta(0.0)
print(variant, "T_front/T1 %.4f T_back/T1 %.4f back LOS frac %.4f" % (G.AREA2_FRONT_TEMPERATURE_SCALE, G.AREA2_BACK_TEMPERATURE_SCALE, G.AREA2_BACK_LOS_FRACTION_OF_TOTAL), flush=True)
R.run(R.parse_arguments())
