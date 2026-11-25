"""Fig 6/7 map product for the good run (Claude, 2026-11-23).
Same transfer as build_figure2_2d_emission_no_rescaling.py (imported unmodified, thin two-crossing
placement as published), evaluated at the posterior draw whose A equals the posterior median (as for the published maps, draw 11155),
with the good-run Area-2 geometry. Writes maps/figure2_2d_emission.npz and maps/summary.json with
the keys the paper-style Fig 6/7 scripts read."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import good_run as gr  # noqa: E402
gr.patch_geometry()
import claude_reff_analysis as c  # noqa: E402
fig2 = c.fig2
S = c.setup()
with np.load(gr.POST / "posterior_samples.npz") as p:
    S["samples"] = np.asarray(p["samples"], float)
# as in the paper: the posterior draw whose calibration amplitude equals the posterior median
A = S["samples"][:, -1]; idx = int(np.argmin(np.abs(A - np.median(A))))
state, cfg, F, local = c.fields_for(S, S["samples"][idx])
total, centers, edges = fig2.load_figure2(fig2.FIGURE2_COLUMN_MAP)
maps = {a: fig2.evaluate_surface_brightness(F[a]) for a in ("area1", "area2")}
f1 = F["area1"]
out = dict(transverse_arcsec=centers, projected_polar_arcsec=centers,
           figure2_total_column_g_cm2_per_msun=total, figure2_front_column_g_cm2_per_msun=S["front"],
           figure2_back_column_g_cm2_per_msun=S["back"], observed_reprojected_jy_arcsec2=S["obs"],
           observed_footprint=S["fp"], area1_jy_arcsec2=maps["area1"], area2_jy_arcsec2=maps["area2"],
           area1_aperture_mask=S["masks"]["area1"], area2_aperture_mask=S["masks"]["area2"],
           shared_temperature_dense_front_K=f1["temperature_dense_front"], shared_temperature_dense_back_K=f1["temperature_dense_back"],
           shared_temperature_rare_front_K=f1["temperature_rare_front"], shared_temperature_rare_back_K=f1["temperature_rare_back"])
np.savez_compressed(gr.OUT["maps"] / "figure2_2d_emission.npz", **out)
summ = {"author": "Claude (Anthropic), 2026-11-23", "posterior": str(gr.POST), "representative_posterior_index": idx,
        "global_calibration_amplitude": float(state["global_calibration_amplitude"]), "any_post_fit_rescaling": False}
for a in ("area1", "area2"):
    m = maps[a]; mk = S["masks"][a]
    summ[a] = {"whole_map_integrated_flux_jy": float(m.sum() * S["pix_area"]), "mapped_aperture_mean_jy_arcsec2": float(m[mk].mean()),
               "local_posterior_predictive_jy_arcsec2": local[a], "diagnostic_mapped_to_local_flux_ratio": float(m[mk].mean()) / local[a],
               "temperature_reference_dense_K": float(cfg["area1"]["T_dense_anchor_K"]), "temperature_reference_rare_K": float(cfg["area1"]["T_rare_anchor_K"])}
(gr.OUT["maps"] / "summary.json").write_text(json.dumps(summ, indent=2))
print(json.dumps(summ, indent=1))
