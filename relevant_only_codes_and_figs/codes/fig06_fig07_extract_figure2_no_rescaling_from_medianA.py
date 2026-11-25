#!/usr/bin/env python3
"""Make the no-rescaling Figure-2 maps from the saved median-A product.

Claude (Anthropic), 2026-11-16.  GPT's figure2_flux_anchored_beta0_medianA
product stores both the flux-normalized maps and the unnormalized transfer
maps (area*_raw_jy_arcsec2), with model = factor * raw exactly.  The raw maps
are what build_figure2_2d_emission_no_rescaling.py produces, so this script
copies them into a clean product without re-running the transfer (scipy is
not available on the machine used).  Nothing is rescaled.
"""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "whole_nebula" / "figure2_flux_anchored_beta0_medianA"
OUT = ROOT / "results" / "whole_nebula" / "figure2_beta0_medianA_no_rescaling"


def main() -> None:
    data = np.load(SRC / "figure2_flux_anchored_2d_emission.npz", allow_pickle=False)
    summary = json.loads((SRC / "summary.json").read_text(encoding="utf-8"))
    arrays = {k: data[k] for k in data.files if not k.endswith("_raw_jy_arcsec2")}
    for area in ("area1", "area2"):
        raw = np.asarray(data[f"{area}_raw_jy_arcsec2"], dtype=float)
        factor = float(summary[area]["deterministic_flux_anchor_factor"])
        assert np.allclose(factor * raw, data[f"{area}_jy_arcsec2"], rtol=1e-12, atol=0)
        arrays[f"{area}_jy_arcsec2"] = raw
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "figure2_2d_emission.npz", **arrays)
    pixel = abs(float(np.mean(np.diff(data["transverse_arcsec"])))) ** 2
    new = {
        "author": "Claude (Anthropic), 2026-11-16",
        "source": str(SRC.relative_to(ROOT)),
        "method": ("MCMC phase LOS columns multiplied by the paper Figure-2 field "
                   "K_LOS(x,y)/mean_aperture[K_LOS]; emission map is the transfer "
                   "result itself, with no column or flux rescaling"),
        "any_post_fit_rescaling": False,
        "representative_posterior_index": summary["representative_posterior_index"],
        "global_calibration_amplitude": summary["global_calibration_amplitude"],
        "temperature_emissivity_beta": 0.0,
    }
    for area in ("area1", "area2"):
        m = arrays[f"{area}_jy_arcsec2"]
        mask = np.asarray(data[f"{area}_aperture_mask"], dtype=bool)
        local = float(summary[area]["local_flux_reference_jy_arcsec2"])
        new[area] = {
            "whole_map_integrated_flux_jy": float(m.sum() * pixel),
            "mapped_aperture_mean_jy_arcsec2": float(m[mask].mean()),
            "local_posterior_predictive_jy_arcsec2": local,
            "diagnostic_mapped_to_local_flux_ratio": float(m[mask].mean()) / local,
            "temperature_reference_dense_K": summary[area]["temperature_reference_dense_K"],
            "temperature_reference_rare_K": summary[area]["temperature_reference_rare_K"],
        }
    (OUT / "summary.json").write_text(json.dumps(new, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(new, indent=2))


if __name__ == "__main__":
    main()
