#!/usr/bin/env python3
"""Rebuild the Fig 5-8 products for the adopted 'good run' (Claude, 2026-11-23).

Good run: joint two-phase MCMC with the Area-2 rear wall on the Smith (2006) surface
(sight line through the Area-2 box centre, rear at 46.4 deg, 0.62 R1), front held at the
paper's 80-deg values, Area 1 at R1 (results/claude_reff/smith_rear/mcmc_smith_rear_front80).
Every stage imports the unmodified src/ modules, replaces the Area-2 geometry constants in
memory, and redirects every output path into results/claude_reff/good_run/. No original
result or figure is overwritten.
usage: good_run.py {fig8_inputs|fig8_mcmc|maps|fig5|fig6|fig7|fig8}"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; PKG = HERE.parents[2]
sys.path.insert(0, str(PKG / "src"))
POST = HERE.parent / "smith_rear/mcmc_smith_rear_front80"
OUT = {k: HERE / k for k in ("fig8_alpha_hidden", "fig8_twoface", "maps", "figures")}
for p in OUT.values(): p.mkdir(exist_ok=True)


def patch_geometry():
    import two_phase_geometry as G
    src = open(HERE.parent / "smith_rear/run_sensitivity.py").read()
    exec(src.split("G = R.model.geometry", 1)[1].split("print(variant", 1)[0],
         {"G": G, "c": json.load(open(HERE.parent / "smith_rear/area2_box_geometry.json"))["smith_rear_front80"]})
    G.configure_temperature_beta(0.0)
    assert abs(G.AREA2_BACK_TEMPERATURE_SCALE - 1.2672) < 1e-3, G.AREA2_BACK_TEMPERATURE_SCALE
    return G


def fig8_inputs():
    patch_geometry()
    import build_figure8_alpha_hidden_posterior as m
    sys.argv = ["x", "--results-dir", str(POST), "--output-dir", str(OUT["fig8_alpha_hidden"]),
                "--pdf", str(OUT["figures"] / "figure8_alpha_hidden_spectrum.pdf"),
                "--png", str(OUT["figures"] / "figure8_alpha_hidden_spectrum.png")]
    m.main()


def fig8_mcmc():
    patch_geometry()
    import mcmc_figure8_alpha_tau_components as prev
    prev.INPUT_RESULTS = OUT["fig8_alpha_hidden"]; prev.POSTERIOR_RESULTS = POST
    prev.OUTPUT_RESULTS = HERE / "unused_alpha_tau"; prev.EMULATOR_FILE = prev.OUTPUT_RESULTS / "e.npz"
    import mcmc_figure8_temperature_energy_constrained as run
    run.OUTPUT_RESULTS = OUT["fig8_twoface"]
    run.EMULATOR_FILE = OUT["fig8_twoface"] / "layered_transfer_temperature_emulator.npz"
    run.FIGURE_PDF = OUT["figures"] / "figure8_temperature_energy_constrained_twoface.pdf"
    run.FIGURE_PNG = OUT["figures"] / "figure8_temperature_energy_constrained_twoface.png"
    run.LUMINOSITY_LIMIT_LSUN = 2.5e6          # two-face ceiling, as continue_figure8_twoface
    sys.argv = ["x", "--walkers", "32", "--steps", "4000", "--burn", "1200", "--thin", "5",
                "--seed", "20261115", "--rebuild-emulator"]
    run.main()


if __name__ == "__main__":
    {"fig8_inputs": fig8_inputs, "fig8_mcmc": fig8_mcmc}[sys.argv.pop(1)]()
