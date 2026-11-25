#!/usr/bin/env python3
"""Continue GPT's energy-constrained fit with a two-face luminosity ceiling.

The preceding four-parameter run used a one-face ceiling of 5e6 Lsun.  A slab
with two emitting faces has twice that luminosity, so its total was about
9.8e6 Lsun.  This wrapper reuses the existing temperature-dependent transfer
emulator and reruns the same MCMC with the physically stricter condition

    L_two_face <= 5e6 Lsun   (i.e. L_one_face <= 2.5e6 Lsun).

Only the luminosity prior and the output directory change.  The temperature
grid, foreground/background opacities, exact 100-micron area closure, and
depth-resolved heating are inherited unchanged.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import mcmc_figure8_temperature_energy_constrained as run

ROOT = run.ROOT
SOURCE_RESULTS = run.OUTPUT_RESULTS
TARGET_RESULTS = ROOT / "results" / "figure8_temperature_energy_constrained_twoface"
SOURCE_EMULATOR = SOURCE_RESULTS / "layered_transfer_temperature_emulator.npz"
TARGET_EMULATOR = TARGET_RESULTS / "layered_transfer_temperature_emulator.npz"


def main() -> None:
    if not SOURCE_EMULATOR.exists():
        raise FileNotFoundError(
            f"Missing existing emulator: {SOURCE_EMULATOR}; run the one-face fit first."
        )
    TARGET_RESULTS.mkdir(parents=True, exist_ok=True)
    if not TARGET_EMULATOR.exists():
        shutil.copy2(SOURCE_EMULATOR, TARGET_EMULATOR)

    run.OUTPUT_RESULTS = TARGET_RESULTS
    run.EMULATOR_FILE = TARGET_EMULATOR
    run.FIGURE_PDF = ROOT / "figures" / "figure8_temperature_energy_constrained_twoface.pdf"
    run.FIGURE_PNG = ROOT / "figures" / "figure8_temperature_energy_constrained_twoface.png"
    run.LUMINOSITY_LIMIT_LSUN = 2.5e6

    sys.argv = [
        "mcmc_figure8_temperature_energy_constrained.py",
        "--walkers", "32",
        "--steps", "4000",
        "--burn", "1200",
        "--thin", "5",
        "--seed", "20261115",
    ]
    run.main()


if __name__ == "__main__":
    main()
