"""Fig-8 fit with trapped-radiation placement (emulator fig8_trapped); otherwise as the consistent run (Claude, 2026-11-24).
- screen heating from the extended emulator in which the hidden source sits at the energy-balance radius
  sigma T_b^4 = L*/(4 pi R_b^2) (the same radius used for its position and kinetic energy);
- energy cap: one-face L_b + L_lobes(alpha) <= 5e6 Lsun, with L_lobes the 5-100 um luminosity of the lobe mixture.
Otherwise identical to the good-run Fig-8 MCMC (same model, sampler, seed). src/ unmodified."""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import good_run as gr
gr.patch_geometry()
import mcmc_figure8_alpha_tau_components as prev
prev.INPUT_RESULTS = gr.OUT["fig8_alpha_hidden"]; prev.POSTERIOR_RESULTS = gr.POST
import mcmc_figure8_temperature_energy_constrained as run
OUT = HERE / "fig8_trapped"
run.OUTPUT_RESULTS = OUT; run.EMULATOR_FILE = OUT / "layered_transfer_temperature_emulator.npz"
run.FIGURE_PDF = gr.OUT["figures"] / "figure8_trapped.pdf"; run.FIGURE_PNG = gr.OUT["figures"] / "figure8_trapped.png"
LSTAR, LSUN = 5.0e6, 3.828e33
D = 2300 * 3.0856775814913673e18
_orig_init = run.EnergyConstrainedModel.__init__
def _init(self, fixed):
    _orig_init(self, fixed)
    nu = 2.998e14 / self.wavelength
    lum = lambda F: 4 * np.pi * D**2 * abs(np.trapezoid(F * 1e-23, nu)) / LSUN
    self.L_lobe1, self.L_lobe2 = lum(self.area1), lum(self.area2)
run.EnergyConstrainedModel.__init__ = _init
_orig_lp = run.EnergyConstrainedModel.log_probability
def _lp(self, theta):
    alpha = float(theta[0])
    run.LUMINOSITY_LIMIT_LSUN = LSTAR - (alpha * self.L_lobe1 + (1 - alpha) * self.L_lobe2)
    return _orig_lp(self, theta)
run.EnergyConstrainedModel.log_probability = _lp
sys.argv = ["x", "--walkers", "32", "--steps", "4000", "--burn", "1200", "--thin", "5", "--seed", "20261115"]
run.main()
