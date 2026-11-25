"""Emulator for the trapped-radiation placement R_b = (L*/(2 pi sigma T^4))^1/2 (Claude, 2026-11-24).
Same as two_temperature/build_emulator_ext.py except for the source radius. Output: fig8_trapped/layered_transfer_temperature_emulator.npz"""
import inspect, sys, textwrap
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; GR = HERE.parent
sys.path.insert(0, str(GR)); import good_run as gr  # noqa
gr.patch_geometry()
import mcmc_figure8_alpha_tau_components as prev  # noqa
prev.INPUT_RESULTS = gr.OUT["fig8_alpha_hidden"]; prev.POSTERIOR_RESULTS = gr.POST
import mcmc_figure8_temperature_energy_constrained as run  # noqa
src = textwrap.dedent(inspect.getsource(run.build_emulator))
old = """        hidden_radius_cm = heating.AREA2_FRONT_RADIUS_CM * (
            rare_temperature / background_temperature
        ) ** 2"""
new = """        hidden_radius_cm = float(np.sqrt(5.0e6 * L_SUN_CGS / (2.0 * np.pi * 5.670374e-5 * background_temperature**4)))"""
assert src.count(old) == 1
ns = run.__dict__; exec(src.replace(old, new), ns)
run.TEMPERATURE_AXIS_K = np.asarray([200., 230., 260., 300., 340., 390., 450., 520., 600., 700., 800.])
run.AREA_AXIS = np.geomspace(0.15, 18.0, 15)
run.OUTPUT_RESULTS = HERE; run.EMULATOR_FILE = HERE / "layered_transfer_temperature_emulator.npz"
ns["build_emulator"](prev.load_fixed_inputs())
print("done")
