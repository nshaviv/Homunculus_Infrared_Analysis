"""Plot the best point and posterior predictions of the conditional corundum fit."""

import json

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from render_smith_interpolated_fit import EDGES, FIXED, plot_spectra, render_profiles
from sample_corundum_2p5 import AREA, STEM, add_trial_torus, setup


def main():
    model, reference, *_ = setup()
    fit = json.loads(STEM.with_suffix(".json").read_text())
    observed = json.loads(FIXED.read_text())
    with np.load(STEM.with_suffix(".grid.npz")) as saved:
        interpolate = RegularGridInterpolator((saved["mass"], saved["corundum"]), saved["grid"])
    with np.load(STEM.with_suffix(".npz")) as saved:
        chain = saved["chains"].reshape(-1, len(fit["best"]))
        sample = chain[np.random.default_rng(245).choice(len(chain), 8192, replace=False)]

    def components(points):
        transfer = interpolate(points[:, :2])
        torus = np.column_stack((np.full(len(points), np.log(AREA)), points[:, 3:]))
        total = np.exp(add_trial_torus(model, reference, transfer, points[:, 2],
                                      torus=torus, long_wave=24.5))
        return total, np.exp(transfer[:, :total.shape[1]])

    flux, wall = components(np.asarray(fit["best"])[None])
    np.testing.assert_allclose(flux[0], fit["best_exact_flux"], rtol=1e-9, atol=1e-8)
    best = dict(flux=flux[0], wall=wall[0], torus=(flux-wall)[0], label="Best fit")
    total, _ = components(sample)
    spectra = np.quantile(total, (.16, .84), axis=0)
    plot_spectra(model, None, best, STEM, posterior=spectra)
    n = len(model.profile_centers)
    profiles = total[:, -2*n:].reshape(-1, 2, n)
    normalized = 100*profiles/(profiles.sum(axis=-1, keepdims=True)*np.diff(EDGES))
    bands = np.quantile(normalized.reshape(-1, 2*n), (.16, .84), axis=0)
    render_profiles(model, observed, best, posterior=bands,
                    output=STEM.with_name(STEM.name+"_profiles"))


if __name__ == "__main__":
    main()
