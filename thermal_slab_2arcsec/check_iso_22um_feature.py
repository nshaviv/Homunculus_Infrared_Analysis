"""Extract the published SWS and dust templates and test a 22 μm absorber."""

import argparse
import json
from pathlib import Path
import tarfile

import matplotlib.pyplot as plt
import numpy as np
import pymupdf
from scipy.optimize import lsq_linear


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "veined_wall_test"
STEM = "iso_22um_feature"


def vector_curves(archive, name, x_ticks, y_ticks, groups):
    """Recover flux and wavelength using the vector positions of labeled ticks."""
    with pymupdf.open(stream=archive.extractfile(name).read(), filetype="pdf") as document:
        paths = {path["seqno"]: path for path in document[0].get_drawings()}
    x1, x2 = [paths[key]["rect"].x0 for key in x_ticks]
    y1, y2 = [paths[key]["rect"].y0 for key in y_ticks]
    result = {}
    for label, indices in groups.items():
        points = np.array([(p.x, p.y) for k in indices for item in paths[k]["items"]
                           if item[0] == "l" for p in item[1:]])
        wave = 10**(1.+(points[:, 0]-x1)/(x2-x1))
        flux = 10**(3.+(points[:, 1]-y1)/(y2-y1))
        keep = (wave >= 17.8) & (wave <= 26.2)
        ordered = np.argsort(wave[keep])
        result[label] = np.column_stack((wave[keep], flux[keep]))[ordered]
    return result


def bin_median(points, edges):
    return np.array([np.median(points[(points[:, 0] >= a) & (points[:, 0] < b), 1])
                     for a, b in zip(edges[:-1], edges[1:])])


def fit(wave, data, templates, keep, degree, width=None):
    x = (wave-22.)/4.
    terms = [x**k for k in range(degree+1)]
    lower = [-np.inf]*(degree+1)
    for template in templates.T:
        terms.append(template)
        lower.append(0.)
    if width is not None:
        # To first order in optical depth, a shallow trough can be tested as
        # a negative component in kJy on the local continuum.
        terms.append(-np.exp(-.5*((wave-22.)/width)**2))
        lower.append(0.)
    basis = np.column_stack(terms)
    coefficients = lsq_linear(basis[keep], data[keep], bounds=(lower, np.inf)).x
    return basis @ coefficients, coefficients


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arxiv_source", type=Path, help="Source archive for arXiv:1706.05112v1")
    args = parser.parse_args()
    with tarfile.open(args.arxiv_source) as archive:
        curves = vector_curves(archive, "f9b.pdf", (57, 58), (112, 113), {
            "iso": range(1, 26), "corundum": [42], "augite_cool": [43], "augite_warm": [44],
        })
        curves.update(vector_curves(archive, "f9c.pdf", (69, 70), (127, 128), {
            "published_model": [45], "iso_check": range(1, 26),
        }))
    edges = np.linspace(18., 26., 81)
    wave = .5*(edges[1:]+edges[:-1])
    data = bin_median(curves["iso"], edges)/1000.
    duplicate = bin_median(curves["iso_check"], edges)/1000.
    np.testing.assert_allclose(data, duplicate, rtol=.01)
    templates = np.column_stack([np.interp(wave, *curves[k].T)/1000. for k in
                                 ("corundum", "augite_cool", "augite_warm")])
    assert np.all(np.isfinite(data)) and np.all(templates > 0.)
    published = np.interp(wave, *curves["published_model"].T)/1000.
    trough = (wave >= 21.) & (wave <= 23.)
    all_bins = np.ones(len(wave), dtype=bool)
    shoulders = ((wave >= 20.05) & (wave <= 20.45)) | ((wave >= 23.7) & (wave <= 24.1))
    local_continuum = np.polyval(np.polyfit(wave[shoulders], data[shoulders], 1), wave)

    def metrics(prediction):
        residual = data-prediction
        return {"rms_kJy_18_to_26": float(np.sqrt(np.mean(residual**2))),
                "rms_kJy_21_to_23": float(np.sqrt(np.mean(residual[trough]**2))),
                "mean_data_minus_model_kJy_21_to_23": float(np.mean(residual[trough])),
                "min_data_minus_model_kJy_21_to_23": float(np.min(residual[trough]))}

    summary = {"observation": "ISO SWS 07100250, Morris et al. (2017) Figure 9b reduced spectrum",
               "local_observed_dip": metrics(local_continuum),
               "published_emission_model_A": metrics(published)}
    plotted = {}
    for degree in (1, 2):
        control, _ = fit(wave, data, templates[:, :0], all_bins, degree)
        emission, c = fit(wave, data, templates, all_bins, degree)
        held_out, _ = fit(wave, data, templates, ~trough, degree)
        stats = {"smooth_only": metrics(control), "emission_only": metrics(emission),
                 "emission_21_to_23_um_held_out": metrics(held_out),
                 "emission_template_scales": c[-3:].tolist()}
        for width in (.45, .75, 1.10):
            absorbed, a = fit(wave, data, templates, all_bins, degree, width)
            stats[f"with_22um_absorption_sigma_{width:g}"] = dict(
                metrics(absorbed), absorption_depth_kJy=float(a[-1]))
            if degree == 2 and width == .75:
                plotted["Emission + 22 μm trough"] = absorbed
        summary[f"continuum_degree_{degree}"] = stats
        if degree == 2:
            plotted["Corundum + silicates"] = emission
            plotted["Emission, 21–23 μm withheld"] = held_out
    (OUTPUT / f"{STEM}.json").write_text(json.dumps(summary, indent=2)+"\n")
    np.savetxt(OUTPUT / f"{STEM}.csv", np.column_stack((wave, data, published, *plotted.values(), templates)),
               delimiter=",", comments="",
               header="wavelength_um,ISO_kJy,Morris_model_A_kJy,emission_plus_trough_kJy,"
                      "corundum_silicates_kJy,emission_holdout_kJy,"
                      "Morris_corundum_kJy,Morris_augite_cool_kJy,Morris_augite_warm_kJy")
    plot(wave, data, published, plotted)


def plot(wave, data, published, curves):
    fig, (ax, residual) = plt.subplots(2, 1, figsize=(7.7, 5.2), sharex=True,
                                       height_ratios=(2, 1), layout="constrained")
    for panel in (ax, residual):
        panel.set_axisbelow(True)
        panel.grid(alpha=.23)
        panel.axvspan(21, 23, color="#dae5ed", alpha=.6)
    ax.plot(wave, data, color=".18", lw=1.5, label="ISO SWS, Morris et al. (2017)", zorder=5)
    colors = ("#874d83", "#26688f", "#ba5a20")
    for (label, prediction), color in zip(curves.items(), colors):
        style = ":" if "withheld" in label else "-"
        ax.plot(wave, prediction, color=color, ls=style, lw=1.3, label=label)
        residual.plot(wave, data-prediction, color=color, ls=style, lw=1.3)
    ax.plot(wave, published, color=".30", ls="--", lw=1.1, label="Published emission Model A")
    residual.plot(wave, data-published, color=".30", ls="--", lw=1.1)
    residual.axhline(0., color=".65", lw=.85)
    ax.set(ylabel="Flux density (kJy)", xlim=(18, 26))
    residual.set(xlabel="Wavelength (μm)", ylabel="Data − model (kJy)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    for suffix in ("png", "pdf"):
        fig.savefig(OUTPUT / f"{STEM}.{suffix}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
