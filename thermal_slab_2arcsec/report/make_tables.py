"""Turn the distance-grid numerical summary into three LaTeX tables."""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def render(cases, caption, fmt, quantity):
    depths = tuple(next(iter(cases.values())))
    rows = [
        r"\begin{table}[H]", r"\centering", rf"\caption{{{caption}}}",
        r"\small", r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
        r"\(r\) (arcsec) & \multicolumn{7}{c@{}}{Normal 40 \(\mu\)m absorption depth} \\",
        r"\cmidrule(l){2-8}",
        r" & " + " & ".join(depths) + r" \\",
        r"\midrule",
    ]
    for distance, model in cases.items():
        data = [format(quantity(model[depth]), fmt) for depth in depths]
        rows.append(" & ".join((distance, *data)) + r" \\")
    return "\n".join((*rows, r"\bottomrule", r"\end{tabular}", r"\end{table}"))


def main():
    results = json.loads((HERE.parent / "small_grain_distance_summary.json").read_text())
    cases = results["cases_by_distance_arcsec"]
    tables = (
        render(cases, "Outer-face dust temperature (K).", ".1f", lambda q: q["temperature_inner_mid_outer_K"][-1]),
        render(cases, r"Wavelength of the outer thermal peak in \(\nu F_\nu\) (\(\mu\)m).", ".1f",
               lambda q: q["outer_thermal_peak_nuFnu_um"]),
        render(cases, r"Outer thermal radiation as a percentage of the incident stellar power.", ".2f",
               lambda q: 100 * q["fraction_incident_power"]["thermal_outer"]),
    )
    (HERE / "grid_tables.tex").write_text("\n\n".join(tables) + "\n")


if __name__ == "__main__":
    main()
