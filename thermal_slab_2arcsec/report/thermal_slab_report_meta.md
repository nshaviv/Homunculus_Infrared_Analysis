# An illuminated dust slab near Eta Carinae — source and provenance

- Report sources: `main.tex` (layout), `body.tex` (text and equations), and `grid_tables.tex` (results tables). The three figures are already rendered in the parent `thermal_slab_2arcsec/` directory. From this report directory run `python3 make_tables.py` to refresh the LaTeX tables, then twice run `pdflatex -interaction=nonstopmode -halt-on-error -jobname=thermal_slab_report main.tex`.
- Numerical grid: `../small_grain_distance_summary.json`, `../small_grain_distance_profiles.csv`, and `../small_grain_distance_spectra.csv`. Solver and grid driver: `../solve_slab.py` and `../small_grain_distance_sweep.py`. Each input plot has its own nearby caption and metadata, including the optical-constant table and numerical settings.
- Scope: isolated plane-parallel slabs, not a lobe or integrated-spectrum fit. The 20-case 1–4 arcsec study was expanded in both distance and column to 42 cases. No change to the paper's aperture fits was made.
- Final deliverable: `thermal_slab_report.pdf`, eight A4 pages. Built with two PDFLaTeX passes. No unresolved references or overfull boxes; PDF syntax checked with qpdf and the cover, equations, figures, and tables were visually inspected.
- OpenCode session `ses_dc88dd39bffet6A69aPKabJsTk`, December 2, 2026.
