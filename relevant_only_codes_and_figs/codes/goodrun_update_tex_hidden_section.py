"""Hidden-component rewrite on Alona's 2026-11-24 tex (Claude, 2026-11-24).
Input:  Homunculus_Mass_from_IR_alona_2026-11-24_input.tex (unchanged)
Output: Homunculus_Mass_from_IR_final_2026-11-24_mac_draft.tex
Sections 5.3-5.5 replaced by hidden_section_2026-11-24.tex; alpha and hidden numbers updated elsewhere
(self-consistent Fig-8 refit: results/claude_reff/good_run/fig8_consistent)."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]; HERE = Path(__file__).resolve().parent
s = (ROOT / "Homunculus_Mass_from_IR_alona_2026-11-24_input.tex").read_text()
a = s.index(r"\subsection{A hidden component in the integrated spectrum}")
b = s.index(r"\section{Discussion and Conclusions}")
s = s[:a] + (HERE / "hidden_section_2026-11-24.tex").read_text() + s[b:]
R = [
 (r"It requires approximately $6.2$--$8.3\,M_\odot$ under the", r"It requires approximately $6.3$--$8.5\,M_\odot$ under the"),
 (r"$\alpha$(Area~1)$+(1-\alpha)$(Area~2) with $\alpha=0.33$; $\alpha$ is", r"$\alpha$(Area~1)$+(1-\alpha)$(Area~2) with $\alpha=0.29$; $\alpha$ is"),
 ("i.e., 36\\% and 81\\% of the observed flux, and the $\\alpha$ mixture gives\n66\\%.", "i.e., 36\\% and 81\\% of the observed flux, and their mixture with\n$\\alpha=0.29$ gives 68\\%."),
 ("$3.40\\times10^4$~Jy, or 34\\% of the observed flux, and peaks near the", "$3.22\\times10^4$~Jy, or 32\\% of the observed flux, and peaks near the"),
 (r"(Section~\ref{sec:hidden_residual_component}), which yields $\alpha=0.33$.", r"(Section~\ref{sec:hidden_residual_component}), which yields $\alpha=0.29$."),
 (r"$\alpha$(b)$+(1-\alpha)$(c) with $\alpha=0.33$; $\alpha$ is defined by", r"$\alpha$(b)$+(1-\alpha)$(c) with $\alpha=0.29$; $\alpha$ is defined by"),
 ("93\\% of it, and the $\\alpha$ mixture 76\\%.", "93\\% of it, and their mixture with $\\alpha=0.29$ 78\\%."),
 ("integrated spectrum leaves 34\\% of the flux, concentrated toward the center,", "integrated spectrum leaves 32\\% of the flux, concentrated toward the center,"),
 (r"""example.  A 401~K background seen through a $\tau_{100}=0.27$ screen,
covering $5.3~\mathrm{arcsec^2}$, closes the long-wavelength deficit while
radiating no more than the luminosity of $\eta$~Car.  It contains
$6.2~M_\odot$, and $8.3~M_\odot$ if the screen is additional material.
Combined with the lobe bracket, the total is $8.9$--$10.9~M_\odot$ if the
screen belongs to the lobes, and $10.9$--$12.9~M_\odot$ if it does not.  The
$T\propto R^{-1/2}$ scaling places the background at roughly
$1.3\times10^{17}$~cm from the star, but this is not an independent spatial
measurement.""", r"""example.  A 396~K background seen through a $\tau_{100}=0.27$ screen,
covering $5.6~\mathrm{arcsec^2}$, closes the long-wavelength deficit while,
together with the lobes, radiating no more than the luminosity of
$\eta$~Car.  It contains $6.3~M_\odot$, and $8.5~M_\odot$ if the screen is
additional material.  Combined with the lobe bracket, the total is
$9.0$--$11.0~M_\odot$ if the screen belongs to the lobes, and
$11.2$--$13.2~M_\odot$ if it does not.  Radiative equilibrium in a structure that partly encloses
the star places the background $4.7\times10^{16}$~cm, about $1.4\arcsec$, from
the star, where its projected area and luminosity both fit and its kinetic
energy is only 5--9\% of that of the lobes."""),
]
R.append((r"""The three-dimensional morphology and orientation of the nebula were
additionally guided by the reconstruction of \citet{Steffen:2014}.  Together,
the adopted""", r"""Together, the adopted"""))  # Steffen 2014 / STL no longer used (Alona, 2026-11-25)
for o, n in R:
    c = s.count(o)
    if c != 1:
        raise SystemExit(f"count {c}: {o[:90]}")
    s = s.replace(o, n)
(ROOT / "Homunculus_Mass_from_IR_final_2026-11-24_mac_draft.tex").write_text(s)
print("ok")
