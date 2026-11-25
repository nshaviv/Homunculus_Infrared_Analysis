#!/usr/bin/env python3
"""Paper Figure 9: intuitive projected-shell and LOS-cutaway illustration.

Panel (a) preserves the registered HST/ACS outline and the exact Area 1/2
aperture positions, but deliberately removes the dusty surface texture. Panel
(b) reuses that HST-derived outline as a transparent shell cutaway. Parallel
lines of sight then illustrate the topology needed by the transfer model:

* Area 1 grazes one finite-thickness wall and never enters the cavity.
* Area 2 crosses the rear wall, the empty cavity, and the front wall.

The central hot component is shown as a compact shell, while the foreground it
heats is a highlighted patch of the observer-facing Homunculus shell. Panel
(b) is an explanatory cutaway, not a metrically reconstructed depth map;
panel (a) carries the exact registered sky-plane information.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, FancyArrowPatch, PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    label,
)


HERE = Path(__file__).resolve().parent
PUBLICATION = HERE.parents[2]
OUT = PUBLICATION / "figures"
HST_IMAGE = PUBLICATION / "data/hst_acs_hrc/analysis_hst_composite_crop.png"
PROFILE = HERE / "screen_temperature_profile.json"

PIXEL_SCALE_ARCSEC = 0.025
HST_SIZE = 950
ETA_RAW = (627.0, 598.0)
AREA1_RAW = dict(center=(685.0, 769.0), width=31.0, height=40.0)
AREA2_RAW = dict(center=(521.0, 759.0), width=73.0, height=82.0)

# Reproducible HST-outline extraction. The threshold is applied only after a
# broad Gaussian smoothing, so it follows the outer lobe silhouette rather
# than the internal dust lanes.
OUTLINE_THRESHOLD = 0.20
OUTLINE_SMOOTHING_PIXELS = 20.0
SHELL_THICKNESS_PIXELS = 45

PAPER = "#fbfaf7"
INK = "#22272b"
MUTED = "#687078"
SHELL = "#8cb6c3"
SHELL_EDGE = "#426f7b"
SHELL_INNER = "#7397a0"
AREA1 = "#c94f45"
AREA2 = "#2b6ca3"
HOT = "#f5a21a"
HOT_DARK = "#b64b1f"
FOREGROUND = "#d94d37"


def figure1_coordinates(x: float, y: float) -> tuple[float, float]:
    """Original HST PNG coordinates -> established Figure-1 orientation."""
    return HST_SIZE - y, HST_SIZE - x


def hst_shell() -> dict[str, object]:
    """Trace the large-scale Homunculus outline from the registered HST image."""
    image = np.asarray(
        Image.open(HST_IMAGE).convert("RGB").transpose(Image.Transpose.TRANSVERSE),
        dtype=float,
    ) / 255.0
    luminance = image @ np.asarray([0.2126, 0.7152, 0.0722])
    smooth = gaussian_filter(luminance, OUTLINE_SMOOTHING_PIXELS)

    yy, xx = np.indices(smooth.shape)
    # Excludes field stars and detector edges while retaining both lobes.
    roi = ((xx - 350.0) / 320.0) ** 2 + ((yy - 350.0) / 360.0) ** 2 < 1.0
    candidate = (smooth > OUTLINE_THRESHOLD) & roi
    components, _ = label(candidate)
    eta_xy = figure1_coordinates(*ETA_RAW)
    eta_yx = (int(round(eta_xy[1])), int(round(eta_xy[0])))
    component_id = int(components[eta_yx])
    if component_id == 0:
        sizes = np.bincount(components.ravel())
        sizes[0] = 0
        component_id = int(np.argmax(sizes))
    outer = components == component_id
    outer = binary_closing(outer, iterations=6)
    outer = binary_fill_holes(outer)
    inner = binary_erosion(outer, iterations=SHELL_THICKNESS_PIXELS)
    shell = outer & ~inner

    registration = {
        "eta": eta_xy,
        "area1": {**AREA1_RAW, "center": figure1_coordinates(*AREA1_RAW["center"])},
        "area2": {**AREA2_RAW, "center": figure1_coordinates(*AREA2_RAW["center"])},
    }
    return {"outer": outer, "inner": inner, "shell": shell,
            "registration": registration}


def shell_rgba(shell: np.ndarray, outer: np.ndarray) -> np.ndarray:
    """A texture-free translucent shell with a restrained glass-like depth cue."""
    rgba = np.zeros((*shell.shape, 4), dtype=float)
    rgb = np.asarray(plt.matplotlib.colors.to_rgb(SHELL))
    distance = distance_transform_edt(outer)
    edge_weight = np.clip(1.0 - distance / (SHELL_THICKNESS_PIXELS + 1.0), 0.0, 1.0)
    rgba[..., :3] = rgb
    rgba[..., 3] = shell * (0.13 + 0.16 * edge_weight)
    return rgba


def compound_ellipse(center, width, height, thickness, **kwargs) -> PathPatch:
    """Return a true annular ellipse (transparent interior), used for hot shell."""
    cx, cy = center
    t = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
    outer = np.column_stack([cx + 0.5 * width * np.cos(t),
                             cy + 0.5 * height * np.sin(t)])
    inner = np.column_stack([cx + 0.5 * (width - 2 * thickness) * np.cos(t[::-1]),
                             cy + 0.5 * (height - 2 * thickness) * np.sin(t[::-1])])
    vertices = np.vstack([outer, outer[:1], inner, inner[:1]])
    codes = ([MplPath.MOVETO] + [MplPath.LINETO] * (len(outer) - 1)
             + [MplPath.CLOSEPOLY]
             + [MplPath.MOVETO] + [MplPath.LINETO] * (len(inner) - 1)
             + [MplPath.CLOSEPOLY])
    return PathPatch(MplPath(vertices, codes), **kwargs)


def foreground_layer(shell: np.ndarray, eta: tuple[float, float]) -> np.ndarray:
    """Observer-facing shell patch heated by the hidden central component."""
    yy, xx = np.indices(shell.shape)
    eta_x, eta_y = eta
    forward = 1.0 / (1.0 + np.exp(-(xx - eta_x - 45.0) / 15.0))
    vertical = np.exp(-0.5 * ((yy - eta_y) / 92.0) ** 2)
    strength = shell.astype(float) * forward * vertical
    cmap = LinearSegmentedColormap.from_list(
        "heated_foreground", [HOT, "#f0702f", FOREGROUND, "#8f2f35"]
    )
    rgba = cmap(np.clip((xx - eta_x) / 260.0, 0.0, 1.0))
    rgba[..., 3] = 0.78 * strength
    return rgba


def draw_shell(ax, data: dict[str, object], foreground: bool = True) -> None:
    outer = data["outer"]
    inner = data["inner"]
    shell = data["shell"]
    eta = data["registration"]["eta"]
    ax.imshow(shell_rgba(shell, outer), origin="upper", interpolation="bilinear", zorder=1)
    ax.contour(outer.astype(float), levels=[0.5], colors=[SHELL_EDGE],
               linewidths=1.05, alpha=0.92, zorder=3)
    ax.contour(inner.astype(float), levels=[0.5], colors=[SHELL_INNER],
               linewidths=0.65, alpha=0.72, zorder=3)
    if foreground:
        ax.imshow(foreground_layer(shell, eta), origin="upper",
                  interpolation="bilinear", zorder=2)


def draw_hot_shell(ax, eta: tuple[float, float], hidden_area: float, scale=1.0) -> None:
    radius = np.sqrt(hidden_area / np.pi) / PIXEL_SCALE_ARCSEC * scale
    eta_x, eta_y = eta
    for factor, alpha in ((1.35, 0.035), (1.18, 0.07), (1.06, 0.12)):
        ax.add_patch(Ellipse((eta_x, eta_y), 1.32 * radius * factor,
                             2.0 * radius * factor, facecolor=HOT,
                             edgecolor="none", alpha=alpha, zorder=4))
    ax.add_patch(compound_ellipse(
        (eta_x, eta_y), 1.32 * radius, 2.0 * radius, 0.23 * radius,
        facecolor=HOT, edgecolor=HOT_DARK, lw=0.8, alpha=0.90, zorder=5,
    ))


def draw_locator_panel(ax, data: dict[str, object], hidden_area: float) -> None:
    ax.set_facecolor(PAPER)
    draw_shell(ax, data, foreground=True)
    registration = data["registration"]
    draw_hot_shell(ax, registration["eta"], hidden_area, scale=0.78)

    for key, color, label_text in (("area1", AREA1, "Area 1"),
                                   ("area2", AREA2, "Area 2")):
        aperture = registration[key]
        cx, cy = aperture["center"]
        width, height = aperture["width"], aperture["height"]
        ax.add_patch(Rectangle((cx - width / 2, cy - height / 2), width, height,
                               fill=False, ec=color, lw=1.2, zorder=8))
        ax.text(cx, cy - height / 2 - 12, label_text, color=color,
                fontsize=8.4, fontweight="medium", ha="center", va="bottom", zorder=9)

    ax.annotate("hot hidden shell", xy=registration["eta"], xytext=(535, 285),
                color=HOT_DARK, fontsize=7.3, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=HOT_DARK, lw=0.65), zorder=9)
    ax.annotate("heated foreground shell", xy=(555, 335), xytext=(505, 405),
                color=FOREGROUND, fontsize=7.3, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=FOREGROUND, lw=0.65), zorder=9)
    ax.text(17, 20, "(a) HST-derived outline", color=INK,
            fontsize=9.3, ha="left", va="top", zorder=9)
    ax.set_xlim(20, 690)
    ax.set_ylim(720, -5)
    ax.set_aspect("equal")
    ax.axis("off")


def row_intervals(mask: np.ndarray, y: int) -> tuple[float, float]:
    x = np.flatnonzero(mask[y])
    if len(x) == 0:
        raise RuntimeError(f"No shell pixels at illustrative row y={y}.")
    return float(x.min()), float(x.max())


def arrow_to_observer(ax, y: float, color: str, x0=40, x1=690, lw=1.05) -> None:
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                                 mutation_scale=10, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=6))


def draw_cutaway_panel(ax, data: dict[str, object], hidden_area: float) -> None:
    ax.set_facecolor(PAPER)
    draw_shell(ax, data, foreground=True)
    eta = data["registration"]["eta"]
    draw_hot_shell(ax, eta, hidden_area, scale=0.92)

    outer = data["outer"]
    inner = data["inner"]
    # Selected from the HST-derived mask: Area 1 lies in finite shell but
    # outside the eroded cavity; Area 2 contains both shell and cavity.
    y1 = 40
    y2 = 455
    o1_l, o1_r = row_intervals(outer, y1)
    o2_l, o2_r = row_intervals(outer, y2)
    i2_l, i2_r = row_intervals(inner, y2)

    # Area 1: one long, uninterrupted shell path; no cavity segment.
    arrow_to_observer(ax, y1, AREA1)
    ax.plot([o1_l, o1_r], [y1, y1], color=AREA1, lw=6.0, alpha=0.78,
            solid_capstyle="round", zorder=7)
    ax.plot([o1_l, o1_r], [y1, y1], color="#fff2ee", lw=1.3, alpha=0.95,
            solid_capstyle="round", zorder=8)
    ax.text(52, y1 - 15, "Area 1", color=AREA1, fontsize=8.8,
            fontweight="medium", ha="left", va="bottom", zorder=9)
    # Area 2: rear wall, void, front wall. The cavity is deliberately dashed.
    arrow_to_observer(ax, y2, AREA2)
    ax.plot([o2_l, i2_l], [y2, y2], color=AREA2, lw=5.3, alpha=0.82,
            solid_capstyle="round", zorder=7)
    ax.plot([i2_r, o2_r], [y2, y2], color=AREA2, lw=5.3, alpha=0.82,
            solid_capstyle="round", zorder=7)
    ax.plot([i2_l, i2_r], [y2, y2], color=MUTED, lw=1.15,
            ls=(0, (4, 3)), alpha=0.88, zorder=8)
    ax.text(52, y2 - 15, "Area 2", color=AREA2, fontsize=8.8,
            fontweight="medium", ha="left", va="bottom", zorder=9)
    ax.text((o2_l + i2_l) / 2, y2 + 25, "rear shell", color=AREA2,
            fontsize=7.2, ha="center", va="top", zorder=9)
    ax.text((i2_l + i2_r) / 2, y2 + 25, "empty cavity", color=MUTED,
            fontsize=7.2, ha="center", va="top", zorder=9)
    ax.text((i2_r + o2_r) / 2, y2 + 25, "front shell", color=AREA2,
            fontsize=7.2, ha="center", va="top", zorder=9)

    ax.annotate(r"one long shell path; no cavity crossing" "\n"
                r"$\Rightarrow$ limb brightening",
                xy=((o1_l + o1_r) / 2, y1),
                xytext=((o1_l + o1_r) / 2, 88),
                color=AREA1, fontsize=7.3, ha="center", va="top", zorder=9,
                arrowprops=dict(arrowstyle="-", color=AREA1, lw=0.65),
            path_effects=[pe.withStroke(linewidth=2.5, foreground=PAPER)])
    ax.annotate("hot hidden shell", xy=eta, xytext=(470, 255),
                color=HOT_DARK, fontsize=7.5, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=HOT_DARK, lw=0.7), zorder=9)
    ax.annotate("heated foreground shell", xy=(565, eta[1]), xytext=(470, 365),
                color=FOREGROUND, fontsize=7.5, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=FOREGROUND, lw=0.7), zorder=9)
    ax.text(665, 675, "to observer", color=INK, fontsize=7.6,
            ha="right", va="bottom", zorder=9)
    ax.add_patch(FancyArrowPatch((585, 688), (690, 688), arrowstyle="-|>",
                                 mutation_scale=10, color=INK, lw=0.8, zorder=9))
    ax.text(25, 155, "(b) Line-of-sight cutaway", color=INK,
            fontsize=9.3, ha="left", va="top", zorder=9)
    ax.text(17, 705, "schematic depth view; not to scale", color=MUTED,
            fontsize=6.7, ha="left", va="bottom", zorder=9)
    ax.set_xlim(20, 700)
    ax.set_ylim(720, -5)
    ax.set_aspect("equal")
    ax.axis("off")


def main() -> None:
    profile = json.loads(PROFILE.read_text())
    hidden_area = float(profile["area_arcsec2"])
    data = hst_shell()

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.0,
        "savefig.facecolor": PAPER,
    })
    fig = plt.figure(figsize=(7.2, 4.05), facecolor=PAPER)
    grid = fig.add_gridspec(1, 2, width_ratios=(0.82, 1.18), wspace=0.025,
                            left=0.012, right=0.995, bottom=0.02, top=0.99)
    draw_locator_panel(fig.add_subplot(grid[0, 0]), data, hidden_area)
    draw_cutaway_panel(fig.add_subplot(grid[0, 1]), data, hidden_area)

    OUT.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(OUT / f"homunculus_model_schematic_intuitive.{extension}", dpi=600,
                    facecolor=PAPER, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    y1, y2 = 40, 455
    metadata = {
        "hst_source": str(HST_IMAGE),
        "figure1_registration_preserved_in_panel_a": True,
        "outline_threshold_after_smoothing": OUTLINE_THRESHOLD,
        "outline_smoothing_pixels": OUTLINE_SMOOTHING_PIXELS,
        "illustrated_shell_thickness_pixels": SHELL_THICKNESS_PIXELS,
        "area1_cutaway_row_pixels": y1,
        "area1_cutaway_enters_cavity": bool(np.any(data["inner"][y1])),
        "area2_cutaway_row_pixels": y2,
        "area2_cutaway_enters_cavity": bool(np.any(data["inner"][y2])),
        "hidden_projected_area_arcsec2": hidden_area,
        "hidden_equivalent_radius_arcsec": float(np.sqrt(hidden_area / np.pi)),
        "cutaway_is_metric_depth_reconstruction": False,
    }
    (HERE / "figure9_intuitive_shell_cutaway_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
