"""Reproduce the per-latitude LOS responses used by the two-wall Area-2 MCMC.

This follows the supplied Projected Column Density report:

    dM = M_shell p(lambda) dOmega
    R(lambda) = v(lambda) t
    Sigma_radial = M_shell p(lambda) / R(lambda)^2
    Sigma_LOS = Sigma_radial |rhat.nhat| / |nhat.ellhat|

The mass and velocity curves are PCHIP interpolated and the angular mass curve
is normalized over 4*pi.  The two latitude/azimuth pairs come from the same
central Area-2 STL sightline that intersects the front at 80 degrees and the
back at 28.4287325985 degrees.  The surface normal is calculated from the
report's axisymmetric velocity surface.  Homologous launch-time layers have
the same normal/projection ratio, so the 101-layer finite-duration calculation
does not change C = Sigma_radial/Sigma_LOS at fixed latitude and azimuth.

The fitted Area-2 dense/rare parameters are total LOS columns.  This script
also prints the exact partition obtained by (1) imposing the Smith radial
back/front ratio and then (2) requiring front_LOS + back_LOS = total_LOS.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator


M_SUN_G = 1.98847e33
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
AGE_YR = 2000.0 - 1847.1
INCLINATION_DEG = 41.0

# Central-ray intersections from the independently validated STL calculation.
FRONT_POINT_NATIVE = np.asarray(
    [0.471913140, -0.365572188, -3.385451418], dtype=float
)
BACK_POINT_NATIVE = np.asarray(
    [2.312908973, -0.365572188, -1.267627974], dtype=float
)
FRONT_SIGNED_LATITUDE_DEG = -80.0
BACK_SIGNED_LATITUDE_DEG = -28.4287325985


def read_named_curve(path: Path, value_name: str):
    table = np.genfromtxt(path, delimiter=",", names=True)
    x = np.asarray(table["theta"], dtype=float)
    y = np.asarray(table[value_name], dtype=float)
    order = np.argsort(x)
    return PchipInterpolator(np.deg2rad(x[order]), y[order])


def normalized_mass_curve(path: Path):
    raw = read_named_curve(path, "dMdOmega")
    latitude = np.linspace(0.0, np.pi / 2.0, 10001)
    # Mirroring across the equator gives 4*pi times one quadrant integral.
    normalization = 4.0 * np.pi * np.trapezoid(
        raw(latitude) * np.cos(latitude), latitude
    )
    return lambda latitude_rad: raw(latitude_rad) / normalization, normalization


def crossing_response(point, signed_latitude_deg, mass_per_sr, velocity_curve):
    signed_latitude = np.deg2rad(float(signed_latitude_deg))
    absolute_latitude = abs(signed_latitude)
    azimuth = float(np.arctan2(point[1], point[0]))

    velocity = float(velocity_curve(absolute_latitude))
    # v(lambda) is tabulated in km/s and differentiated with respect to
    # latitude in radians.  The sign converts d/d|lambda| to d/d(lambda).
    signed_velocity_derivative = (
        np.sign(signed_latitude)
        * float(velocity_curve.derivative()(absolute_latitude))
    )
    logarithmic_radius_slope = signed_velocity_derivative / velocity

    rhat = np.asarray(
        [
            np.cos(signed_latitude) * np.cos(azimuth),
            np.cos(signed_latitude) * np.sin(azimuth),
            np.sin(signed_latitude),
        ]
    )
    latitude_hat = np.asarray(
        [
            -np.sin(signed_latitude) * np.cos(azimuth),
            -np.sin(signed_latitude) * np.sin(azimuth),
            np.cos(signed_latitude),
        ]
    )

    # For S(lambda,phi)=R(lambda) rhat, the outward normal is proportional to
    # rhat - [R'(lambda)/R(lambda)] lambda_hat.
    normal = rhat - logarithmic_radius_slope * latitude_hat
    normal /= np.linalg.norm(normal)
    if np.dot(normal, rhat) < 0.0:
        normal = -normal

    inclination = np.deg2rad(INCLINATION_DEG)
    line_of_sight = np.asarray(
        [np.sin(inclination), 0.0, np.cos(inclination)]
    )
    radial_dot_normal = abs(float(np.dot(rhat, normal)))
    normal_dot_los = abs(float(np.dot(normal, line_of_sight)))
    los_to_radial = normal_dot_los / radial_dot_normal

    physical_radius = velocity * 1.0e5 * AGE_YR * SECONDS_PER_YEAR
    p_latitude = float(mass_per_sr(absolute_latitude))
    k_radial = M_SUN_G * p_latitude / physical_radius**2
    k_los = k_radial / los_to_radial

    return {
        "absolute_latitude_deg": np.rad2deg(absolute_latitude),
        "signed_latitude_deg": np.rad2deg(signed_latitude),
        "azimuth_deg": np.rad2deg(azimuth),
        "velocity_km_s": velocity,
        "physical_radius_cm": physical_radius,
        "mass_probability_per_sr": p_latitude,
        "rhat_dot_normal_abs": radial_dot_normal,
        "normal_dot_los_abs": normal_dot_los,
        "los_to_radial_C": los_to_radial,
        "K_radial_g_cm2_per_Msun": k_radial,
        "K_LOS_g_cm2_per_Msun": k_los,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smith-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "homunculus-IR-smith",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            Path(__file__).resolve().parent
            / "area2_two_wall_los_response.csv"
        ),
    )
    args = parser.parse_args()

    mass_per_sr, mass_normalization = normalized_mass_curve(
        args.smith_dir / "Mass-per-SolidAngle.csv"
    )
    velocity = read_named_curve(args.smith_dir / "v_vs_theta.csv", "v")
    front = crossing_response(
        FRONT_POINT_NATIVE, FRONT_SIGNED_LATITUDE_DEG, mass_per_sr, velocity
    )
    back = crossing_response(
        BACK_POINT_NATIVE, BACK_SIGNED_LATITUDE_DEG, mass_per_sr, velocity
    )
    back_to_front_los = (
        back["K_LOS_g_cm2_per_Msun"]
        / front["K_LOS_g_cm2_per_Msun"]
    )
    back_to_front_radial = (
        back["K_radial_g_cm2_per_Msun"]
        / front["K_radial_g_cm2_per_Msun"]
    )
    total_los_per_front_radial = (
        1.0 / front["los_to_radial_C"]
        + back_to_front_radial / back["los_to_radial_C"]
    )
    front_los_fraction = (
        1.0 / front["los_to_radial_C"]
    ) / total_los_per_front_radial
    back_los_fraction = (
        back_to_front_radial / back["los_to_radial_C"]
    ) / total_los_per_front_radial

    args.output.parent.mkdir(parents=True, exist_ok=True)
    columns = ["crossing", *front.keys()]
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerow({"crossing": "front_80deg", **front})
        writer.writerow({"crossing": "back_28p4287deg", **back})

    print(f"Mass-curve normalization integral = {mass_normalization:.15g}")
    for name, result in (("front", front), ("back", back)):
        print(f"\n{name.upper()}")
        for key, value in result.items():
            print(f"  {key:34s} = {value:.15g}")
    print(
        "\nK_radial,back / K_radial,front = "
        f"{back_to_front_radial:.15g}"
    )
    print(
        "K_LOS,back / K_LOS,front       = "
        f"{back_to_front_los:.15g}"
    )
    print(
        "For a fitted total LOS column: front fraction / back fraction = "
        f"{front_los_fraction:.15g} / {back_los_fraction:.15g}"
    )
    print(
        "Independent corrected-mass identity = "
        f"{front['los_to_radial_C']/front['K_radial_g_cm2_per_Msun']:.15g} / "
        f"{back_to_front_los*back['los_to_radial_C']/back['K_radial_g_cm2_per_Msun']:.15g}"
    )
    print(f"Wrote {args.output.resolve()}")


if __name__ == "__main__":
    main()
