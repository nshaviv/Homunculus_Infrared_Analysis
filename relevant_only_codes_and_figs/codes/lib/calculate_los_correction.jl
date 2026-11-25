#!/usr/bin/env julia

"""Reproduce Figure 2 and calculate aperture-specific LOS amplification.

Usage:
    julia calculate_los_correction.jl /path/to/homunculus-IR-smith [output.csv]

The calculation follows thin_shell_column_density.jl, but accumulates both
Sigma_surface and Sigma_LOS for every front/rear shell crossing.
"""

using DelimitedFiles
using LinearAlgebra
using Printf
using Statistics

const MSUN_G = 1.98847e33
const SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
const KM_TO_CM = 1.0e5
const PIXELS = 600

struct SampleCurve
    theta::Vector{Float64}
    value::Vector{Float64}
end

function read_curve(path::String)
    rows = readdlm(path, ',', String; skipstart = 1)
    values = [
        (parse(Float64, strip(row[1])), parse(Float64, strip(row[2])))
        for row in eachrow(rows) if !isempty(strip(row[1]))
    ]
    return SampleCurve(first.(values), last.(values))
end

"""Shape-preserving cubic Hermite interpolation (PCHIP/Fritsch-Carlson)."""
function smooth_interpolate(x::Vector{Float64}, y::Vector{Float64}, q::Float64)
    q <= x[1] && return y[1]
    q >= x[end] && return y[end]
    i = searchsortedlast(x, q)
    h = diff(x)
    delta = diff(y) ./ h
    slope(k) = begin
        if k == 1
            candidate = ((2h[1] + h[2]) * delta[1] - h[1] * delta[2]) / (h[1] + h[2])
            return sign(candidate) != sign(delta[1]) ? 0.0 :
                   (sign(delta[1]) != sign(delta[2]) && abs(candidate) > abs(3delta[1]) ? 3delta[1] : candidate)
        elseif k == length(x)
            candidate = ((2h[end] + h[end - 1]) * delta[end] - h[end] * delta[end - 1]) / (h[end] + h[end - 1])
            return sign(candidate) != sign(delta[end]) ? 0.0 :
                   (sign(delta[end]) != sign(delta[end - 1]) && abs(candidate) > abs(3delta[end]) ? 3delta[end] : candidate)
        elseif delta[k - 1] * delta[k] <= 0
            return 0.0
        else
            w1, w2 = 2h[k] + h[k - 1], h[k] + 2h[k - 1]
            return (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
        end
    end
    t = (q - x[i]) / h[i]
    h00, h10 = 2t^3 - 3t^2 + 1, t^3 - 2t^2 + t
    h01, h11 = -2t^3 + 3t^2, t^3 - t^2
    return h00 * y[i] + h10 * h[i] * slope(i) + h01 * y[i + 1] + h11 * h[i] * slope(i + 1)
end

function axisymmetric_value(curve::SampleCurve, theta::Float64)
    latitude = abs(pi / 2 - theta)
    return smooth_interpolate(deg2rad.(curve.theta), curve.value, latitude)
end

function normalized_mass_distribution(curve::SampleCurve)
    theta = range(0.0, pi / 2; length = 10_001)
    integral = 4pi * sum(
        0.5 * (
            axisymmetric_value(curve, theta[i]) * sin(theta[i]) +
            axisymmetric_value(curve, theta[i + 1]) * sin(theta[i + 1])
        ) * (theta[i + 1] - theta[i]) for i in 1:length(theta)-1
    )
    return theta -> axisymmetric_value(curve, theta) / integral
end

triangle_normal(a, b, c) = normalize(cross(b - a, c - a))

function point_in_polygon(x::Float64, y::Float64, polygon)
    inside = false
    previous = length(polygon)
    for current in eachindex(polygon)
        xi, yi = polygon[current]
        xj, yj = polygon[previous]
        if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi
            inside = !inside
        end
        previous = current
    end
    return inside
end

function registered_aperture(bounds)
    x0, y0, x1, y1 = bounds
    source = [
        [700x0, 700(1 - y0)],
        [700x1, 700(1 - y0)],
        [700x1, 700(1 - y1)],
        [700x0, 700(1 - y1)],
    ]
    center_in = [350.0, 350.0]
    center_out = [327.3333333333333, 306.6666666666667]
    scale = 0.7422857142857143
    angle = deg2rad(-54.5)
    rotation = [cos(angle) -sin(angle); sin(angle) cos(angle)]
    return [rotation * (point - center_in) * scale + center_out for point in source]
end

function main(source_dir::String, output_csv::String)
    mass_curve = read_curve(joinpath(source_dir, "Mass-per-SolidAngle.csv"))
    velocity_curve = read_curve(joinpath(source_dir, "v_vs_theta.csv"))
    mass_per_sr = normalized_mass_distribution(mass_curve)

    inclination = deg2rad(41.0)
    los = [sin(inclination), 0.0, cos(inclination)]
    screen_x = [0.0, 1.0, 0.0]
    screen_y = normalize(cross(los, screen_x))
    age_years = 2000.0 - 1847.1
    duration_years = 20.0
    layer_count = 101
    theta_grid = collect(range(0.0, pi; length = 181))
    phi_grid = collect(range(0.0, 2pi; length = 361))
    radius(theta, age) = axisymmetric_value(velocity_curve, theta) * KM_TO_CM * age * SECONDS_PER_YEAR
    extent = 1.05 * maximum(radius(theta, age_years + duration_years / 2) for theta in theta_grid)
    los_map = zeros(Float64, PIXELS, PIXELS)
    # Keep the two physical shell orientations separate as well as retaining
    # their original all-crossing sum.  The report defines n-hat dot ell-hat
    # > 0 as observer-facing (front) and < 0 as rear-facing (back).
    front_los_map = zeros(Float64, PIXELS, PIXELS)
    back_los_map = zeros(Float64, PIXELS, PIXELS)
    front_los_latitude_weight_map = zeros(Float64, PIXELS, PIXELS)
    back_los_latitude_weight_map = zeros(Float64, PIXELS, PIXELS)
    surface_map = zeros(Float64, PIXELS, PIXELS)
    radial_map = zeros(Float64, PIXELS, PIXELS)
    front_radial_map = zeros(Float64, PIXELS, PIXELS)
    back_radial_map = zeros(Float64, PIXELS, PIXELS)

    function rasterize(a, b, c, theta_center, mass_fraction)
        pa = [dot(a, screen_x), dot(a, screen_y)]
        pb = [dot(b, screen_x), dot(b, screen_y)]
        pc = [dot(c, screen_x), dot(c, screen_y)]
        to_pixel(p) = (
            (p[1] / extent + 1) * (PIXELS - 1) / 2 + 1,
            (1 - p[2] / extent) * (PIXELS - 1) / 2 + 1,
        )
        ua, ub, uc = to_pixel(pa), to_pixel(pb), to_pixel(pc)
        denominator = (ub[2] - uc[2]) * (ua[1] - uc[1]) + (uc[1] - ub[1]) * (ua[2] - uc[2])
        abs(denominator) < eps() && return

        normal = triangle_normal(a, b, c)
        centroid = (a + b + c) / 3
        rhat = centroid / norm(centroid)
        dot(normal, rhat) < 0 && (normal = -normal)
        sigma_surface = (
            mass_fraction * MSUN_G * mass_per_sr(theta_center) *
            abs(dot(rhat, normal)) / norm(centroid)^2
        )
        # This is the column that satisfies dM/dOmega = Sigma_radial * r^2,
        # matching m0 = sigma_total * R_physical_cm^2 in calc1,2withoutL.py.
        sigma_radial = sigma_surface / max(abs(dot(rhat, normal)), 1e-8)
        sigma_los = sigma_surface / max(abs(dot(normal, los)), 1e-8)
        observer_facing = dot(normal, los) > 0
        absolute_latitude_deg = abs(90.0 - rad2deg(theta_center))

        xmin = max(1, floor(Int, min(ua[1], ub[1], uc[1])))
        xmax = min(PIXELS, ceil(Int, max(ua[1], ub[1], uc[1])))
        ymin = max(1, floor(Int, min(ua[2], ub[2], uc[2])))
        ymax = min(PIXELS, ceil(Int, max(ua[2], ub[2], uc[2])))
        for y in ymin:ymax, x in xmin:xmax
            w1 = ((ub[2] - uc[2]) * (x - uc[1]) + (uc[1] - ub[1]) * (y - uc[2])) / denominator
            w2 = ((uc[2] - ua[2]) * (x - uc[1]) + (ua[1] - uc[1]) * (y - uc[2])) / denominator
            w3 = 1 - w1 - w2
            if w1 >= -1e-10 && w2 >= -1e-10 && w3 >= -1e-10
                los_map[y, x] += sigma_los
                surface_map[y, x] += sigma_surface
                radial_map[y, x] += sigma_radial
                if observer_facing
                    front_los_map[y, x] += sigma_los
                    front_radial_map[y, x] += sigma_radial
                    front_los_latitude_weight_map[y, x] += sigma_los * absolute_latitude_deg
                else
                    back_los_map[y, x] += sigma_los
                    back_radial_map[y, x] += sigma_radial
                    back_los_latitude_weight_map[y, x] += sigma_los * absolute_latitude_deg
                end
            end
        end
    end

    for layer in 1:layer_count
        offset = ((layer - 0.5) / layer_count - 0.5) * duration_years
        layer_age = age_years - offset
        mass_fraction = 1.0 / layer_count
        vertex(theta, phi) = radius(theta, layer_age) .* [
            sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta)
        ]
        for i in 1:length(theta_grid)-1, j in 1:length(phi_grid)-1
            a = vertex(theta_grid[i], phi_grid[j])
            b = vertex(theta_grid[i + 1], phi_grid[j])
            c = vertex(theta_grid[i + 1], phi_grid[j + 1])
            d = vertex(theta_grid[i], phi_grid[j + 1])
            theta_center = (theta_grid[i] + theta_grid[i + 1]) / 2
            rasterize(a, b, c, theta_center, mass_fraction)
            rasterize(a, c, d, theta_center, mass_fraction)
        end
        layer % 10 == 0 && @printf("Completed layer %d/%d\n", layer, layer_count)
    end

    reference = readdlm(
        joinpath(source_dir, "output", "finite_duration_column_density_g_cm2.csv"),
        ',', Float64
    )
    maximum_absolute_error = maximum(abs.(los_map .- reference))
    reference_scale = maximum(abs.(reference))
    @printf("Reproduction maximum relative error: %.6e\n", maximum_absolute_error / reference_scale)

    apertures = [
        ("1", registered_aperture((0.19, 0.58, 0.25, 0.65))),
        ("2", registered_aperture((0.20, 0.33, 0.30, 0.44))),
    ]
    pixel_area = (2extent / (PIXELS - 1))^2
    rows = []
    for (region, polygon) in apertures
        selected_los = Float64[]
        selected_front_los = Float64[]
        selected_back_los = Float64[]
        selected_surface = Float64[]
        selected_radial = Float64[]
        selected_front_radial = Float64[]
        selected_back_radial = Float64[]
        selected_front_los_latitude_weight = Float64[]
        selected_back_los_latitude_weight = Float64[]
        for y0 in 0:PIXELS-1, x0 in 0:PIXELS-1
            if point_in_polygon(x0 + 0.5, y0 + 0.5, polygon)
                push!(selected_los, los_map[y0 + 1, x0 + 1])
                push!(selected_front_los, front_los_map[y0 + 1, x0 + 1])
                push!(selected_back_los, back_los_map[y0 + 1, x0 + 1])
                push!(selected_surface, surface_map[y0 + 1, x0 + 1])
                push!(selected_radial, radial_map[y0 + 1, x0 + 1])
                push!(selected_front_radial, front_radial_map[y0 + 1, x0 + 1])
                push!(selected_back_radial, back_radial_map[y0 + 1, x0 + 1])
                push!(selected_front_los_latitude_weight, front_los_latitude_weight_map[y0 + 1, x0 + 1])
                push!(selected_back_los_latitude_weight, back_los_latitude_weight_map[y0 + 1, x0 + 1])
            end
        end
        sum_los = sum(selected_los)
        sum_front_los = sum(selected_front_los)
        sum_back_los = sum(selected_back_los)
        sum_surface = sum(selected_surface)
        sum_radial = sum(selected_radial)
        sum_front_radial = sum(selected_front_radial)
        sum_back_radial = sum(selected_back_radial)
        surface_amplification = sum_los / sum_surface
        radial_amplification = sum_los / sum_radial
        aperture_mass_fraction = sum_los * pixel_area / MSUN_G
        push!(rows, (
            region,
            length(selected_los),
            count(>(0.0), selected_los) / length(selected_los),
            mean(selected_los),
            mean(selected_front_los),
            mean(selected_back_los),
            mean(selected_surface),
            mean(selected_radial),
            mean(selected_front_radial),
            mean(selected_back_radial),
            surface_amplification,
            1 / surface_amplification,
            radial_amplification,
            1 / radial_amplification,
            aperture_mass_fraction,
            1 / aperture_mass_fraction,
            sum_front_los / sum_los,
            sum_back_los / sum_los,
            sum(selected_front_los_latitude_weight) / sum_front_los,
            sum(selected_back_los_latitude_weight) / sum_back_los,
        ))
    end

    open(output_csv, "w") do io
        println(io, "region,pixels,coverage_fraction,mean_sigma_los_g_cm2,mean_front_sigma_los_g_cm2,mean_back_sigma_los_g_cm2,mean_summed_sigma_surface_g_cm2,mean_summed_sigma_radial_g_cm2,mean_front_sigma_radial_g_cm2,mean_back_sigma_radial_g_cm2,surface_los_amplification,surface_correction_multiplier,radial_mass_los_amplification,radial_mass_correction_multiplier,aperture_mass_fraction_of_1msun,total_mass_multiplier,front_los_fraction,back_los_fraction,front_los_weighted_abs_latitude_deg,back_los_weighted_abs_latitude_deg")
        for row in rows
            println(io, join(row, ','))
        end
    end
    println("Wrote $output_csv")
end

length(ARGS) >= 1 || error("Pass the homunculus-IR-smith source directory")
output_csv = length(ARGS) >= 2 ? ARGS[2] : joinpath(@__DIR__, "..", "los-correction-by-region.csv")
main(abspath(ARGS[1]), abspath(output_csv))
