#!/usr/bin/env julia

"""Rasterise the front and rear crossings of the central-age Smith surface.

The output is geometry only.  Each native sky pixel stores the nearest
observer-facing crossing and the farthest rear-facing crossing, including
absolute latitude, radius, depth, and Sigma_LOS/Sigma_radial.  Python applies
the Area-1- or Area-2-normalised dust physics afterward.
"""

using DelimitedFiles
using LinearAlgebra
using Printf

const SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
const KM_TO_CM = 1.0e5
const PARSEC_CM = 3.0856775814913673e18
const ARCSEC_TO_RAD = pi / (180.0 * 3600.0)
const DISTANCE_CM = 2300.0 * PARSEC_CM
const CENTRAL_AGE_YR = 2000.0 - 1847.1
const INCLINATION_DEG = 41.0
const POSITION_ANGLE_DEG = 132.0

struct SampleCurve
    latitude_deg::Vector{Float64}
    value::Vector{Float64}
end

function read_curve(path::String)
    rows = readdlm(path, ',', String; skipstart=1)
    values = [
        (parse(Float64, strip(row[1])), parse(Float64, strip(row[2])))
        for row in eachrow(rows) if !isempty(strip(row[1]))
    ]
    SampleCurve(first.(values), last.(values))
end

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
    h00*y[i] + h10*h[i]*slope(i) + h01*y[i+1] + h11*h[i]*slope(i+1)
end

function velocity_at_theta(curve::SampleCurve, theta::Float64)
    latitude = abs(pi / 2 - theta)
    smooth_interpolate(deg2rad.(curve.latitude_deg), curve.value, latitude)
end

function outward_normal(a, b, c)
    n = cross(b-a, c-a)
    norm(n) <= eps() && return nothing
    n ./= norm(n)
    centroid = (a+b+c) ./ 3
    dot(n, centroid) < 0 && (n = -n)
    n
end

function main(output_dir, x0, x1, y0, y1, height, width)
    mkpath(output_dir)
    curve = read_curve(joinpath(@__DIR__, "homunculus-IR-smith", "v_vs_theta.csv"))
    inclination = deg2rad(INCLINATION_DEG)
    pa = deg2rad(POSITION_ANGLE_DEG)
    los = [sin(inclination), 0.0, cos(inclination)]
    cross_axis = [0.0, 1.0, 0.0]
    major_axis = normalize(cross(los, cross_axis))
    sky_x = -sin(pa).*major_axis + cos(pa).*cross_axis
    sky_y =  cos(pa).*major_axis + sin(pa).*cross_axis
    dx, dy = (x1-x0)/width, (y1-y0)/height

    front_depth = fill(-Inf, height, width)
    back_depth = fill(Inf, height, width)
    front_lat = fill(NaN, height, width)
    back_lat = fill(NaN, height, width)
    front_radius = fill(NaN, height, width)
    back_radius = fill(NaN, height, width)
    front_los_per_radial = fill(NaN, height, width)
    back_los_per_radial = fill(NaN, height, width)

    theta_grid = collect(range(0.0, pi; length=181))
    phi_grid = collect(range(0.0, 2pi; length=361))
    age_seconds = CENTRAL_AGE_YR * SECONDS_PER_YEAR
    radius(theta) = velocity_at_theta(curve, theta) * KM_TO_CM * age_seconds
    vertex(theta, phi) = radius(theta) .* [sin(theta)*cos(phi), sin(theta)*sin(phi), cos(theta)]
    to_pixel(p) = (
        0.5 + (dot(p, sky_x)/DISTANCE_CM/ARCSEC_TO_RAD - x0)/dx,
        0.5 + (dot(p, sky_y)/DISTANCE_CM/ARCSEC_TO_RAD - y0)/dy,
    )

    function rasterise(a, b, c, theta_center)
        normal = outward_normal(a,b,c)
        normal === nothing && return
        ua,ub,uc = to_pixel(a),to_pixel(b),to_pixel(c)
        denominator = (ub[2]-uc[2])*(ua[1]-uc[1]) + (uc[1]-ub[1])*(ua[2]-uc[2])
        abs(denominator) < 1e-12 && return
        xmin=max(1,floor(Int,min(ua[1],ub[1],uc[1]))); xmax=min(width,ceil(Int,max(ua[1],ub[1],uc[1])))
        ymin=max(1,floor(Int,min(ua[2],ub[2],uc[2]))); ymax=min(height,ceil(Int,max(ua[2],ub[2],uc[2])))
        (xmin>xmax || ymin>ymax) && return
        facing = dot(normal,los) > 0
        latitude = abs(90.0-rad2deg(theta_center))
        for row in ymin:ymax, col in xmin:xmax
            xx,yy=Float64(col),Float64(row)
            w1=((ub[2]-uc[2])*(xx-uc[1])+(uc[1]-ub[1])*(yy-uc[2]))/denominator
            w2=((uc[2]-ua[2])*(xx-uc[1])+(ua[1]-uc[1])*(yy-uc[2]))/denominator
            w3=1-w1-w2
            if w1>=-1e-10 && w2>=-1e-10 && w3>=-1e-10
                point=w1.*a+w2.*b+w3.*c
                depth=dot(point,los)
                radial_distance=norm(point)
                rhat=point/radial_distance
                factor=abs(dot(rhat,normal))/max(abs(dot(normal,los)),1e-8)
                if facing && depth>front_depth[row,col]
                    front_depth[row,col]=depth; front_lat[row,col]=latitude
                    front_radius[row,col]=radial_distance; front_los_per_radial[row,col]=factor
                elseif !facing && depth<back_depth[row,col]
                    back_depth[row,col]=depth; back_lat[row,col]=latitude
                    back_radius[row,col]=radial_distance; back_los_per_radial[row,col]=factor
                end
            end
        end
    end

    for i in 1:length(theta_grid)-1, j in 1:length(phi_grid)-1
        a=vertex(theta_grid[i],phi_grid[j]); b=vertex(theta_grid[i+1],phi_grid[j])
        c=vertex(theta_grid[i+1],phi_grid[j+1]); d=vertex(theta_grid[i],phi_grid[j+1])
        tc=(theta_grid[i]+theta_grid[i+1])/2
        rasterise(a,b,c,tc); rasterise(a,c,d,tc)
    end

    arrays = Dict(
        "front_depth_cm"=>front_depth, "back_depth_cm"=>back_depth,
        "front_abs_latitude_deg"=>front_lat, "back_abs_latitude_deg"=>back_lat,
        "front_radius_cm"=>front_radius, "back_radius_cm"=>back_radius,
        "front_los_per_radial"=>front_los_per_radial,
        "back_los_per_radial"=>back_los_per_radial,
    )
    for (name,array) in arrays
        writedlm(joinpath(output_dir,"$name.csv"),array,',')
    end
    front_count=count(isfinite,front_lat); back_count=count(isfinite,back_lat)
    open(joinpath(output_dir,"geometry_metadata.txt"),"w") do io
        println(io,"source = homunculus-IR-smith/v_vs_theta.csv")
        println(io,"surface = central-age two-crossing thin shell")
        println(io,"central_age_years = $CENTRAL_AGE_YR")
        println(io,"inclination_from_los_deg = $INCLINATION_DEG")
        println(io,"position_angle_deg = $POSITION_ANGLE_DEG")
        println(io,"front_pixels = $front_count")
        println(io,"back_pixels = $back_count")
    end
    @printf("Two-wall Smith geometry: front=%d pixels, back=%d pixels\n",front_count,back_count)
end

length(ARGS)==7 || error("Expected OUTPUT_DIR X0 X1 Y0 Y1 HEIGHT WIDTH")
main(abspath(ARGS[1]),parse(Float64,ARGS[2]),parse(Float64,ARGS[3]),parse(Float64,ARGS[4]),parse(Float64,ARGS[5]),parse(Int,ARGS[6]),parse(Int,ARGS[7]))
