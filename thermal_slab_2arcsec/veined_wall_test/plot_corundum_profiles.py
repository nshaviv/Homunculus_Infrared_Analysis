"""Reconstruct spatial predictions of the archived differential corundum fits."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
from matplotlib.patches import Polygon
import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from sample_model3 import HERE, setup
from fit_lobe_corundum import corundum_opacity, published_band_opacity
from fit_smith_24p5 import RECENT_MODELS
from fit_lobe_vein_redistribution import WARM_MASS_FRACTION, transfer_basis
from fit_two_phase_mcmc import JointModel, ShellEmulator
from homunculus_shell import AGE_IN, AGE_OUT, MSUN, YEAR, SmithShell, trace
from mcmc_exposed_wall import ExposedWallModel
from model_homunculus import GAS_TO_DUST, INCLINATION, INTENSITY_TO_JY_ARCSEC2, PA, PROFILES, aperture
from model_two_phase_shell import experiment
from plot_weighted_major_axis_18um import PROFILE_PA, APERTURES
from show_hot_torus_exposure import FOLDER, fit_prefix
from solve_slab import AU, C, DISTANCE_PC, planck
from test_veined_wall import INNER_DEPTH, MCMC, column_sequences, optical_curves
from torus_area_response import area_geometry
from train_major_axis_emulator import EDGES, FIT_BINS, PIXEL, geometry, profile_footprint, smith_10p3_footprint
from train_two_phase_emulator import DIMENSION


STEM = RECENT_MODELS/"corundum"/"lobe_corundum_spatial"
WAVES = np.array([10.3,24.5])
BEAMS = (.40,.61)


@njit
def slab_map(columns,warm_depth,cool_depth,warm_source,cool_source,multiplier):
    result = np.zeros((len(columns),len(warm_depth)))
    weights = np.ones((1,len(warm_depth)))
    for i in range(len(columns)):
        response = transfer_basis(columns[i:i+1],weights,warm_depth,cool_depth,multiplier)
        for w in range(len(warm_depth)):
            result[i,w] = response[0,0,w]*warm_source[w]+response[0,1,w]*cool_source[w]
    return result


def aperture_outlines(ax):
    s,c = np.sin(PROFILE_PA),np.cos(PROFILE_PA)
    for i,coords in enumerate(APERTURES,1):
        vertices = coords@np.array([[s,c],[c,-s]])
        ax.add_patch(Polygon(vertices,fill=False,edgecolor="white",linestyle="--",lw=1.1))
        x,y = vertices.mean(axis=0)
        ax.text(x,y+.6 if i==1 else y+1.45,f"Area {i}",color="white",fontsize=8,ha="center")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("optical_tables",type=Path)
    args = parser.parse_args()
    with np.load(MCMC/"shell_library.npz") as archive:
        model = ExposedWallModel(ShellEmulator(archive),"Olivine glass",False,.1,
                                 torus_transmit_covered=True,include_knot=False,
                                 fit_short_iso=True,torus_warm_max=700.)
    with np.load(FOLDER/f"{fit_prefix(.1)}_chain.npz") as archive:
        z = archive["map_z"][None,:]
    native = model.shell_parameters(z)
    params = dict(zip(model.names,model.to_physical(z)[0]))
    archive = json.loads(STEM.with_name("lobe_corundum_fit.json").read_text())
    calibration = json.loads((HERE/"lobe_vein_redistribution.json").read_text())["Reference dust"]
    nominal = json.loads((RECENT_MODELS/"nominal"/"smith_completed_lobes_torus_3.json").read_text())
    east,north,_,size = geometry()
    shell = SmithShell(PROFILES)
    radius = shell.radius/(DISTANCE_PC*AU)
    phase_mass = np.exp(native[0,:2])
    fraction = native[0,2]
    indices = np.searchsorted(model.wave,WAVES)
    np.testing.assert_array_equal(model.wave[indices],WAVES)
    old_flux,old_wall,old_torus,_,gas = JointModel.spectra(model,native,selected=indices,components=True)
    # The archived whole-nebula shell law uses the global filling fraction.
    # Measured aperture averages are never stamped into the map.
    dimensions = (*DIMENSION[:5],128,DIMENSION[-1])
    with redirect_stdout(StringIO()):
        run = experiment(shell,WAVES,dimensions,[fraction]*3,phase_mass,MCMC)
        maps,qa = run(native[0,3],native[0,4],sky_regions=[(east,north,fraction)])
    np.testing.assert_allclose(qa["weighted_escape_fraction"],1.,atol=.003)
    throughput = aperture(WAVES,east,north)*PIXEL**2
    inherited = maps[0]
    raw_wall_flux = (throughput*inherited).sum(axis=0)
    # Match the integrated baseline archive, while preserving the spatial
    # distribution of the directly traced equilibrium solution.
    inherited = inherited*old_wall[0,0]/raw_wall_flux
    scale = MSUN/((AGE_OUT-AGE_IN)*YEAR*shell.vmax*shell.radius*(1+GAS_TO_DUST))
    te,tn,weights,_ = area_geometry((native[0,8],))
    _,column = trace(te/radius,tn/radius,INCLINATION,PA,*shell.geometry,np.ones(1),np.zeros(1),
                   np.zeros((2,2,1,1)),np.array([0.,1.]),128,112,z_min=0.)
    ext = model.foreground_extinction(native,indices)[0]
    transmission = fraction*np.exp(-scale*column[:,None]*phase_mass[0]*ext)
    transmission += (1-fraction)*np.exp(-scale*column[:,None]*phase_mass[1]*ext)
    match,pos = cKDTree(np.column_stack((east,north))).query(np.column_stack((te,tn)))
    np.testing.assert_allclose(match,0.,atol=1e-12)
    torus = np.zeros_like(inherited)
    torus[pos] = transmission*(weights[0]/PIXEL**2)[:,None]
    torus *= old_torus[0,0]/np.sum(torus*throughput,axis=0)
    columns = column_sequences(east/radius,north/radius,*shell.geometry,360,np.array([0.]),1)[:,:2]*scale
    mass = archive["shell_gas_plus_dust_Msun"]
    optics = optical_curves(WAVES,HERE,params)
    reference = optics["Reference dust"]
    warm_depth = mass*WARM_MASS_FRACTION/INNER_DEPTH*reference
    cool_scale = mass*(1-WARM_MASS_FRACTION)/(1-INNER_DEPTH)

    def source(t):
        return planck(C*1e4/WAVES,t)*INTENSITY_TO_JY_ARCSEC2

    smooth = slab_map(columns,warm_depth,cool_scale*reference,source(calibration["warm_K"]),
                      source(calibration["cool_K"]),np.array([1.]))
    laboratory = corundum_opacity(WAVES,args.optical_tables,reference)
    # Published-band opacity needs its 19–22 μm normalization integral.
    grid = np.union1d(WAVES,np.linspace(18.,26.,801))
    ref_grid = optical_curves(grid,HERE,params)["Reference dust"]
    cor_grid = corundum_opacity(grid,args.optical_tables,ref_grid)
    measured = np.genfromtxt(HERE/"iso_22um_feature.csv",names=True,delimiter=",")
    published = published_band_opacity(grid,measured,cor_grid)[np.searchsorted(grid,WAVES)]
    map_data = {"baseline":inherited}
    for name,run in archive.items():
        if not isinstance(run,dict) or "gap_fraction" not in run:
            continue
        abundance = run["corundum_fraction_of_cool_dust"]
        opacity = published if name.startswith("published_shape") else laboratory
        mixture = (1-abundance)*reference+abundance*opacity
        cool_source = ((1-abundance)*reference*source(run["cool_K"])
                       +abundance*opacity*source(run["corundum_K"]))/mixture
        gap,column = run["gap_fraction"],run["gap_column_multiplier"]
        vein = (1-gap*column)/(1-gap)
        reshape = lambda multiplier:slab_map(columns,warm_depth,cool_scale*mixture,
                                              source(run["warm_K"]),cool_source,np.array([multiplier]))
        map_data[name] = inherited+gap*reshape(column)+(1-gap)*reshape(vein)-smooth

    footprints = (smith_10p3_footprint(),np.asarray(nominal["field_arcsec"]))
    completions = (tuple(map(tuple,nominal["short_completion"])),"mirror")
    rendered = {}
    stats = {}
    for name,wall in map_data.items():
        images,profiles = [],[]
        for i in range(2):
            inside,_ = profile_footprint(footprints[i],completions[i])
            raw = np.stack((wall[:,i]+torus[:,i],wall[:,i],torus[:,i])).reshape(3,size,size)
            sigma = BEAMS[i]/(np.sqrt(8*np.log(2))*PIXEL)
            psf = gaussian_filter(raw,(0,sigma,sigma),mode="constant")
            cols = (psf*inside.reshape(size,size)).sum(axis=1)
            bins = cols.reshape(3,len(EDGES)-1,-1).sum(axis=2)[:,FIT_BINS]*PIXEL**2
            np.testing.assert_allclose(bins[0],bins[1]+bins[2],atol=1e-9,rtol=1e-12)
            images.append(psf)
            profiles.append(bins)
        total = np.array(profiles)[:,0,:]
        rendered[name] = (images,np.array(profiles))
        stats[name] = dict(central_fraction=(total[:,8:10].sum(axis=1)/total.sum(axis=1)).tolist(),
                           negative_pixel_fraction=np.mean(wall+torus<0.,axis=0).tolist(),
                           negative_flux_fraction=(np.minimum(wall+torus,0.).sum(axis=0)/
                                                   np.maximum(wall+torus,0.).sum(axis=0)).tolist(),
                           sky_flux_with_gas_Jy=((wall+torus).T*throughput.T).sum(axis=1).tolist())
        stats[name]["sky_flux_with_gas_Jy"] = (
            np.asarray(stats[name]["sky_flux_with_gas_Jy"])+gas[0]).tolist()
    old_spectra = np.genfromtxt(STEM.with_name("lobe_corundum_fit.csv"),names=True,delimiter=",")
    for name in stats:
        target = np.interp(WAVES,old_spectra["wavelength_um"],old_spectra[name+"_Jy"])
        stats[name]["archived_flux_Jy"] = target.tolist()
        stats[name]["spatial_projection_fractional_spectral_difference"] = (
            np.asarray(stats[name]["sky_flux_with_gas_Jy"])/target-1.).tolist()
    payload = dict(wavelength_um=WAVES.tolist(),archived_parameters=params,
                   direct_baseline_wall_fractional_difference=(raw_wall_flux/old_wall[0,0]-1.).tolist(),
                   spectral_model_assigned_local_patch=False,cases=stats)
    STEM.with_suffix(".json").write_text(json.dumps(payload,indent=2)+"\n")
    print(json.dumps(payload,indent=2),flush=True)
    plot(nominal,rendered)


def plot(nominal,rendered):
    width = np.diff(EDGES)[FIT_BINS]
    x = ((EDGES[:-1]+EDGES[1:])/2)[FIT_BINS]
    edges = np.r_[x-width/2,x[-1]+width[-1]/2]
    rows = []
    fig,axes = plt.subplots(1,2,figsize=(9.6,4.),sharey=True,layout="constrained")
    for i,(ax,observed_key) in enumerate(zip(axes,("observed_10p3","observed_24p5"))):
        obs = np.array(nominal[observed_key])
        sl = slice(-len(x),None) if i==0 else slice(-2*len(x),-len(x))
        ax.stairs(100*obs/(obs.sum()*width),edges,baseline=None,color=".15",lw=1.2,label="Smith reconstruction")
        nominal_profile = np.asarray(nominal["comparisons"][-1]["flux"])[sl]
        for values,color,style,label in (
            (nominal_profile,".50","--","Nominal ±3″ fit"),
            (rendered["baseline"][1][i,0],"#78517f",":","Archived baseline"),
            (rendered["control"][1][i,0],"#a94c25","--","No-corundum control"),
            (rendered["corundum"][1][i,0],"#183d60","-","Laboratory corundum")):
            ax.plot(x,100*values/(values.sum()*width),style,color=color,lw=1.6,label=label)
        for name,(_,profiles) in rendered.items():
            for j,key in enumerate(("total","wall","torus")):
                total = profiles[i,0].sum()
                rows.extend(zip([WAVES[i]]*len(x),x,[name]*len(x),[key]*len(x),
                                profiles[i,j],100*profiles[i,j]/(total*width)))
        ax.axvspan(edges[0],-5.,color=".85",alpha=.35,zorder=0)
        ax.text(.21,.96,f"({chr(97+i)}) {WAVES[i]:g} μm",transform=ax.transAxes,va="top")
        ax.set(xlabel="Major-axis offset (arcsec; southeast positive)")
        ax.set_axisbelow(True)
        ax.grid(alpha=.18)
    axes[0].set_ylabel("In-window flux fraction (% arcsec⁻¹)")
    axes[1].legend(frameon=False,fontsize=8)
    for ext in (".png",".pdf"):
        fig.savefig(STEM.with_suffix(ext),dpi=220)
    import csv
    with STEM.with_suffix(".csv").open("w",newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("wavelength_um","x_arcsec","fit","component","Jy_per_bin","percent_per_arcsec"))
        writer.writerows(rows)
    plt.close(fig)

    images,_ = rendered["corundum"]
    fig,axes = plt.subplots(1,2,figsize=(9,3.8),layout="constrained",sharey=True)
    for i,ax in enumerate(axes):
        image = images[i][0]
        vmax = image.max()
        norm = AsinhNorm(linear_width=.025*vmax,vmin=min(0.,image.min()),vmax=vmax)
        color = ax.imshow(image,extent=(-12,12,-12,12),origin="lower",cmap="magma",norm=norm)
        aperture_outlines(ax)
        ax.set(xlim=(-10,10),ylim=(-6,6),xlabel="Major-axis offset (arcsec; SE positive)")
        ax.text(.04,.96,f"({chr(97+i)}) {WAVES[i]:g} μm",color="white",transform=ax.transAxes,va="top")
        fig.colorbar(color,ax=ax,label="Surface brightness (Jy arcsec⁻²)",shrink=.8)
    axes[0].set_ylabel("Minor-axis offset (arcsec)")
    for ext in (".png",".pdf"):
        fig.savefig(STEM.with_name(STEM.name+"_maps").with_suffix(ext),dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
