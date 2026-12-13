"""Build the manuscript figures and parameter table from the interpolated-profile fits."""

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import AsinhNorm
import numpy as np
from scipy.ndimage import gaussian_filter


HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"veined_wall_test"))
from fit_smith_24p5 import EDGES, RECENT_MODELS, plot_spectra
from sample_model3 import NAMES, forward, setup
from train_major_axis_emulator import EDGES as FULL_EDGES, FIT_BINS, PIXEL, profile_footprint, smith_10p3_footprint


NOMINAL = RECENT_MODELS/"nominal"
STEM = NOMINAL/"smith_interpolated_fit"
FREE = NOMINAL/"smith_completed_lobes.json"
FIXED = NOMINAL/"smith_completed_lobes_torus_3.json"
WAVES = (10.3,24.5)
SEEING = (.40,.61)
COLORS = ("#183d60","#8b547b","#b65620")
LABELS = ("Joint model","Lobe wall","Torus")


def save(fig,suffix):
    for kind in (".pdf",".png"):
        fig.savefig(STEM.with_name(STEM.name+suffix).with_suffix(kind),dpi=220)
    plt.close(fig)


def render_profiles(model,data,best,*,output=None,posterior=None):
    n = len(model.profile_centers)
    width = np.diff(EDGES)
    x = model.profile_centers
    fig,axes = plt.subplots(1,2,figsize=(9.5,4),sharey=True,layout="constrained")
    for i,(ax,wave,key) in enumerate(zip(axes,WAVES,("10p3","24p5"))):
        observed = np.asarray(data[f"observed_{key}"])
        lo,hi = np.asarray(data[f"observed_{key}_bracket"] if i==0 else data["observed_bracket"])
        filled = np.asarray(data["added_10p3"] if i==0 else data["mirrored_24p5"])
        sigma = data["completion_log_sigma"][i]
        lo = np.maximum(0.,lo+np.expm1(-sigma)*filled)
        hi = hi+np.expm1(sigma)*filled
        # Transfer output stores the long profile before the short profile.
        sl = slice(-n,None) if i==0 else slice(-2*n,-n)
        curves = np.array([best[p][sl] for p in ("flux","wall","torus")])
        normalization = curves[0].sum()*width
        ax.axvspan(EDGES[0],-5.,facecolor="none",edgecolor=".65",hatch="///",lw=0,
                   label="Completed strips",zorder=0)
        ax.fill_between(x,100*lo/(width*(hi.sum()-hi+lo)),100*hi/(width*(lo.sum()-lo+hi)),
                        step="mid",color=".5",alpha=.17,lw=0,label="Reconstruction bracket")
        ax.stairs(100*observed/(observed.sum()*width),EDGES,baseline=None,color=".15",
                  lw=1.35,label="Smith isophotes")
        if posterior is not None:
            ax.fill_between(x,*posterior[:,sl],color=COLORS[0],alpha=.18,lw=0,
                            label="Central 68% posterior")
        for j,y in enumerate(curves):
            ax.plot(x,100*y/normalization,"-" if j==0 else ":",lw=1.65,color=COLORS[j],label=LABELS[j])
        ax.text(.21,.96,f"({chr(97+i)}) {wave:g} μm",transform=ax.transAxes,va="top")
        ax.set(xlabel="Major-axis offset (arcsec; southeast positive)",ylim=(0,None))
        ax.set_axisbelow(True)
        ax.grid(alpha=.17)
    axes[0].set_ylabel("In-window flux fraction (% arcsec⁻¹)")
    axes[1].legend(frameon=False,loc="upper right",fontsize=8)
    if output is None:
        save(fig,"_profiles")
    else:
        for ext in (".pdf",".png"):
            fig.savefig(output.with_suffix(ext),dpi=220)
        plt.close(fig)


def render_maps(model,reference,data,best):
    point = np.asarray(best["point"])
    field = tuple(map(tuple,data["field_arcsec"]))
    color_field = tuple(map(tuple,data["short_completion"]))
    profile = (24.5,field,SEEING[1])
    task = (point[:8],128,True,None,True)
    wall,response = forward(task,long_profile=profile,short_fwhm=SEEING[0],map_torus_log_area=point[9],
                            smooth_regions=True,short_completion=color_field)
    shell = model.shell_parameters(reference).copy()
    shell[0,[7,8,9,len(NAMES)]] = point[8:12]
    index = np.searchsorted(model.wave,WAVES)
    brightness = sum(model.torus_layers(shell,index,visible=point[12]))[0]
    torus = response*brightness[:,None]
    images = []
    for i,(foot,completion) in enumerate(((smith_10p3_footprint(),color_field),(np.asarray(field),"mirror"))):
        inside,size = profile_footprint(foot,completion)
        raw = np.stack((wall[i]+torus[i],wall[i],torus[i])).reshape(3,size,size)
        sigma = SEEING[i]/(np.sqrt(8*np.log(2))*PIXEL)
        image = gaussian_filter(raw,sigma=(0,sigma,sigma),mode="constant")
        image_bins = (image*inside.reshape(size,size)).sum(axis=1).reshape(
            3,len(FULL_EDGES)-1,-1).sum(axis=2)*PIXEL**2
        n = len(model.profile_centers)
        sl = slice(-n,None) if i==0 else slice(-2*n,-n)
        expected = np.asarray([best[k][sl] for k in ("flux","wall","torus")])
        np.testing.assert_allclose(image_bins[:,FIT_BINS],expected,rtol=1e-9,atol=1e-8)
        images.append(image)
    fig,axes = plt.subplots(2,3,figsize=(10,7),layout="constrained",sharex=True,sharey=True)
    for i,(row,image) in enumerate(zip(axes,images)):
        vmax = np.nanmax(image[0])
        norm = AsinhNorm(linear_width=.025*vmax,vmin=0.,vmax=vmax)
        for j,ax in enumerate(row):
            raster = ax.imshow(image[j],extent=(-12,12,-12,12),origin="lower",cmap="magma",norm=norm)
            ax.set(xlim=(-10,10),ylim=(-7,7))
            ax.text(.035,.97,f"({chr(97+3*i+j)}) {WAVES[i]:g} μm · {LABELS[j]}",
                    ha="left",va="top",transform=ax.transAxes,fontsize=9,
                    bbox=dict(facecolor="white",edgecolor="none",alpha=.88,pad=1.5))
        row[0].set_ylabel("Minor-axis offset (arcsec)")
        ticks = [tick for tick in (0,100,300,1000,3000,10000) if tick<vmax]
        fig.colorbar(raster,ax=row,label="Surface brightness (Jy arcsec⁻²)",ticks=ticks,shrink=.85)
    fig.supxlabel("Major-axis offset (arcsec; southeast positive)")
    save(fig,"_maps")


def write_values(data,free,best):
    budget = data["best_point_budget"]
    mass = budget["mass_Msun_16_50_84"]
    energy = budget["energy_erg_16_50_84"]
    width = int(FIT_BINS.sum())
    flux,torus = (np.array(best[p]) for p in ("flux","torus"))
    point = best["point"]
    previous = free["comparisons"][-1]
    values = {
        "FitLobeMass":f"{mass['lobes']:.1f}", "FitTorusMass":f"{mass['torus']:.1f}",
        "FitTotalMass":f"{mass['total']:.1f}", "FitMassRatio":f"{mass['torus']/mass['lobes']:.0f}",
        "FitLobeEnergy":f"{energy['lobes']/1e49:.2f}", "FitTorusEnergy":f"{energy['torus_ring']/1e49:.2f}",
        "FitTotalEnergy":f"{energy['combined_ring']/1e49:.2f}",
        "FitDiskEnergy":f"{energy['combined_uniform_disk']/1e49:.2f}",
        "FitWarm":f"{point[10]:.0f}", "FitRidge":f"{point[11]:.0f}", "FitVisible":f"{100*point[12]:.0f}",
        "FitPenetration":f"{point[1]:.2f}", "FitScore":f"{sum(best['scores']):.1f}",
        "FitTorusShort":f"{100*torus[-width:].sum()/flux[-width:].sum():.0f}",
        "FitTorusLong":f"{100*torus[-2*width:-width].sum()/flux[-2*width:-width].sum():.0f}",
        "FitCoreLong":f"{100*best['central_fraction']:.1f}",
        "ObsCoreLong":f"{100*data['observed_central_fraction']:.1f}",
        "FreeCoreLong":f"{100*previous['central_fraction']:.1f}",
        "FreeTorusArea":f"{np.exp(previous['point'][9]):.1f}", "FreeScore":f"{sum(previous['scores']):.1f}",
    }
    (NOMINAL/"homunculus_fixed_torus_values.tex").write_text(
        "".join(f"\\newcommand{{\\{key}}}{{{value}}}\n" for key,value in values.items()))


def main():
    data = json.loads(FIXED.read_text())
    free = json.loads(FREE.read_text())
    best = data["comparisons"][-1]
    model,reference,*_ = setup()
    plot_spectra(model,None,dict(best,label="Joint model"),STEM)
    render_profiles(model,data,best)
    render_maps(model,reference,data,best)
    write_values(data,free,best)


if __name__ == "__main__":
    main()
