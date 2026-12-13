"""Replace the 18 μm spatial likelihood with the Smith 24.5 μm map."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import argparse
import json
from multiprocessing import get_context

import numpy as np
from scipy.optimize import differential_evolution
from scipy.special import log_ndtr
import pymupdf
import matplotlib.pyplot as plt

from fit_compact_waist import HERE, STEM
from reconstruct_smith_10um_profile import SOURCE, EDGES, PA, above_threshold, segments, subpaths
from sample_model3 import AREA1_UPPER_LIMIT, INCLINATION, NAMES, forward, observed_10_profile, setup
from fit_exposed_wall import MIRAC
from torus_area_response import LOG_AREA, area_geometry


OUTPUT = HERE/"optimal_1_smith_24p5"
LEVELS = np.array([30,60,120,180,220,260,310,370,420,500,600,720,840,960,1100,1250,
                   1350,1450,1600,1750,1900,2050])
# Twenty nested groups reconstructed from the black strokes, excluding the
# five duplicate white strokes. Two of the caption's intermediate assignments
# cannot be identified unambiguously in the figure.
CUTS = (0,3,13,19,27,32,33,34,37,39,41,44,46,49,51,53,56,60,64,65,66)
GRID = np.unique(np.r_[np.linspace(*LOG_AREA[[0,-1]],65),LOG_AREA])
LONG_WAVE = 24.5
RECENT_MODELS = HERE.parents[1]/"two_recent_models"


def reconstruct(samples):
    with pymupdf.open(SOURCE) as pdf:
        page = pdf[1]
        paths = page.get_drawings()
        bounds = page.get_image_rects(37)[0]
    fragments = [part for i in range(274,306) for part in subpaths(paths[i])
                 if i>274 or len(part)>300]
    cross = segments(paths[311])
    star = np.array([cross[1,0,0],cross[0,0,1]])
    if cross[0,0,0] == cross[0,1,0]:
        star = np.array([cross[0,0,0],cross[1,0,1]])
    ticks = segments(paths[260])
    top = ticks[(ticks[:,0,0]==ticks[:,1,0]) & np.isclose(ticks[:,0,1],bounds.y0,atol=.001)
                & np.isclose(np.diff(ticks[:,:,1],axis=1)[:,0],2.838,atol=.003)]
    tick = np.median(np.diff(np.unique(top[:,0,0])))
    np.testing.assert_allclose(tick,21.14,atol=.03)
    scale = 2./tick
    x = bounds.x0+(np.arange(samples)+.5)*bounds.width/samples
    y = bounds.y0+(np.arange(samples)+.5)*bounds.height/samples
    peak = fragments[-1].mean(axis=(0,1))
    masks = np.array([above_threshold(np.concatenate(fragments[a:b]),x,y,peak)
                      for a,b in zip(CUTS,CUTS[1:])])
    violation = np.any(masks[1:] & ~masks[:-1],axis=0).mean()
    if violation > .001:
        raise ValueError(f"Non-nested 24.5 μm contours: {violation:.3%}")
    counts = np.sum(np.logical_and.accumulate(masks,axis=0),axis=0)
    east,north = -(x-star[0])*scale,-(y-star[1])*scale
    offset = east[None,:]*np.sin(PA)+north[:,None]*np.cos(PA)
    pixel_area = bounds.width*bounds.height*(scale/samples)**2
    areas = np.array([np.histogram(offset,EDGES,weights=(counts==i)*pixel_area)[0]
                      for i in range(len(masks)+1)])
    # Marginal range of monotonic brightness assignments anchored by the
    # four low and three highest contours. Include within-band uncertainty.
    levels = np.array([np.delete(LEVELS,pair) for pair in combinations(range(4,19),2)])
    lower = np.column_stack((np.zeros(len(levels)),levels))
    upper = np.column_stack((levels,levels[:,-1]))
    middle = np.sqrt(lower*upper)
    upper[:,0] = 0.
    flux = middle@areas
    low_flux,high_flux = lower@areas,upper@areas
    representative = np.median(flux,axis=0)
    bracket = np.array([np.min(low_flux,axis=0),np.max(high_flux,axis=0)])
    field = ((-(bounds.x1-star[0])*scale,-(bounds.x0-star[0])*scale),
             (-(bounds.y1-star[1])*scale,-(bounds.y0-star[1])*scale))
    return representative,bracket,areas[0]*LEVELS[0],field,float(violation),flux


def wall_transfer(job):
    wall,profile,areas,transfer_options = job
    task = (wall,128,True,None,True)
    base = forward(task,long_profile=profile,**transfer_options)
    screen = forward(task,screen_areas=areas,long_profile=profile,**transfer_options)
    return base,screen


def plot_spectra(model,wide,narrow,output,*,posterior=None):
    n_whole,n1,n2 = map(len,model.data)
    n = len(model.profile_centers)
    profiles = (narrow["flux"],narrow["wall"],narrow["torus"])
    if wide is not None:
        profiles = (wide["flux"],*profiles)
    spectra = np.asarray(profiles)[:,:-2*n]
    wave = (model.wave[model.indices[0]],MIRAC[:,0],model.observations[3][:,0])
    bounds = (0,n_whole,n_whole+n1+1,n_whole+n1+1+n2)
    labels = (narrow["label"],"Lobe wall","Torus")
    colors = ("#183d60","#8b547b","#b65620")
    styles = ("-",":",":")
    if wide is not None:
        labels = ("Free-size refit",*labels)
        colors = (".52",*colors)
        styles = ("--",*styles)
    fig,axes = plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for i,(ax,w) in enumerate(zip(axes,wave)):
        scale = 1000. if i==0 else 1.
        if posterior is not None:
            lo,hi = posterior[:,bounds[i]:bounds[i+1]]/scale
            ax.fill_between(w,lo,hi,color="#183d60",alpha=.18,lw=0,label="Central 68% posterior")
        for j,(label,color,style) in enumerate(zip(labels,colors,styles)):
            if i and j>=len(labels)-2:
                continue
            f = spectra[j,bounds[i]:bounds[i+1]]/scale
            ax.plot(w,np.where(f>0.,f,np.nan),style,color=color,lw=1.5,label=label)
        obs = model.data[i]/scale
        sigma = model.sigma[i]
        ax.errorbar(w[1:] if i==1 else w,obs,yerr=[-obs*np.expm1(-sigma),obs*np.expm1(sigma)],
                    fmt="o",ms=3,color=".15",lw=.8,label="Observations")
        if i==1:
            ax.scatter(*AREA1_UPPER_LIMIT,marker="v",s=24,color=".15")
        ax.text(.97 if i==0 else .03,.97,("(a) Whole nebula","(b) Smith Area 1","(c) Smith Area 2")[i],
                transform=ax.transAxes,va="top",ha="right" if i==0 else "left")
        ax.set(xscale="log",yscale="log",xlabel="Wavelength (μm)",
               ylabel="Flux density (kJy)" if i==0 else "Mean intensity (Jy arcsec⁻²)")
        ax.set_axisbelow(True)
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False,fontsize=8,loc="lower left")
    target = output.with_name(output.name+"_spectra")
    for ext in (".pdf",".png"):
        fig.savefig(target.with_suffix(ext),dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--torus-semimajor",type=float,help="Fix the projected equatorial half-width in arcsec")
    parser.add_argument("--interpolate-contours",action="store_true",help="Interpolate the two contour maps in 2D")
    parser.add_argument("--complete-lobes",action="store_true",help="Complete the clipped profiles and use smooth wall regions")
    args = parser.parse_args()
    semimajor = args.torus_semimajor
    fit_grid = GRID
    args.interpolate_contours |= args.complete_lobes
    free_output = RECENT_MODELS/"nominal"/"smith_completed_lobes" if args.complete_lobes else (
        OUTPUT.with_name("optimal_1_smith_2d") if args.interpolate_contours else OUTPUT)
    output = free_output
    if semimajor is not None:
        area = np.pi*np.cos(INCLINATION)*semimajor**2
        if semimajor <= 0 or not np.exp(LOG_AREA[0]) <= area <= np.exp(LOG_AREA[-1]):
            parser.error("Projected torus area must be in [1,55] arcsec²")
        fit_grid = np.array([np.log(area)])
        output = free_output.with_name(f"{free_output.name}_torus_{semimajor:g}".replace(".","p"))
    short_observed = None
    short_fwhm = None
    if args.interpolate_contours:
        from interpolate_smith_isophotes import interpolate_profile
        long = interpolate_profile(24.5,complete=args.complete_lobes)
        short_observed = interpolate_profile(10.3,complete=args.complete_lobes)
        obs24,bracket,below,field,nesting,alternatives = (
            long[k] for k in ("flux","bracket","below","field","nesting","alternatives"))
        coarse = interpolate_profile(24.5,442,complete=args.complete_lobes)["flux"]
        np.testing.assert_allclose(interpolate_profile(10.3,442,complete=args.complete_lobes)["flux"],short_observed["flux"],
                                   rtol=.02,atol=.25)
        short_fwhm = .40
    else:
        obs24,bracket,below,field,nesting,alternatives = reconstruct(884)
        coarse = reconstruct(442)[0]
    np.testing.assert_allclose(coarse,obs24,rtol=.02)
    assert np.all(obs24>0.)
    profile = (LONG_WAVE,field,.61)
    transfer_options = dict(short_fwhm=short_fwhm,smooth_regions=args.complete_lobes,
                            short_completion=short_observed["color_field"] if args.complete_lobes else None)
    print(f"24.5 μm: nesting exceptions {nesting:.3%}, figure in-window {obs24.sum()/1000:.2f} kJy",
          flush=True)
    model,reference,*_ = setup()
    n = len(model.profile_centers)
    n_whole = len(model.data[0])
    obs = np.log(np.r_[model.data[0],1.,model.data[1],model.data[2]])
    sig = np.r_[model.sigma[0],1.,model.sigma[1]/np.sqrt(2),model.sigma[2]/np.sqrt(2)]
    use10,obs10,cov10 = observed_10_profile(model)
    metadata = json.loads(STEM.with_suffix(".json").read_text())
    old_rms = np.asarray(metadata["holdout_log_rms"])[-n:][use10]
    x = model.profile_centers
    cov24 = model.profile_sigma**2*np.exp(-.5*((x[:,None]-x)/model.shape_correlation_arcsec)**2)
    bracket_error = .5*np.log((bracket[1]+below)/bracket[0])
    long_cov = cov24+np.diag(bracket_error**2)
    if args.complete_lobes:
        fill_error = long["completion_sigma"]*long["added"]/obs24
        long_cov += np.outer(fill_error,fill_error)
    white24 = np.linalg.solve(np.linalg.cholesky(long_cov),np.eye(n))
    if short_observed is not None:
        lower10,upper10 = short_observed["bracket"]
        use10 = lower10>0.
        obs10 = np.log(short_observed["flux"][use10])
        error10 = .5*np.log((upper10[use10]+short_observed["below"][use10])/lower10[use10])
        cov10 = cov24[np.ix_(use10,use10)]+np.diag(error10**2)
        if args.complete_lobes:
            fill_error = short_observed["completion_sigma"]*short_observed["added"][use10]/short_observed["flux"][use10]
            cov10 += np.outer(fill_error,fill_error)
    else:
        cov10 = cov10+np.diag(old_rms**2)
    white10 = np.linalg.solve(np.linalg.cholesky(cov10),np.eye(use10.sum()))
    chosen_waves = np.r_[model.indices[0],np.searchsorted(model.wave,[LONG_WAVE,10.3])]
    source = model.shell_parameters(reference)
    limit = AREA1_UPPER_LIMIT[1]

    def components(base,screen,params,exact=False):
        params = np.atleast_2d(params)
        settings = np.repeat(source,len(params),axis=0)
        settings[:,[7,8,9,len(NAMES)]] = params[:,:4]
        brightness = sum(model.torus_layers(settings,chosen_waves,visible=params[:,4]))
        if not exact and len(fit_grid)>1:
            slot = np.searchsorted(fit_grid,params[:,1]).clip(1,len(fit_grid)-1)-1
            frac = ((params[:,1]-fit_grid[slot])/(fit_grid[slot+1]-fit_grid[slot]))[:,None]
            screen = screen[slot]+frac*(screen[slot+1]-screen[slot])
        equiv = np.column_stack((brightness[:,:n_whole],np.repeat(brightness[:,-2:],n,axis=1)))
        bright = equiv*screen
        torus = np.zeros((len(params),len(obs)+2*n))
        torus[:,:n_whole] = bright[:,:n_whole]
        torus[:,-2*n:] = bright[:,n_whole:]
        wall = np.exp(base[:len(obs)+2*n])
        return wall+torus,wall,torus

    def shape(pred,observed,white):
        unit = white.sum(axis=1)
        r = (pred-observed)@white.T
        return np.sum((r-((r@unit)/(unit@unit))[:,None]*unit)**2,axis=1)

    def scores(flux):
        log_flux = np.log(flux)
        residual = (log_flux[:,:len(obs)]-obs)/sig
        residual[:,n_whole] = 0.
        spec = np.sum(residual**2,axis=1)-2*log_ndtr((limit-flux[:,n_whole])/(limit/3.))
        return np.column_stack((spec,shape(log_flux[:,-2*n:-n],np.log(obs24),white24),
                                shape(log_flux[:,-n:][:,use10],obs10,white10)))

    low,high = np.asarray(metadata["prior_bounds"])
    if semimajor is not None:
        low[9] = high[9] = fit_grid[0]
    with np.load(STEM.with_suffix(".npz")) as archive:
        best = archive["check_points"][0]
        chain = archive["chains"].reshape(-1,len(best))
    rng = np.random.default_rng(245)
    walls = np.vstack((best[:8],chain[rng.choice(len(chain),24,replace=False),:8]))
    if args.complete_lobes:
        prior = json.loads(OUTPUT.with_name("optimal_1_smith_2d_torus_3").with_suffix(".json").read_text())
        walls = np.vstack((walls,np.asarray(prior["comparisons"][-1]["point"])[:8]))
    if semimajor is not None:
        previous_output = free_output if free_output.with_suffix(".json").exists() else OUTPUT
        with previous_output.with_suffix(".json").open() as file:
            previous = json.load(file)
        walls = np.vstack((walls,np.array(previous["comparisons"][-1]["point"])[:8]))
    area_geometry(tuple(fit_grid),False,profile,short_fwhm,transfer_options["short_completion"])
    history = []

    def optimize(pool,candidates):
        jobs = [(w,profile,tuple(fit_grid),transfer_options) for w in candidates]
        for wall,(base,screen) in zip(candidates,pool.map(wall_transfer,jobs)):
            def objective(p):
                settings = p.T
                value = scores(components(base,screen,settings)[0]).sum(axis=1)
                return np.where(settings[:,2]>settings[:,3],value,1e8)

            fit = differential_evolution(objective,list(zip(low[8:],high[8:])),seed=245,
                                          vectorized=True,updating="deferred",polish=False,
                                          maxiter=180,tol=1e-6)
            history.append((float(fit.fun),wall,fit.x,base,screen))
        print(f"{len(history)} directly solved walls; best joint score {min(r[0] for r in history):.3f}",flush=True)

    with ProcessPoolExecutor(max_workers=7,mp_context=get_context("fork")) as pool:
        optimize(pool,walls)
        for scale in (.07,.035):
            wall = min(history,key=lambda r:r[0])[1]
            offsets = np.diag((high[:8]-low[:8])*scale)
            candidates = np.unique(np.clip(wall+np.r_[offsets,-offsets],low[:8],high[:8]),axis=0)
            optimize(pool,candidates[np.any(candidates!=wall,axis=1)])
    original_base = history[0][3]
    conditional = history[0]
    winner = min(history,key=lambda r:r[0])

    def direct(wall,base,params):
        screen = forward((wall,128,True,None,True),screen_areas=(params[1],),long_profile=profile,
                         **transfer_options)
        return components(base,screen,params,exact=True)

    predictions = [direct(best[:8],original_base,best[8:]),
                   direct(conditional[1],conditional[3],conditional[2]),
                   direct(winner[1],winner[3],winner[2])]
    labels = ("Reference parameters, revised wall" if args.complete_lobes else "Optimal 1 prediction",
              "24.5 μm fit, fixed wall",
              "24.5 μm joint refit" if semimajor is None else f"Refit with ±{semimajor:g}″ torus")
    comparisons = []
    for name,(flux,wall,torus),point in zip(labels,predictions,
                                           (best,np.r_[conditional[1],conditional[2]],np.r_[winner[1],winner[2]])):
        comparison = dict(label=name,point=point.tolist(),scores=scores(flux)[0].tolist(),
                          central_fraction=float(flux[0,-n-10:-n-8].sum()/flux[0,-2*n:-n].sum()),
                          flux=flux[0].tolist(),wall=wall.tolist(),torus=torus[0].tolist())
        comparisons.append(comparison)
        print(name,comparison["scores"],flush=True)
    result = dict(reference="Optimal 1",session=metadata["session"],comparisons=comparisons,
                  forced_torus_semimajor_arcsec=semimajor,
                  contours_interpolated_2d=args.interpolate_contours,
                  observed_24p5=obs24.tolist(),observed_bracket=bracket.tolist(),field_arcsec=field,
                  observed_central_fraction=float(obs24[8:10].sum()/obs24.sum()),
                  calibration_central_fraction_range=np.percentile(
                      alternatives[:,8:10].sum(axis=1)/alternatives.sum(axis=1),[0,100]).tolist(),
                  original_three_scores=metadata["direct_map_scores"],evaluated_walls=len(history))
    if short_observed is not None:
        result.update(observed_10p3=short_observed["flux"].tolist(),
                      observed_10p3_bracket=short_observed["bracket"].tolist())
        if args.complete_lobes:
            result.update(smooth_regions=True,short_completion=short_observed["color_field"],
                          added_10p3=short_observed["added"].tolist(),mirrored_24p5=long["added"].tolist(),
                          completion_log_sigma=[short_observed["completion_sigma"],long["completion_sigma"]],
                          proxy_log_calibration=short_observed["proxy_calibration"])
        from summarize_free_mass_energies import ring_closure_moments,summarize
        weights,moments,_ = ring_closure_moments(args.complete_lobes)
        point = np.asarray(comparisons[-1]["point"])[None]
        masses = np.exp(point[:,7:10])
        energy = summarize(*masses.T,np.exp(point[:,5:7]),weights,moments)
        result["best_point_budget"] = {key:{k:v[1] for k,v in val.items()} if isinstance(val,dict)
                                       else val[1] if isinstance(val,list) else val
                                       for key,val in energy.items()}
    output.with_suffix(".json").write_text(json.dumps(result,indent=2)+"\n")
    if args.interpolate_contours:
        # The manuscript renderer produces the definitive figures from the saved fit.
        return
    if semimajor is not None:
        plot_spectra(model,previous["comparisons"][-1],comparisons[-1],output)

    fig,axes = plt.subplots(1,2,figsize=(9.7,4.),layout="constrained",sharey=True)
    profile10 = (short_observed["flux"] if short_observed is not None else
                 np.genfromtxt(HERE/"smith_10p3_major_axis.csv",delimiter=",",names=True)["figure_flux_Jy_per_bin"])
    for i,(ax,observed,wave) in enumerate(zip(axes,(obs24,profile10),(24.5,10.3))):
        section = slice(len(obs)+i*n,len(obs)+(i+1)*n)
        widest = 100*observed/.8/observed.sum()
        if i==0 or short_observed is not None:
            lo,hi = bracket if i==0 else short_observed["bracket"]
            ax.fill_between(x,100*lo/.8/(hi.sum()-hi+lo),100*hi/.8/(lo.sum()-lo+hi),
                            color=".5",alpha=.17,step="mid",label="Contour bracket")
        ax.stairs(widest,EDGES,baseline=None,color=".15",label="Smith reconstruction",lw=1.3)
        for k,(name,(flux,wall,torus)) in enumerate(zip(labels,predictions)):
            if k==1 or (k==0 and args.interpolate_contours):
                continue
            norm = 100./(.8*flux[0,section].sum())
            ax.plot(x,flux[0,section]*norm,"--" if k==0 else "-",lw=1.5,
                    color=".5" if k==0 else "#183d60",label=name)
            if k==2:
                ax.plot(x,wall[section]*norm,":",color="#8b547b",label="Refit lobe wall")
                ax.plot(x,torus[0,section]*norm,":",color="#b65620",label="Refit torus")
        ax.text(.03,.96,f"({chr(97+i)}) {wave:g} μm",transform=ax.transAxes,va="top")
        ax.set(xlabel="Major-axis offset (arcsec; southeast positive)",ylim=(0,None))
        ax.set_axisbelow(True)
        ax.grid(alpha=.18)
    axes[0].set_ylabel("In-window flux fraction (% arcsec⁻¹)")
    axes[1].legend(frameon=False,fontsize=8,loc="upper right")
    for ext in (".png",".pdf"):
        fig.savefig(output.with_suffix(ext),dpi=220)


if __name__ == "__main__":
    main()
