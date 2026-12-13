"""Extract a major-axis profile from Smith et al. (2003), Figure 1(c)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pymupdf


HERE = Path(__file__).resolve().parent
SOURCE = (HERE.parent/"Homunculus_Infrared_Analysis-alona-paper-2026-11-25"
          /"Infrared-three-colors-from-Smith"/"Smith-Homonculus-mass-2003.pdf")
OUTPUT = HERE/"veined_wall_test"/"smith_10p3_major_axis"
LEVELS = np.array([65,100,150,220,300,390,500,620,850,1150,1500,1900,2400,2700,3000,4500,7000])
PA = np.deg2rad(132.)
EDGES = np.linspace(-7.2,7.2,19)


def segments(drawing):
    return np.array([[(p.x,p.y) for p in item[1:3]]
                     for item in drawing["items"] if item[0]=="l"])


def subpaths(drawing):
    line = segments(drawing)
    breaks = np.flatnonzero(np.any(line[:-1,1] != line[1:,0],axis=1))+1
    return np.split(line,breaks)


def contours(page):
    paths = page.get_drawings()
    # Stroke groups follow the published intensity order. A level can
    # contain disjoint islands and can span multiple PDF strokes.
    groups = [range(114,117),(117,118),(119,120),(121,),(122,),(123,),(124,125)]
    rings = [np.concatenate([segments(paths[i]) for i in group]) for group in groups]
    a,b,c,d = (subpaths(paths[i]) for i in (127,131,132,133))
    assert [[len(x) for x in group] for group in (a,b,c,d)] == [
        [25,30,25,318],[86,12,78],[60,18,53],[20,21,16,45,32]]
    rings.extend((np.concatenate([segments(paths[126]),*a[:3]]),a[3],segments(paths[128]),
                  segments(paths[129]),np.concatenate([segments(paths[130]),b[0]]),
                  np.concatenate([*b[1:],c[0]]),np.concatenate([*c[1:],*d[:2]]),
                  np.concatenate(d[2:4]),d[4],segments(paths[134])))
    assert len(rings) == len(LEVELS)
    return rings,paths


def crossings(edges, coordinate):
    first,last = edges.transpose(1,0,2)
    use = (first[:,1] > coordinate) != (last[:,1] > coordinate)
    a,b = first[use],last[use]
    return np.sort(a[:,0]+(coordinate-a[:,1])*(b[:,0]-a[:,0])/(b[:,1]-a[:,1]))


def above_threshold(edges, x, y, peak):
    # Fix the parity at a common absolute anchor inside the 7000 contour.
    # The crossings of the open contours at a near-edge reference column
    # then propagate it to all rows, including rows with edge-clipped flux.
    left = x[0]-.37*(x[1]-x[0])
    y_breaks = crossings(edges[...,::-1],left)
    seed = crossings(edges,peak[1])
    seed_parity = np.searchsorted(seed,[left,peak[0]],side="right").sum() % 2
    left_at_peak = np.searchsorted(y_breaks,peak[1],side="right")
    y_count = np.searchsorted(y_breaks,y,side="right")
    above = np.empty((len(y),len(x)),dtype=bool)
    for i,row in enumerate(y):
        edges_at_y = crossings(edges,row)
        x_count = (np.searchsorted(edges_at_y,x,side="right")
                   -np.searchsorted(edges_at_y,left,side="right"))
        above[i] = (seed_parity+y_count[i]-left_at_peak+x_count)%2 == 0
    return above


def reconstruct(page, samples):
    rings,paths = contours(page)
    bounds = page.get_image_rects(31)[0]
    cross = segments(paths[135])
    horiz = cross[(cross[:,0,1]==cross[:,1,1]) & (np.abs(np.diff(cross[:,:,0],axis=1))[:,0]>10)][0]
    vert = cross[(cross[:,0,0]==cross[:,1,0]) & (np.abs(np.diff(cross[:,:,1],axis=1))[:,0]>10)][0]
    star = np.array([vert[0,0],horiz[0,1]])
    axes = segments(paths[107])
    top_ticks = axes[(axes[:,0,0]==axes[:,1,0]) & np.isclose(axes[:,0,1],bounds.y0,atol=.001)
                     & np.isclose(np.diff(axes[:,:,1],axis=1)[:,0],2.838,atol=.003)]
    tick = np.median(np.diff(np.unique(top_ticks[:,0,0])))
    np.testing.assert_allclose(tick,21.14,atol=.03)
    scale = 2./tick
    x = bounds.x0+(np.arange(samples)+.5)*bounds.width/samples
    y = bounds.y0+(np.arange(samples)+.5)*bounds.height/samples
    peak = rings[-1].mean(axis=(0,1))
    above = np.stack([above_threshold(ring,x,y,peak) for ring in rings])
    # Enforce nesting at raster edges and check the contour assignments.
    violation = float(np.any(above[1:] & ~above[:-1],axis=0).mean())
    if violation > .005:
        raise ValueError(f"Contour nesting fails for {violation:.1%} of the field")
    bins = np.sum(np.logical_and.accumulate(above,axis=0),axis=0)
    lower = np.r_[0.,LEVELS][bins]
    upper = np.r_[LEVELS,LEVELS[-1]][bins]
    upper = np.where(bins==0,0.,upper)
    representative = np.sqrt(lower*upper)
    east,north = -(x-star[0])*scale,-(y-star[1])*scale
    offset = east[None,:]*np.sin(PA)+north[:,None]*np.cos(PA)
    pixel_area = bounds.width*bounds.height*(scale/samples)**2
    profile = np.stack([np.histogram(offset,EDGES,weights=image*pixel_area)[0]
                        for image in (representative,lower,upper,LEVELS[0]*(bins==0))])
    return profile,violation


def main():
    with pymupdf.open(SOURCE) as pdf:
        profile,violation = reconstruct(pdf[1],442)
        fine,_ = reconstruct(pdf[1],884)
    np.testing.assert_allclose(profile[:,:].sum(axis=1),fine.sum(axis=1),rtol=.02)
    profile = fine
    width = np.diff(EDGES)
    norm = 100*profile[0]/profile[0].sum()/width
    lo = 100*profile[1]/(profile[2].sum()-profile[2]+profile[1])/width
    hi = 100*profile[2]/(profile[1].sum()-profile[1]+profile[2])/width
    centers = (EDGES[1:]+EDGES[:-1])/2
    np.savetxt(OUTPUT.with_suffix(".csv"),np.column_stack((EDGES[:-1],EDGES[1:],centers,
               *profile[:3],norm,lo,hi,profile[3])),delimiter=",",comments="",
               header=("x_left_arcsec,x_right_arcsec,x_arcsec,figure_flux_Jy_per_bin,"
                       "contour_lower_Jy_per_bin,contour_upper_Jy_per_bin,"
                       "figure_percent_per_arcsec,contour_lower_percent_per_arcsec,"
                       "contour_upper_percent_per_arcsec,subthreshold_flux_upper_Jy_per_bin"))
    fig,ax=plt.subplots(figsize=(7.5,4.2),layout="constrained")
    ax.fill_between(centers,lo,hi,color="#236b94",alpha=.15,
                    label="Between-contour range")
    ax.plot(centers,norm,color="#236b94",lw=1.8,label="Smith Fig. 1(c), 10.3 μm")
    ax.set(xlabel="Major-axis offset (arcsec; southeast positive)",
           ylabel="Flux fraction (% arcsec⁻¹)",ylim=(0,None))
    ax.set_axisbelow(True)
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    for ext in (".png",".pdf"):
        fig.savefig(OUTPUT.with_suffix(ext),dpi=220)
    plt.close(fig)
    print(f"Contour nesting exceptions: {violation:.3%}; in-window reconstruction {profile[0].sum()/1000:.2f} kJy")
    central = (EDGES[:-1] >= -2.4-1e-12) & (EDGES[1:] <= 2.4+1e-12)
    print(f"Fraction in |x| ≤ 2.4 arcsec: {norm[central] @ width[central]:.2f}%")


if __name__ == "__main__":
    main()
