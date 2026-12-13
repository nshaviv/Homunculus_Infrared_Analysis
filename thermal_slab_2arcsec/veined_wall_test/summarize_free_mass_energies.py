"""Compute kinetic energies from paired draws of the six free-mass fits."""

import argparse
import csv
import json

import numpy as np

from sample_model3 import (
    AGE_IN, AGE_OUT, DISTANCE_PC, HERE, YEAR, aperture_index, conserve_regional_mass,
    equilibrium_patch_geometry, regional_geometry, regional_weights, ring_regions, setup,
)
from sample_solution1_equilibrium import STEM as SOLUTION1
from show_shared_dust_kinetic_energy import TORUS_AGE_YR, energies
from solve_slab import AU


OUTPUT = HERE/"free_global_mass_kinetic_energies"
Q = [.16,.5,.84]


def smith_aperture_moments():
    """Weight the full three-dimensional Smith wall by mass and v²."""
    _,_,xy,speed,angular,ages,radial = regional_geometry()
    mass = np.zeros(3)
    mass_v2 = np.zeros(3)
    for age,weight in zip(ages,radial):
        east,north = (xy*speed[:,None,None]*age*YEAR/(DISTANCE_PC*AU)).reshape(-1,2).T
        index = aperture_index(east,north).reshape(xy.shape[:2])
        mass += weight*np.bincount(index.ravel(),minlength=3,
                                  weights=np.broadcast_to(angular[:,None],index.shape).ravel())
        mass_v2 += weight*np.bincount(index.ravel(),minlength=3,
                                     weights=np.broadcast_to((angular*speed**2)[:,None],index.shape).ravel())
    weights,moments = mass/mass.sum(),mass_v2/mass.sum()
    np.testing.assert_allclose(weights,regional_weights(1.),atol=1e-12)
    return weights,moments


def ring_closure_moments(smooth=False):
    """Use the host-plus-patch ring-averaged mass budget of Models 2 and 3."""
    _,_,_,ref,_,_,_,_,shell,latitude,*_ = setup()
    patch_cover, mass_weight, patch_mass, *_ = equilibrium_patch_geometry(smooth=smooth)
    patch_weight = mass_weight*patch_cover
    patch_fraction = patch_weight.sum()/mass_weight.sum()*patch_mass/(ref["rare_mass"]+ref["dense_mass"])
    host = ring_regions(smooth).copy()
    host[:,1] -= patch_cover
    v2 = shell.velocity(latitude)**2
    weighting = mass_weight[:,None]*host
    weights = (1-patch_fraction)*weighting.sum(axis=0)/weighting.sum()
    moments = (1-patch_fraction)*(v2@weighting)/weighting.sum()
    weights[1] += patch_fraction
    moments[1] += patch_fraction*(v2@patch_weight)/patch_weight.sum()
    np.testing.assert_allclose(weights.sum(),1.,atol=1e-12)
    return weights,moments,ref["torus_area"]


def summarize(lobe,torus,area,scales,weights,moments):
    factors = conserve_regional_mass(scales,weights)
    np.testing.assert_allclose(factors@weights,1.,atol=1e-12)
    local_v2 = factors@moments
    old_lobes,ring,_,rim,v_smith = energies(lobe[...,None],torus,area)
    lobe_energy = old_lobes*(local_v2/v_smith**2)
    return {
        "draws":int(lobe.size),
        "mass_Msun_16_50_84": {name:np.quantile(value,Q).tolist()
                               for name,value in (("lobes",lobe),("torus",torus),("total",lobe+torus))},
        "energy_erg_16_50_84": {name:np.quantile(value,Q).tolist() for name,value in (
            ("lobes",lobe_energy),("torus_ring",ring),("combined_ring",lobe_energy+ring),
            ("torus_uniform_disk",ring/2),("combined_uniform_disk",lobe_energy+ring/2))},
        "lobe_rms_km_s_16_50_84":np.quantile(np.sqrt(local_v2)/1e5,Q).tolist(),
        "torus_rim_km_s_16_50_84":np.quantile(rim/1e5,Q).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Check the calculation on existing Solution 1c; do not write outputs")
    args = parser.parse_args()
    first_weights,first_moments = smith_aperture_moments()
    wall_weights,wall_moments,fixed_area = ring_closure_moments()
    _,_,_,_,v_smith = energies(np.ones((1,1)),np.ones(1),np.ones(1))
    np.testing.assert_allclose(first_moments.sum(),v_smith**2,rtol=1e-4)
    np.testing.assert_allclose(wall_moments.sum(),v_smith**2,rtol=.01)
    results = {}
    for version in ("c",) if args.check else ("c","d"):
        for family in (1,) if args.check else (1,2,3):
            label = f"{family}{version}"
            name = ("solution" if family==1 else "model")+label+"_equilibrium_free_masses.npz"
            path = (SOLUTION1.parent if family==1 else HERE)/name
            with np.load(path) as archive:
                z = archive["retained_z" if family==1 else "chains"]
            if family==1:
                rare_cover = z[...,2]
                lobes = np.exp(z[...,0])*rare_cover+np.exp(z[...,1])*(1-rare_cover)
                torus,area = np.exp(z[...,7]),np.exp(z[...,8])
                local = np.exp(z[...,-2:])
                weights,moments = first_weights,first_moments
            else:
                lobes,torus = np.moveaxis(np.exp(z[...,-2:]),-1,0)
                area = np.full_like(torus,fixed_area)
                local = np.exp(z[...,-4:-2])
                weights,moments = wall_weights,wall_moments
            results[label] = summarize(lobes,torus,area,local,weights,moments)
    output = dict(distance_pc=DISTANCE_PC,torus_expansion_age_yr=TORUS_AGE_YR,quantiles=Q,models=results)
    if not args.check:
        OUTPUT.with_suffix(".json").write_text(json.dumps(output,indent=2)+"\n")
        with OUTPUT.with_suffix(".csv").open("w",newline="") as file:
            writer=csv.writer(file)
            writer.writerow(("model","quantity","component","p16","median","p84"))
            for label,result in results.items():
                for name in ("mass_Msun","energy_erg"):
                    for component,values in result[name+"_16_50_84"].items():
                        writer.writerow((label,name,component,*values))
    print(json.dumps(output,indent=2),flush=True)


if __name__ == "__main__":
    main()
