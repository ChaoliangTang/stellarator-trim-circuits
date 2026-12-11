"""Twelve-turn endpoint observations on a nominal, length-calibrated section.

Run from any directory. BLAS and Numba are set to one thread per process.
The current scan and independent phase/case checks use no field-harmonic fit.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from experiment import OUT, surface
from geometry import public_coils, track
from validation import magnetic_source

CHART = OUT / "probe_chart.npz"
PROBES = OUT / "probe_traces"
TWO_PI = 2*np.pi


def build_chart():
    radius = json.loads((OUT/"periodic_orbit.json").read_text())["offset_m"]
    sections = []
    for a in (.07,.09):
        x = surface(a, nphi=48, ntheta=128, steps=192, turns=160, nq=96)[0][0]
        sections.append(np.column_stack((np.hypot(x[:,0], x[:,1]), x[:,2])))
    slope = (sections[1]-sections[0])/.02
    reference = sections[0] + (radius-.07)*slope
    np.savez(CHART, reference=reference, slope=slope, resonant_label_m=radius)


def spline(values):
    theta = np.linspace(0,TWO_PI,len(values)+1)
    return CubicSpline(theta, np.vstack((values,values[:1])),axis=0,bc_type="periodic")


def invert_section(point, theta0, curve, radial):
    """Invert X(theta,da)=curve(theta)+da*radial(theta) using endpoint coordinates."""
    theta,da = theta0,0.
    for _ in range(12):
        jac = np.column_stack((curve(theta,1)+da*radial(theta,1), radial(theta)))
        residual = point-curve(theta)-da*radial(theta)
        if np.linalg.norm(residual)<2.e-13:
            return theta, da, np.linalg.inv(jac)[1], np.linalg.norm(residual)
        dtheta, dlabel = np.linalg.solve(jac, residual)
        theta += dtheta
        da += dlabel
    raise ValueError("The measured point lies outside the local calibrated section chart.")


def trims(data, fine):
    p, dl = data["trim_xyz"],data["trim_dl"]
    if not fine:
        return p,dl
    centre=p.mean(axis=1)
    e=p[:,0]-centre
    f=p[:,p.shape[1]//4]-centre
    t=np.arange(96)*TWO_PI/96
    return (centre[:,None]+np.cos(t)[None,:,None]*e[:,None]+np.sin(t)[None,:,None]*f[:,None],
            TWO_PI/96*(-np.sin(t)[None,:,None]*e[:,None]+np.cos(t)[None,:,None]*f[:,None]))


def name(case,state,sample,fine):
    return PROBES/f"case{case}_{state}_{sample}_{'fine' if fine else 'base'}.csv"


def run_job(job):
    case,state,sample,fine = job
    output = name(*job)
    if output.exists():
        return output.name
    chart=np.load(CHART)
    curve, radial=spline(chart["reference"]),spline(chart["slope"])
    with np.load(OUT/"fields.npz") as data, np.load(OUT/"harmonic_controls.npz") as controls:
        p,dl,ii=public_coils(144 if fine else 96)
        pt,vt=trims(data,fine)
        if case>=0:
            p=p+data["shifts"][case,:,None,:]
        currents=np.zeros(len(pt))
        if state in ("minus","plus","sham_minus","sham_plus","exact_minus","exact_plus"):
            filename="switch_sham_currents.npz" if state.startswith("sham") else "switch_currents.npz"
            if state.startswith("exact"):
                filename="switch_exact_currents.npz"
            with np.load(OUT/filename) as switches:
                arms=switches["arm"].astype(str)
                idx=np.flatnonzero((switches["case"]==case)&(arms==state))
                if len(idx)!=1:
                    raise ValueError(f"Expected a unique matched switch for {case}, {state}")
                currents=switches["currents_At"][idx[0]]
        elif state!="off":
            blend=float(state)
            current_matrix=controls["physical_currents_At"].reshape(12,3,len(pt))
            currents=(1-blend)*current_matrix[case,1]+blend*current_matrix[case,2]
        xyz,vector=magnetic_source(p,dl,ii,pt,vt,currents)
    n,offset=(31,0.) if sample=="design" else (43,.37)
    steps=384 if fine else 192
    rows=[]
    for j in range(n):
        theta=TWO_PI*(j+offset)/n
        initial=curve(theta)
        final=track(*initial,0.,12,steps,xyz,vector)[-1]
        endphase,a,grad,error = invert_section(final,theta,curve,radial)
        _,_,grad0,_ = invert_section(initial,theta,curve,radial)
        rows.append(dict(case=case,state=state,sample=sample,fine=int(fine),steps=steps,
            phase_index=j,theta=theta,phase=12*theta,launch_R_m=initial[0],launch_Z_m=initial[1],
            endpoint_R_m=final[0],endpoint_Z_m=final[1],radial_displacement_mm=1000*a,
            endphase=endphase,chart_residual_m=error,grad_RZ_start_norm=np.linalg.norm(grad0),
            grad_RZ_end_norm=np.linalg.norm(grad),max_current_At=np.abs(currents).max()))
    temp=output.with_suffix(".part")
    with temp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    temp.replace(output)
    return output.name


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=3,choices=(1,2,3))
    args=parser.parse_args()
    PROBES.mkdir(exist_ok=True)
    if not CHART.exists():
        build_chart()
    # Freeze phase counts, current grid and held-out cases before tracing.
    jobs=[(-1,"off",s,False) for s in ("design","validation")]
    jobs.extend((2,st,"design",False) for st in ("off","0","0.25","0.5","0.75","1"))
    jobs.extend((2,st,"validation",False) for st in ("off","0","0.25","0.5","0.75","1"))
    jobs.extend((k,st,"validation",False) for k in (0,7) for st in ("off","0","1"))
    jobs.extend((k,st,"design",True) for k,st in ((-1,"off"),(2,"0"),(2,"1")))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for output in pool.map(run_job,jobs):
            print(output,flush=True)


if __name__=="__main__":
    main()
