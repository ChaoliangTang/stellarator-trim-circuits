"""Validate the uncertainty calculation by perturbing the measured R,Z records."""
from return_probe import OUT, CHART, name, spline
from return_probe_analysis import read, model, write
import numpy as np
from scipy.stats import chi2


def labels(points,theta0,curve,radial):
    theta=np.broadcast_to(theta0,points.shape[:-1]).copy()
    a=np.zeros_like(theta)
    for _ in range(5):
        slope=radial(theta)
        diff=points-curve(theta)-a[...,None]*slope
        tangent=curve(theta,1)+a[...,None]*radial(theta,1)
        det=tangent[...,0]*slope[...,1]-tangent[...,1]*slope[...,0]
        theta+=(diff[...,0]*slope[...,1]-diff[...,1]*slope[...,0])/det
        a+=(tangent[...,0]*diff[...,1]-tangent[...,1]*diff[...,0])/det
    err=np.max(np.abs(points-curve(theta)-a[...,None]*radial(theta)))
    if err>1e-11:
        raise ValueError(f"Chart inversion exceeded the position tolerance: {err:g} m.")
    return a


def main():
    chart=np.load(CHART)
    curve,radial=spline(chart["reference"]),spline(chart["slope"])
    rng=np.random.default_rng(132004)
    rows=[]
    for A,B in (("plus","minus"),("0","1")):
        x,y=(read(name(2,state,"validation",False)) for state in (A,B))
        fx,fy=(model(2,state,"validation") for state in (A,B))
        truth=fx["coef"]-fy["coef"]
        invcov=np.linalg.inv(fx["noise"]+fy["noise"])
        phase=x["phase"]
        design=np.column_stack((np.ones_like(phase),np.cos(phase),np.sin(phase)))
        weights=np.linalg.pinv(design)[1:]
        for sigma in (.025,.05,.10,.25):
            actual=[];null=[]
            for _ in range(20):
                contrast=0.
                for data,sign in ((x,1),(y,-1)):
                    a=np.column_stack((data["launch_R_m"],data["launch_Z_m"]))
                    b=np.column_stack((data["endpoint_R_m"],data["endpoint_Z_m"]))
                    noise_sd=sigma/1000.
                    a=a+rng.normal(0.,noise_sd,(100,len(data),2))
                    b=b+rng.normal(0.,noise_sd,(100,len(data),2))
                    d=labels(b,data["endphase"],curve,radial)-labels(a,data["theta"],curve,radial)
                    contrast+=sign*(1000*d@weights.T)
                actual.extend(np.einsum("bi,ij,bj->b",contrast,invcov,contrast)/sigma**2)
                centered=contrast-truth
                null.extend(np.einsum("bi,ij,bj->b",centered,invcov,centered)/sigma**2)
            cutoff=chi2.ppf(.95,2)
            rows.append(dict(case=2,state_A=A,state_B=B,sigma_coord_mm=sigma,
                repetitions=len(actual),reject_fraction=np.mean(np.asarray(actual)>cutoff),
                centered_noise_false_positive=np.mean(np.asarray(null)>cutoff)))
    write("probe_coordinate_noise_check.csv",rows)


if __name__=="__main__":
    main()
