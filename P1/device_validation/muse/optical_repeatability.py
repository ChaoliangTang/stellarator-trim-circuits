"""Estimate nominal-repeat image distances in millimetres from measured MUSE frames.

The first exposure at adjacent scan indices supplies the different-setting controls.
All first and repeat frames in the four specified archive folders enter. R,Z
are obtained from the published rod lengths and fiducial coordinates by projecting
camera rays onto the sweeping plane. The section origin is the current-matched
VMEC axis with the paper's fixed image registration, held common across a run.
"""
import ast
import csv
import os
from pathlib import Path
import re

for var in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[var]="1"

from netCDF4 import Dataset
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
INPUT=ROOT/"members"/"Data_Paper"
# figure, campaign dir, current A, electron energy V, before/after resonant
# correction, WOUT filename, sign on model Z, R/Z overlay registration in mm.
RUNS=[("Fig17/c","0426",373,177.6,"before","current_scan880/wouts/wout_zot90-m-TF0.8614.nc",1,2.5,-5),
      ("Fig11/b","0515",360,177.6,"before","current_scan880/360_redo/wout_zot90-m-TF0.831.nc",-1,1.5,-2),
      ("Fig18/c","241106",367,170.7,"after","current_scan870_allout/wouts/wout_zot80-m-TF0.84758.nc",-1,4,0),
      ("Fig18/d","0719",355,175.8,"after","current_scan870_allout/355_redo/wout_zot80-m-TF0.81958.nc",-1,4.5,.5)]
THRESHOLDS=[(80,20),(100,35),(120,50)]
N_BINS=180


def rod_map(fig):
    # Read numeric constants from the calibration script without executing the source.
    src=(INPUT/"Figures"/fig/"1eBanaY_Calibration.py").read_text(encoding="utf-8")
    assign=next(node for node in ast.parse(src).body if isinstance(node,ast.Assign)
                and any(getattr(t,"id","")=="cal_points" for t in node.targets))
    ends=np.array(ast.literal_eval(assign.value.args[0]),float)
    center=np.array([1295.5,971.5]); f=2592/248*196.7
    a=ends-center
    t=a[:,1]-a[:,0]
    normal=(t[:,::-1]/np.linalg.norm(t,axis=1)[:,None])*[1,-1]
    intersect=np.linalg.lstsq(normal,(normal*a[:,0]).sum(axis=1),rcond=None)[0]
    def planar(pixel,angle):
        u,v=pixel.T
        den=f*np.cos(angle)+v*np.sin(angle)
        return np.stack([v*f/den,u*f*np.cos(angle)/den],axis=-1)
    rod_length=115.58
    trial=[]
    for tilt in np.linspace(np.pi/10,.15*np.pi,100):
        first,second,pivot=[planar(x,tilt) for x in (a[:,0],a[:,1],intersect[None,:])]
        lengths=np.linalg.norm(first-second,axis=1)
        ratio=np.linalg.norm(second-pivot,axis=1)/lengths
        trial.append((np.linalg.norm(ratio-20.39/rod_length),tilt,rod_length/lengths.mean()))
    _,tilt,scale=min(trial)
    r_pivot_cm=(2.54*(22.555 if fig.startswith("Fig18") else np.hypot(.2346,22.6047))-1.630-8.885-9.656)
    offset=planar(intersect[None,:],tilt)[0]*scale
    # Camera horizontal maps to vertical; image row numbers increase radially.
    def project(col,row):
        xy=planar(np.column_stack([col,row])-center,tilt)*scale
        xy[:,0]+=10*r_pivot_cm-offset[0]
        return xy
    return project,np.rad2deg(tilt),scale


def axis_mm(run):
    _,_,_,_,_,wout,sign,shift_r,shift_z=run
    with Dataset(INPUT/"Data/Equilibrium"/wout) as ds:
        m,n,R,Z=(np.asarray(ds.variables[k][:]) for k in ("xm","xn","rmnc","zmns"))
    phase=-n*(-np.pi/2)
    return np.array([1000*(R[0]@np.cos(phase))+shift_r,
                     1000*sign*(Z[0]@np.sin(phase))+shift_z])


def outline(path,project,origin):
    # Work on a narrow region around the known optical footprint for efficiency.
    # All thresholds and bins are identical across calibration days.
    rgb=np.array(Image.open(path).convert("RGB"))
    if rgb.shape!=(1944,2592,3): raise ValueError(path)
    red,green,blue=np.moveaxis(rgb,2,0)
    excess=green.astype(np.int16)-np.maximum(red,blue)
    result={}
    for floor,minimum in THRESHOLDS:
        mask=(green>=floor)&(excess>=minimum)
        row,col=np.nonzero(mask)
        coords=project(col,row)
        inside=np.linalg.norm(coords-[304.8,0],axis=1)<72.
        coords=coords[inside]
        delta=coords-origin
        phi=np.mod(np.arctan2(delta[:,1],delta[:,0]),2*np.pi)
        bins=np.minimum((phi*N_BINS/(2*np.pi)).astype(int),N_BINS-1)
        rho=np.linalg.norm(delta,axis=1)
        order=np.argsort(bins); bins,rho=bins[order],rho[order]
        ix=np.searchsorted(bins,np.arange(N_BINS+1))
        profile=np.full(N_BINS,np.nan)
        for k in np.flatnonzero(np.diff(ix)>=5):
            profile[k]=np.median(rho[ix[k]:ix[k+1]])
        result[minimum]=profile
    return result


def main():
    pairs=[]; profiles=[]; calibration=[]
    for run in RUNS:
        fig,date,current,energy,period=run[:5]
        base=INPUT/"Data/RawImages"/date/str(current)
        project,tilt,scale=rod_map(fig);origin=axis_mm(run)
        avg_scale=np.tile([1295.5,971.5],(3,1))+[[0,0],[1,0],[0,1]]
        pix=project(*avg_scale.T)
        calibration.append(dict(figure=fig,current_A=current,tilt_deg=tilt,scale_mm_per_pixel=scale,
                                optical_center_horizontal_mm_per_pixel=np.linalg.norm(pix[1]-pix[0]),
                                optical_center_vertical_mm_per_pixel=np.linalg.norm(pix[2]-pix[0]),
                                reference_R_mm=origin[0],reference_Z_mm=origin[1]))
        outlines={}
        for path in sorted(base.glob("*.jpg")):
            match=re.fullmatch(r"\d+Y(\d+)-(\d+)\.jpg",path.name)
            if not match: continue
            shot,rep=map(int,match.groups())
            outlines[shot,rep]=outline(path,project,origin)
            for minimum,prof in outlines[shot,rep].items():
                for k in np.flatnonzero(np.isfinite(prof)):
                    profiles.append((current,shot,rep,minimum,k,prof[k]))
        for shot,rep in sorted(outlines):
            if rep==1: continue
            references=[("same_index",shot)]
            references.extend(("adjacent_index",nbr) for nbr in (shot-1,shot+1) if (nbr,1) in outlines)
            for category,nbr in references:
                for minimum in outlines[shot,rep]:
                    a=outlines[shot,rep][minimum];b=outlines[nbr,1][minimum]
                    keep=np.isfinite(a)&np.isfinite(b)
                    difference=np.abs(a[keep]-b[keep])
                    pairs.append(dict(current_A=current,beam_V=energy,correction_stage=period,figure=fig,
                                      shot_index=shot,repeat_exposure=rep,reference_index=nbr,
                                      comparison=category,green_excess_min=minimum,bins_common=keep.sum(),
                                      median_trace_separation_mm=np.median(difference) if len(difference) else "",
                                      p90_trace_separation_mm=np.percentile(difference,90) if len(difference) else ""))
    for filename,rows in [("repeat_pairs.csv",pairs),("calibration.csv",calibration)]:
        with (ROOT/filename).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    with (ROOT/"trace_profiles.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["current_A","shot_index","exposure","green_excess_min","angle_bin","median_radius_mm"]);w.writerows(profiles)
    for minimum in [20,35,50]:
        nums=[]
        keys={(r["current_A"],r["shot_index"],r["repeat_exposure"]) for r in pairs}
        for key in sorted(keys):
            g=[r for r in pairs if (r["current_A"],r["shot_index"],r["repeat_exposure"])==key and r["green_excess_min"]==minimum and r["bins_common"]>=12]
            aa=[r["median_trace_separation_mm"] for r in g if r["comparison"]=="same_index"]
            bb=[r["median_trace_separation_mm"] for r in g if r["comparison"]=="adjacent_index"]
            if aa and bb: nums.append((aa[0],np.median(bb)))
        if nums:
            mat=np.array(nums)
            print(minimum,len(nums),np.median(mat,axis=0),int((mat[:,0]<mat[:,1]).sum()))
    print("Ranges of camera calibration and per-comparison measurements are in the output tables.")


if __name__=="__main__":
    main()
