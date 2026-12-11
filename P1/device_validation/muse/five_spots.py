"""Leave one fluorescent spot out of each five-spot section image.

The conditional test takes the cyclic spot order as known. With four positions,
fit two parameters (surface label and phase) in the archived VMEC section chart.
Compare the omitted position with the equal-angle circle, also two parameters.
Both models use the same fixed axis and the paper's coil-current-specific
registration from the optical analysis. No image-derived shift is fitted.
"""
import csv
from pathlib import Path

from optical_repeatability import RUNS, INPUT, ROOT, axis_mm, rod_map
import numpy as np
from netCDF4 import Dataset
from PIL import Image
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import label, find_objects
from scipy.optimize import least_squares


def bright_spots(path, project):
    rgb=np.asarray(Image.open(path).convert("RGB"))
    r,g,b=np.moveaxis(rgb,2,0)
    mask=(g>120)&(g.astype(np.int16)-np.maximum(r,b)>35)
    cells=mask.reshape(486,4,648,4).mean(axis=(1,3))>.25
    labels,_=label(cells)
    spots=[]
    for i,box in enumerate(find_objects(labels),1):
        if box is None: continue
        rr,cc=np.nonzero(labels[box]==i)
        if len(rr)<5: continue
        y=4*(rr.mean()+box[0].start)+1.5
        x=4*(cc.mean()+box[1].start)+1.5
        point=project(np.array([x]),np.array([y]))[0]
        if np.linalg.norm(point-[304.8,0])<65:
            spots.append((point,len(rr)))
    return spots


def chart_model(run, straight_angle=True):
    _,_,_,_,_,filename,sign,dr,dz=run
    with Dataset(INPUT/"Data/Equilibrium"/filename) as ds:
        m,n,R,Z,L=[np.asarray(ds.variables[k][:]) for k in ("xm","xn","rmnc","zmns","lmns")]
    # WOUT stores lambda on half-flux nodes (the zero row is a placeholder).
    full=np.linspace(0,1,len(R))
    half=.5*(full[:-1]+full[1:])
    flux=np.linspace(.01,.99,99)
    grid=np.linspace(0,2*np.pi,721)
    phase=grid[:,None]*m+np.pi*n/2
    def interp(modes,source):
        return np.column_stack([np.interp(flux,source,v) for v in modes.T])
    r=interp(R,full)@np.cos(phase).T
    z=interp(Z,full)@np.sin(phase).T
    star=grid[None,:]+(interp(L[1:],half)@np.sin(phase).T if straight_angle else np.zeros_like(r))
    if np.min(np.diff(star,axis=1))<=0: raise ValueError("Folded VMEC angle")
    points=[]
    for row in range(len(flux)):
        t=star[row];q=(grid-t[0])%(2*np.pi)+t[0]
        rr=1000*np.interp(q,t,r[row])+dr
        zz=sign*1000*np.interp(q,t,z[row])+dz
        points.append(np.stack([rr,zz],axis=-1))
    points=np.array(points)
    area=np.sum(points[40,:-1,0]*points[40,1:,1]-points[40,1:,0]*points[40,:-1,1])
    model=RegularGridInterpolator((flux,grid),points)
    def predict(s,phi,indices):
        angles=(np.asarray(phi)+np.sign(area)*2*np.pi*indices/5)%(2*np.pi)
        return model(np.stack(np.broadcast_arrays(s,angles),axis=-1))
    return predict


def models(points,keep,origin,predict):
    ids=np.arange(5)
    # The complete coarse search uses only the four training coordinates.
    s0,phi0=np.meshgrid(np.arange(.025,1,.05),np.arange(80)*2*np.pi/80,indexing="ij")
    coarse=predict(s0[:,:,None],phi0[:,:,None],ids)
    err=np.sum((coarse[:,:,keep]-points[keep])**2,axis=(2,3))
    idx=np.unravel_index(np.argmin(err),err.shape)
    fit=least_squares(lambda x:(predict(*x,ids[keep])-points[keep]).ravel(),[s0[idx],phi0[idx]],bounds=([.01,-np.inf],[.99,np.inf]),x_scale=[.3,1])
    model=predict(*fit.x,ids)
    obs=(points-origin)@np.array([1,1j])
    unit=np.exp(2j*np.pi*ids/5)
    scale=np.mean(obs[keep]*np.conj(unit[keep]))
    circle=scale*unit
    baseline=origin+np.column_stack((circle.real,circle.imag))
    ellipse_basis=np.column_stack((unit.real,unit.imag))
    transform=np.linalg.lstsq(ellipse_basis[keep],points[keep]-origin,rcond=None)[0]
    return model,baseline,origin+ellipse_basis@transform,fit.x


def write(name,rows):
    with (ROOT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


def main():
    summary=[]; predictions=[]
    for run in RUNS:
        fig,date,current,energy,stage=run[:5]; project,_,_=rod_map(fig)
        origin=axis_mm(run); predict=chart_model(run)
        unregistered=chart_model((*run[:-2],0,0)); native_angle=chart_model(run,False)
        for path in sorted((INPUT/"Data/RawImages"/date/str(current)).glob("*Y*-1.jpg")):
            spots=bright_spots(path,project)
            frame=dict(current_A=current,beam_V=energy,correction_stage=stage,file=path.name,
                       component_count=len(spots),eligible=False)
            summary.append(frame)
            if len(spots)!=5:continue
            pos=np.stack([p for p,_ in spots])
            sizes=np.array([a for _,a in spots]); angles=np.arctan2(*(pos-origin).T[::-1])
            order=np.argsort(angles); pos=pos[order];angles=angles[order]
            gaps=np.diff(np.r_[angles,angles[0]+2*np.pi])
            if sizes.min()/sizes.max()<.06 or gaps.min()<np.deg2rad(18) or gaps.max()>np.deg2rad(130):continue
            frame["eligible"]=True
            for j in range(5):
                keep=np.arange(5)!=j
                model,circle,ellipse,param=models(pos,keep,origin,predict)
                nom=models(pos,keep,origin-np.array(run[-2:]),unregistered)[0]
                native=models(pos,keep,origin,native_angle)[0]
                predictions.append(dict(current_A=current,file=path.name,heldout_order=j,
                                        measured_R_mm=pos[j,0],measured_Z_mm=pos[j,1],
                                        vmec_R_mm=model[j,0],vmec_Z_mm=model[j,1],fitted_s=param[0],
                                        fitted_phase_rad=param[1],vmec_error_mm=np.linalg.norm(pos[j]-model[j]),
                                        circle_error_mm=np.linalg.norm(pos[j]-circle[j]),
                                        ellipse_error_mm=np.linalg.norm(pos[j]-ellipse[j]),
                                        native_vmec_angle_error_mm=np.linalg.norm(pos[j]-native[j]),
                                        unregistered_vmec_error_mm=np.linalg.norm(pos[j]-nom[j])))
    write("spot_frame_selection.csv",summary);write("spot_predictions.csv",predictions)
    for current in (373,360,367,355):
        g=[p for p in predictions if p["current_A"]==current]
        if g:print(current,len(g)//5,[round(np.median([p[q] for p in g]),3) for q in ("vmec_error_mm","circle_error_mm")])
    print("frames",len(summary),"eligible",len(predictions)//5)


if __name__=="__main__":
    main()
