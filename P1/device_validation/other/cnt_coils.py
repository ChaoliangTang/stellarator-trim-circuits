"""Four ideal CNT circular filaments. Distances are metres and currents are ampere-turns."""
from pathlib import Path
import csv
import math
import numpy as np
from numba import njit
from scipy.optimize import root

HERE=Path(__file__).resolve().parent


def coils(ratio, inferred_il=False):
    # Rounded nominal geometry from Yu et al. Table II and their signed IL equations.
    # Use an exact planar circle, retaining the listed sine coefficients' direction.
    dy, dz = .255, .315
    norm=math.hypot(dy,dz)
    loops=np.asarray([[ .313,0,0,0,-dz/norm,-dy/norm,.405,ratio],
                       [-.313,0,0,0, dz/norm,-dy/norm,.405,ratio],
                       [0,0, .405,0,0,1,1.08,1.],
                       [0,0,-.405,0,0,1,1.08,1.]])
    if inferred_il:
        with (HERE/"cnt_IL_fit.csv").open() as stream:
            parameters=np.array([float(r["value_SI"]) for r in csv.DictReader(stream)]).reshape(2,5)
        for j,p in enumerate(parameters):
            s=1. if j==0 else -1.
            loops[j,:3]+=p[:3]
            nref=-loops[j,3:6]
            ahat=np.array([s,0.,0.])
            bhat=np.array([0.,s*dy/norm,-dz/norm])
            loops[j,3:6]=-(math.sqrt(1-p[3]**2-p[4]**2)*nref+p[3]*ahat+p[4]*bhat)
    return loops


@njit
def elliptic(m):
    a,b=1.,math.sqrt(1.-m)
    total,factor=m*.5,1.
    for _ in range(12):
        c=(a-b)*.5
        total += factor*c*c
        factor*=2.
        a,b=(a+b)*.5,math.sqrt(a*b)
        if abs(c)<2e-16: break
    k=np.pi/(2.*a)
    return k,k*(1.-total)


@njit
def field(x,y,z,loops):
    bx,by,bz=0.,0.,0.
    for cx,cy,cz,nx,ny,nz,radius,current in loops:
        xx,yy,zz=x-cx,y-cy,z-cz
        height=xx*nx+yy*ny+zz*nz
        px,py,pz=xx-height*nx,yy-height*ny,zz-height*nz
        rho=math.sqrt(px*px+py*py+pz*pz)
        plus=(radius+rho)**2+height**2
        minus=(radius-rho)**2+height**2
        k,e=elliptic(4*radius*rho/plus)
        bn=(k+(radius**2-rho**2-height**2)*e/minus)
        br=0. if rho<1e-10 else height*(-k+(radius**2+rho**2+height**2)*e/minus)/rho**2
        scale=current/math.sqrt(plus)
        bx+=scale*(bn*nx+br*px)
        by+=scale*(bn*ny+br*py)
        bz+=scale*(bn*nz+br*pz)
    return bx,by,bz


@njit
def rhs(r,z,p,loops):
    c,s=math.cos(p),math.sin(p)
    bx,by,bz=field(r*c,r*s,z,loops)
    bphi=by*c-bx*s
    if abs(bphi)<1e-9: return np.nan,np.nan
    return r*(bx*c+by*s)/bphi,r*bz/bphi


@njit
def trace(r,z,start,end,n,loops):
    h=(end-start)/n
    for j in range(n):
        if not (.01<r<1 and abs(z)<.65): return np.nan,np.nan
        p=start+j*h
        a,b=rhs(r,z,p,loops)
        c,d=rhs(r+h*a/2,z+h*b/2,p+h/2,loops)
        e,f=rhs(r+h*c/2,z+h*d/2,p+h/2,loops)
        g,i=rhs(r+h*e,z+h*f,p+h,loops)
        r+=h*(a+2*c+2*e+g)/6
        z+=h*(b+2*d+2*f+i)/6
    return r,z


def periodic(loops, seed, order=1, steps=256):
    plane=np.pi/2
    def propagate(x):
        return np.asarray(trace(x[0],x[1],plane,plane+order*2*np.pi,order*steps,loops))
    res=root(lambda x:propagate(x)-x, seed,tol=1e-10)
    if not res.success or np.linalg.norm(res.fun)>1e-7: return None
    x=res.x
    eps=1e-5
    j=np.column_stack([(propagate(x+e)-propagate(x-e))/(2*eps) for e in np.eye(2)*eps])
    d=np.linalg.det(j)
    cosphase=np.trace(j)/(2*np.sqrt(d))
    iota=np.arccos(cosphase)/(2*np.pi) if abs(cosphase)<1 else np.nan
    return x,iota,np.linalg.norm(res.fun),np.trace(j),d


if __name__=="__main__":
    from scipy.special import ellipk,ellipe
    for m in np.linspace(.001,.9999,51):
        assert np.allclose(elliptic(m),(ellipk(m),ellipe(m)),rtol=1e-13)
    axes=[]
    listed=[]
    for ratio in (3.18,3.33,3.50,3.68):
        for corrected in (False,True):
            loops=coils(ratio,corrected)
            for name,loop in zip(["IL1","IL2","PF_north","PF_south"],loops):
                listed.append(dict(current_ratio=ratio,model="IL_fit_only" if corrected else "nominal",
                     coil=name,**dict(zip(["cx_m","cy_m","cz_m","nx","ny","nz","radius_m","relative_ampere_turns"],loop))))
            for steps in (128,256,512):
                x,iota,miss,tr,det=periodic(loops,[.33,0],steps=steps)
                axes.append(dict(current_ratio=ratio,coil_model="IL_fit_only" if corrected else "nominal",
                                 steps_per_turn=steps,R_axis_m=x[0],Z_axis_m=x[1],iota_axis=iota,
                                 closure_m=miss,det_monodromy=det))
    from cnt_archive import table
    table("cnt_retraced_axis.csv",axes)
    table("cnt_device_filaments.csv",listed)
    for a in axes:
        if a["steps_per_turn"]==512:print(a)
    loops=coils(3.18,True)
    candidates=[]
    for r in np.linspace(.15,.485,9):
        for z in np.linspace(-.105,.105,7):
            res=periodic(loops,[r,z],order=3,steps=128)
            if res is None:continue
            x=res[0]
            if all(np.linalg.norm(x-prev)>.001 for prev in candidates): candidates.append(x)
    for initial in list(candidates):
        x=initial
        for _ in range(2):
            x=np.array(trace(*x,np.pi/2,np.pi/2+2*np.pi,128,loops))
            if all(np.linalg.norm(x-prev)>.001 for prev in candidates): candidates.append(x)
    orbits=[]
    for seed in sorted(candidates,key=lambda x:x[0]):
        for steps in (128,256,512):
            res=periodic(loops,seed,order=3,steps=steps)
            if res is None:continue
            x,phase,miss,tr,det=res
            y=np.asarray(trace(*x,np.pi/2,np.pi/2+2*np.pi,steps,loops))
            if np.linalg.norm(x-y)<.001:continue
            orbits.append(dict(current_ratio=3.18,steps_per_turn=steps,R_m=x[0],Z_m=x[1],
                               local_type="elliptic" if abs(tr)<2 else "hyperbolic",
                               closure3_m=miss,closure1_m=np.linalg.norm(x-y),
                               trace_monodromy=tr,det_monodromy=det,next_R_m=y[0],next_Z_m=y[1]))
    if orbits: table("cnt_retraced_period3.csv",orbits)
