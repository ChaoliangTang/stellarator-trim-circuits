"""Reconstruct the untrimmed W7-X 1/2 mapping configuration from the published winding polygons."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import numpy as np
from numba import njit
from scipy.optimize import root

BASE = Path(__file__).resolve().parent
FILE = BASE/'coils.w7x'
HASH = 'a1810c5f12e7ac37114b1593f5df0ef559ca7f6b82a592645d90851f28efcc3d'
# Table 1, Lazerson et al., Nucl. Fusion 56 (2016) 106005. Per-turn currents in A.
CURRENTS = [510., 1030., 2050., 3070., 4100., 5000., 5000.]
PERIOD = 2*np.pi/5


def load_segments():
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == HASH
    groups, paths, rows = [], [], []
    for line in FILE.read_text().split('mirror NIL', 1)[1].strip().splitlines():
        tokens = line.split()
        if not tokens or tokens[0] == 'end': continue
        xyz = np.array(tokens[:3], dtype=float)
        if float(tokens[3]) != 0:
            rows.append([*xyz, float(tokens[3])])
            continue
        group = int(tokens[4])
        curve = np.array(rows)
        assert np.linalg.norm(xyz-curve[0,:3]) < 1.e-6
        assert np.all(np.abs(curve[:,3]) == (108 if group<=5 else 36))
        paths.append(np.column_stack((curve[:,:3],np.diff(np.vstack((curve[:,:3],xyz)),axis=0),
                                     CURRENTS[group-1]*curve[:,3])))
        groups.append(group)
        rows = []
    assert not rows and np.all(np.bincount(groups)[1:] == 10)
    return np.ascontiguousarray(np.concatenate(paths).T)


@njit(fastmath=True)
def field(r,z,c,s,wire):
    # Exact line integral of each finite straight segment.
    x,y=r*c,r*s
    bx=by=bz=0.
    for i in range(wire.shape[1]):
        px,py,pz=x-wire[0,i],y-wire[1,i],z-wire[2,i]
        dx,dy,dz=wire[3,i],wire[4,i],wire[5,i]
        qx,qy,qz=px-dx,py-dy,pz-dz
        a=np.sqrt(px*px+py*py+pz*pz)
        b=np.sqrt(qx*qx+qy*qy+qz*qz)
        ab=a*b
        fac=wire[6,i]*(a+b)/(ab*(ab+px*qx+py*qy+pz*qz))
        bx+=(dy*pz-dz*py)*fac
        by+=(dz*px-dx*pz)*fac
        bz+=(dx*py-dy*px)*fac
    return 1e-7*(c*bx+s*by),1e-7*(c*by-s*bx),1e-7*bz


@njit
def rhs(r,z,c,s,w):
    br,bp,bz=field(r,z,c,s,w)
    return r*br/bp,r*bz/bp


@njit(nogil=True)
def map_trace(r,z,periods,cs,sn,w):
    n=(len(cs)-1)//2
    h=PERIOD/n
    sample=np.empty((periods+1,2))
    sample[0]=[r,z]
    for j in range(periods):
        for k in range(n):
            u=2*k
            a,b=rhs(r,z,cs[u],sn[u],w)
            c,d=rhs(r+h*a/2,z+h*b/2,cs[u+1],sn[u+1],w)
            e,f=rhs(r+h*c/2,z+h*d/2,cs[u+1],sn[u+1],w)
            g,i=rhs(r+h*e,z+h*f,cs[u+2],sn[u+2],w)
            r+=h*(a+2*c+2*e+g)/6
            z+=h*(b+2*d+2*f+i)/6
        sample[j+1]=[r,z]
    return sample


def run():
    wire=load_segments()
    rows=[]
    for steps in [24,48]:
        phi=np.linspace(0,PERIOD,2*steps+1)
        cs,sn=np.cos(phi),np.sin(phi)
        def torus(x):
            return map_trace(*x,1,cs,sn,wire)[-1]-x
        sol=root(torus,[5.9,0.],tol=1.e-10)
        assert np.linalg.norm(torus(sol.x))<1e-8
        axis=sol.x
        strength=np.linalg.norm(field(*axis,1.,0.,wire))
        def evaluate(dr):
            path=map_trace(axis[0]+dr,axis[1],180,cs,sn,wire)
            theta=np.unwrap(np.arctan2(path[:,1]-axis[1],path[:,0]-axis[0]))
            # Keep signed increments before averaging; distorted sections can reverse locally.
            inc=np.diff(theta)*5/(2*np.pi)
            def average(v):
                t=(np.arange(len(v))+.5)/len(v)
                return abs(np.average(v,weights=np.exp(-1/(t*(1-t)))))
            return dict(steps_per_field_period=steps,field_periods=180,axis_R_m=axis[0],axis_Z_m=axis[1],
                        axis_field_T=strength,midplane_offset_m=dr,R_initial_m=axis[0]+dr,
                        iota=average(inc),first_half=average(inc[:90]),second_half=average(inc[90:]),
                        min_R_m=path[:,0].min(),max_R_m=path[:,0].max())
        with ThreadPoolExecutor(max_workers=5) as pool:
            rows.extend(pool.map(evaluate,[.025,.055,.085,.115,.145,.175,.205,.235,.265]))
        print(steps,axis,strength,[round(r['iota'],4) for r in rows[-9:]],flush=True)
    with (BASE/'profile.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    run()

