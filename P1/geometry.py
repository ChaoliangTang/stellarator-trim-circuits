"""Magnetostatic kernels for the two-period Giuliani vacuum benchmark."""
from pathlib import Path
import hashlib
import numpy as np
from numba import njit

BASE = Path(__file__).resolve().parent
FILES = BASE / "input"
TWOPI = 2*np.pi


def public_coils(nq=96):
    coeff = np.loadtxt(next(FILES.glob("*.curves")), delimiter=",").reshape(17, 4, 3, 2)
    base_i = np.loadtxt(next(FILES.glob("*.currents")))
    t = TWOPI*np.arange(nq)/nq
    harmonics = np.arange(17)
    phase = np.outer(t, harmonics)
    p = np.einsum("th,hcd->ctd", np.sin(phase), coeff[..., 0]) + np.einsum("th,hcd->ctd", np.cos(phase), coeff[..., 1])
    dl = TWOPI/nq*(np.einsum("th,hcd->ctd", np.cos(phase)*harmonics, coeff[..., 0]) -
                     np.einsum("th,hcd->ctd", np.sin(phase)*harmonics, coeff[..., 1]))
    pp, vv, ii = [], [], []
    for period in range(2):
        for flip in range(2):
            mat = np.array([(-1)**period, (-1)**(period+flip), (-1)**flip])
            pp.extend(p*mat)
            vv.extend(dl*mat)
            ii.extend(base_i*(-1)**flip)
    return np.array(pp), np.array(vv), np.array(ii)


def axis(phi):
    a = np.loadtxt(next(FILES.glob("*.ma")))
    phi = np.asarray(phi)
    r = np.cos(2*phi[..., None]*np.arange(26)) @ a[:26]
    z = np.sin(2*phi[..., None]*np.arange(1, 26)) @ a[26:]
    return r, z


def cyl(r,z,phi):
    return np.stack(np.broadcast_arrays(r*np.cos(phi),r*np.sin(phi),z),axis=-1)


@njit(cache=True,fastmath=False)
def point_b(x,y,z,xyz,dl):
    bx=0.; by=0.; bz=0.
    for i in range(len(xyz)):
        u=x-xyz[i,0]; v=y-xyz[i,1]; w=z-xyz[i,2]
        rr=u*u+v*v+w*w
        inv=1./(rr*np.sqrt(rr))
        bx+=(dl[i,1]*w-dl[i,2]*v)*inv
        by+=(dl[i,2]*u-dl[i,0]*w)*inv
        bz+=(dl[i,0]*v-dl[i,1]*u)*inv
    return bx*1.e-7,by*1.e-7,bz*1.e-7


@njit(cache=True)
def multi_b(points,xyz,dl):
    result=np.empty((len(points),3))
    for i in range(len(points)):
        result[i]=point_b(points[i,0],points[i,1],points[i,2],xyz,dl)
    return result


@njit(cache=True)
def rhs(phi,r,z,xyz,dl):
    c=np.cos(phi); s=np.sin(phi)
    bx,by,bz=point_b(r*c,r*s,z,xyz,dl)
    scale=r/(-s*bx+c*by)
    return scale*(c*bx+s*by),scale*bz


@njit(cache=True)
def track(r,z,phi0,turns,steps,xyz,dl,direction=1):
    h=direction*2*np.pi/steps
    out=np.zeros((turns*steps+1,2))
    out[0]=np.array((r,z))
    for i in range(turns*steps):
        phi=phi0+i*h
        a,b=rhs(phi,r,z,xyz,dl)
        c,d=rhs(phi+h/2,r+h*a/2,z+h*b/2,xyz,dl)
        e,f=rhs(phi+h/2,r+h*c/2,z+h*d/2,xyz,dl)
        g,k=rhs(phi+h,r+h*e,z+h*f,xyz,dl)
        r+=h*(a+2*c+2*e+g)/6
        z+=h*(b+2*d+2*f+k)/6
        out[i+1]=np.array((r,z))
    return out


def pack(p,v,i):
    return np.ascontiguousarray(p.reshape(-1,3)),np.ascontiguousarray((v*i[:,None,None]).reshape(-1,3))


def trace0():
    p,v,i=public_coils()
    r0,z0=axis(0.)
    print("axis",r0,z0,"i",i)
    xyz,dl=pack(p,v,i)
    for dx in [0.,.04,.08,.12,.16]:
        x=track(r0+dx,z0,0.,40,96,xyz,dl)
        sec=x[::96]
        ph=np.arange(x.shape[0])*TWOPI/96
        ar,az=axis(ph)
        t=np.unwrap(np.arctan2(x[:,1]-az,x[:,0]-ar))
        print(dx,np.round([sec[:,0].min(),sec[:,0].max(),sec[:,1].min(),sec[:,1].max(), (t[-1]-t[0])/(TWOPI*40)],5), flush=True)


if __name__=="__main__":
    trace0()
