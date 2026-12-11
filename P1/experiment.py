"""Run full-torus correction benchmark and archive numerical observables.

Recompute: python experiment.py; python validation.py; python figures.py.
Lengths are metres, currents are ampere-turns, magnetic fields are tesla.
"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear, minimize_scalar
from scipy.spatial import cKDTree
from geometry import BASE, TWOPI, axis, cyl, multi_b, pack, public_coils, track

OUT=BASE/"results"
OUT.mkdir(exist_ok=True)
NPHI, NTHETA = 96, 48
SIGMA = .001


def surface(dx, nphi=NPHI, ntheta=NTHETA, steps=192, turns=160, nq=96):
    """Fit R and Z in a straight-field-line phase recovered from a long vacuum trace."""
    assert steps % nphi == 0 and nphi%2==0
    pp,vv,ii=public_coils(nq)
    xyz,dl=pack(pp,vv,ii)
    ar,az=axis(0.)
    orbit=track(ar+dx,az,0.,turns,steps,xyz,dl)[:-1].reshape(turns,steps,2)
    sample=orbit[:,::steps//nphi]
    phi=TWOPI*np.arange(nphi)/nphi
    theta=TWOPI*np.arange(ntheta)/ntheta
    ra,za=axis(phi)
    mode_spectrum=np.abs(np.fft.rfft(sample[:,0,1]-np.mean(sample[:,0,1])))
    estimate=int(np.argmax(mode_spectrum[1:])+1)/turns
    # Recover the continuous rotation number by harmonic regression of the first section.
    order=12
    modes=np.arange(1,order+1)
    def basis(t):
        return np.column_stack((np.ones_like(t),np.cos(t[:,None]*modes),np.sin(t[:,None]*modes)))
    periods=np.arange(turns)
    def error(iota):
        b=basis(TWOPI*iota*np.arange(2*turns)/2)
        obs=sample[:,[0,nphi//2],:].reshape(2*turns,2)
        return np.mean((b@np.linalg.lstsq(b,obs,rcond=None)[0]-obs)**2)
    grid=np.linspace(estimate-.8/turns,estimate+.8/turns,41)
    best=np.argmin([error(trial) for trial in grid])
    lo,hi=grid[max(0,best-1)],grid[min(40,best+1)]
    iota=minimize_scalar(error,method='bounded',bounds=(lo,hi),options={'xatol':1e-13}).x
    fiterr=[]; coords=[]
    for k in range(nphi//2):
        p=np.r_[periods+k/nphi,periods+k/nphi+.5]
        xx=basis(TWOPI*iota*p)
        y=np.concatenate((sample[:,k,:],sample[:,k+nphi//2,:]))
        coef=np.linalg.lstsq(xx,y,rcond=None)[0]
        fiterr.extend((xx@coef-y).ravel())
        coords.append(basis(theta)@coef)
    rrzz=np.array(coords+coords)
    R,Z=rrzz[:,:,0],rrzz[:,:,1]
    X=cyl(R,Z,phi[:,None])
    def derivative(y,dim):
        n=y.shape[dim]
        freq=np.fft.fftfreq(n,1/n)
        shape=[1]*y.ndim;shape[dim]=n
        return np.fft.ifft(np.fft.fft(y,axis=dim)*1j*freq.reshape(shape),axis=dim).real
    tangent=np.cross(derivative(X,0),derivative(X,1))
    area=np.linalg.norm(tangent,axis=2)
    normal=tangent/area[:,:,None]
    if np.sum(normal*(X-cyl(ra[:,None],za[:,None],phi[:,None])))<0:
        normal*=-1
    return X,normal,area,float(np.sqrt(np.mean(np.square(fiterr))))


def make_trims(X,N, main, nq=48):
    """Populate tangent circular windings, rejecting filament distances below 15 mm."""
    pts=[]; diffs=[]; ids=[]
    t=TWOPI*np.arange(nq)/nq
    radius=.065
    # Dense main-coil sampling and pairwise distance checks are layout filters, not pack models.
    main_tree=cKDTree(main.reshape(-1,3))
    for ip in range(0,NPHI//2,NPHI//16):
        for it in range(0,NTHETA,NTHETA//8):
            normal=N[ip,it]
            centre=X[ip,it]+.14*normal
            seed=np.array([0.,0.,1.])
            e=np.cross(normal,seed)
            if np.linalg.norm(e)<1e-3:
                e=np.cross(normal,np.array([1.,0.,0.]))
            e/=np.linalg.norm(e)
            f=np.cross(normal,e)
            points=centre+radius*(np.cos(t[:,None])*e+np.sin(t[:,None])*f)
            vel=TWOPI/nq*radius*(-np.sin(t[:,None])*e+np.cos(t[:,None])*f)
            second=points*[-1,-1,1]
            both=np.concatenate((points,second))
            if main_tree.query(both)[0].min()<.018:
                continue
            if pts:
                other=np.concatenate(pts)
                if cKDTree(np.concatenate((other,other*[-1,-1,1]))).query(both)[0].min()<.018:
                    continue
            pts.append(points);diffs.append(vel);ids.append([ip,it])
    pp=np.array(pts);vv=np.array(diffs)
    return np.concatenate((pp,pp*[-1,-1,1])),np.concatenate((vv,vv*[-1,-1,1])),ids


def columns(x,n,pp,vv,ii):
    return np.array([np.sum(n*multi_b(x,p,i*v),axis=1) for p,v,i in zip(pp,vv,ii)]).T.copy()


def data_fields(x,n,pp,vv,ii,step=1e-4):
    cols=[]
    for p,v,i in zip(pp,vv,ii):
        for d in np.eye(3):
            a=multi_b(x,p+step*d,v*i)
            b=multi_b(x,p-step*d,v*i)
            cols.append(np.sum(n*(a-b),axis=1)/(2*step))
    return np.array(cols).T.copy()


def odd(Y):
    return .5*(Y-np.roll(Y,Y.shape[0]//2,axis=0))


def select_order(A,E):
    """Greedy covariance capture in odd circuit subspace for isotropic coil translations."""
    m=A.shape[1]//2
    atom=A[:,:m]-A[:,m:]
    residual=atom.copy()
    order=[]
    for _ in range(m):
        length=np.linalg.norm(residual,axis=0)
        unit=residual/np.maximum(length,1e-28)
        score=np.sum((unit.T@E)**2,axis=1)
        score[order]=-np.inf
        j=int(np.argmax(score)); order.append(j)
        u=unit[:,j]
        residual-=u[:,None]*(u@residual)[None,:]
    return order


def circuits(m,ids):
    groups=[]; ids=set(ids)
    for k in range(m):
        if k in ids:
            groups.extend([[k],[m+k]])
        else:
            groups.append([k,m+k])
    C=np.zeros((2*m,len(groups)))
    for col,g in enumerate(groups): C[g,col]=1.
    return C


def solve(C,A,y,cap,merit=False):
    D=A@C
    # Scale tesla to millitesla and current to kA for a dimensionless numerical solve.
    sol=lsq_linear(D*1e6,-y*1000,bounds=(-cap/1000,cap/1000),
                   method="bvls",tol=1e-11,max_iter=300)
    if not sol.success:
        raise RuntimeError(sol.message)
    return C@(1000*sol.x)


def write_csv(filename, rows):
    with (OUT/filename).open('w',newline='',encoding='utf8') as fp:
        writer=csv.DictWriter(fp,fieldnames=rows[0].keys())
        writer.writeheader();writer.writerows(rows)


def main():
    pp,vv,ii=public_coils()
    xg,ng,wg,fit=surface(.070)
    x=np.ascontiguousarray(xg.reshape(-1,3));normal=np.ascontiguousarray(ng.reshape(-1,3))
    area=wg.ravel()
    weight=np.sqrt(area/area.sum())
    ptrim,vtrim,ids=make_trims(xg,ng,public_coils(512)[0])
    m=len(ids);print("pairs",m,"fit m",fit,flush=True)
    Ab=columns(x,normal,ptrim,vtrim,np.ones(2*m))
    A=Ab*weight[:,None]
    Eb=data_fields(x,normal,pp,vv,ii)
    E=Eb*weight[:,None]
    order=select_order(A,E)
    print("selection",order,flush=True)
    rng=np.random.default_rng(40517)
    shifts=rng.normal(0,SIGMA,(32,16,3))
    nominal=columns(x,normal,pp,vv,ii).sum(axis=1)
    yall=[]
    # Exact translated coil fields are used for testing; derivatives enter selection only.
    for shift in shifts:
        yall.append((columns(x,normal,pp+shift[:,None,:],vv,ii).sum(axis=1)-nominal)*weight)
    rows=[];yall=np.array(yall)
    clean=np.array(yall[0])
    caps=[250.,1000.,4000.]
    kvals=sorted(set([0,2,4,8,16,32,m]))
    cases={}
    complete_currents=[]
    for k in kvals:
        C=circuits(m,order[:k])
        for cap in caps:
            for j,y in enumerate(yall):
                current=solve(C,A,y,cap)
                complete_currents.append(current)
                post=y+A@current
                ref=np.linalg.norm(y); refodd=np.linalg.norm(odd(y))
                rows.append(dict(nsplit=k,cap_At=cap,case=j,base_uT=ref*1e6,
                                 corrected_uT=np.linalg.norm(post)*1e6,
                                 total_ratio=np.linalg.norm(post)/ref,
                                 odd_ratio=np.linalg.norm(odd(post))/refodd,
                                 odd_floor=refodd/ref,max_At=np.abs(current).max(),
                                 rms_At=np.linalg.norm(current)/np.sqrt(2*m)))
                if (k in [0,8,m] and cap==1000.):
                    cases[(k,j)]=current
        print("split completed",k,flush=True)
    # Compare the analytic ranking against seeded random splitting at the same count.
    random_rows=[]
    rand=np.random.default_rng(702251)
    for layout in range(16):
        selected=list(rand.choice(m,8,replace=False))
        C=circuits(m,selected)
        for j,y in enumerate(yall):
            post=y+A@solve(C,A,y,1000.)
            random_rows.append(dict(layout=layout,case=j,total_ratio=np.linalg.norm(post)/np.linalg.norm(y),
                                    odd_ratio=np.linalg.norm(odd(post))/np.linalg.norm(odd(y))))
    write_csv('correction.csv',rows)
    np.savez_compressed(OUT/'correction_currents.npz',physical_currents_At=np.array(complete_currents))
    write_csv('random_layouts.csv',random_rows)
    currents=np.array([[cases[(k,j)] for j in range(len(yall))] for k in (0,8,m)])
    # Select an illustrative case by prespecified median uncorrected RMS error.
    chosen=int(np.argsort(np.linalg.norm(yall,axis=1))[len(yall)//2])
    met=dict(surface_fit_rms_m=fit,base_normal_rms_uT=np.linalg.norm(weight*nominal)*1e6,
             pair_count=m,pairs_grid_index=ids,split_order=order,display_case=chosen,
             floor_identity_error=float(np.max(np.abs(odd(A@circuits(m,[]))))),
             translation_linear_relative_error=(np.linalg.norm(yall-shifts.reshape(len(yall),-1)@E.T,axis=1)/np.linalg.norm(yall,axis=1)).tolist(),
             sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((BASE/"input").iterdir())})
    z=np.array([row['total_ratio'] for row in rows if row['nsplit']==0 and row['cap_At']==1000])
    s=np.array([row['total_ratio'] for row in rows if row['nsplit']==8 and row['cap_At']==1000])
    boot=np.random.default_rng(3191).integers(0,len(z),(20000,len(z)))
    met['series_minus_8split_paired_median_bootstrap_95']=np.percentile(np.median((z-s)[boot],axis=1),[2.5,50,97.5]).tolist()
    (OUT/"design.json").write_text(json.dumps(met,indent=2))
    np.savez_compressed(OUT/"fields.npz",X=xg,N=ng,area=wg,trim_xyz=ptrim,trim_dl=vtrim,
                        A=A,E=E,y=yall,shifts=shifts,currents=currents)
    print(met['display_case'],met['base_normal_rms_uT'],flush=True)


if __name__=="__main__":
    main()
