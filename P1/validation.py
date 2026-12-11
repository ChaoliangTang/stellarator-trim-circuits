"""Independent field and magnetic-line tests; no fitting uses these trajectories."""
import json
import numpy as np
from scipy.signal import resample
from scipy.spatial import cKDTree
from experiment import OUT, NTHETA, BASE, axis, cyl, make_trims, pack, public_coils, surface, track, write_csv, columns, odd


def signed_distance(points, curve):
    dense=resample(curve,4096,axis=0)
    closest=cKDTree(dense).query(points)[1]
    tang=dense[(closest+1)%len(dense)]-dense[(closest-1)%len(dense)]
    unit=np.column_stack((tang[:,1],-tang[:,0]))
    unit/=np.linalg.norm(unit,axis=1)[:,None]
    return np.sum((points-dense[closest])*unit,axis=1)


def magnetic_source(pp,vv,ii,pt,vt,I):
    p,d=pack(pp,vv,ii)
    if np.any(I):
        tp,td=pack(pt,vt,I)
        p=np.concatenate((p,tp));d=np.concatenate((d,td))
    return np.ascontiguousarray(p),np.ascontiguousarray(d)


def startpoints(X,kind):
    # Both periods, four poloidal seeds per section with a poloidal offset.
    for ip in [0,len(X)//2]:
        phi=2*np.pi*ip/len(X)
        plane=np.column_stack((np.hypot(X[ip,:,0],X[ip,:,1]),X[ip,:,2]))
        for theta in 1+np.arange(4)*(len(plane)//4):
            yield ip,theta,phi,plane,plane[theta]


def validation():
    f=np.load(OUT/"fields.npz")
    design=json.loads((OUT/"design.json").read_text())
    chosen=design["display_case"];m=design["pair_count"]
    pp,vv,ii=public_coils(96)
    pt,vt=f["trim_xyz"],f["trim_dl"]
    sources=[('untrimmed',None),('series',0),('split8',1),('split_all',2)]
    curves=[('fitted',f['X'])]
    internal,_,_,inside_fit=surface(.045)
    curves.append(('inner',internal))
    truth=pack(pp,vv,ii)
    rows=[];hits={}
    for label,X in curves:
        for ip,it,phi,curve,start in startpoints(X,label):
            hist=track(*start,phi,8,96,*truth)[::96]
            hits[(label,ip,it)]=hist
    # All full-turn comparisons inspect exact fields directly, not a surrogate normal-field map.
    # First 12 test draws are prespecified. The median-RMS illustrative draw is traced longer.
    selected=sorted(set(list(range(12))+[chosen]))
    for case in selected:
        p=pp+f['shifts'][case,:,None,:]
        turns=8 if case==chosen else 2
        for label,idx in sources:
            current=(np.zeros(len(pt)) if idx is None else f['currents'][idx,case])
            xyz,dl=magnetic_source(p,vv,ii,pt,vt,current)
            for layer,X in curves:
                for ip,it,phi,curve,start in startpoints(X,layer):
                    ref=hits[(layer,ip,it)][1:turns+1]
                    hist=track(*start,phi,turns,96,xyz,dl)[96::96]
                    dist=signed_distance(hist,curve)-signed_distance(ref,curve)
                    for t in range(turns):
                        rows.append(dict(case=case,layout=label,surface=layer,phi_section=ip,
                            poloidal_seed=it,turn=t+1,normal_displacement_mm=dist[t]*1000.,
                            endpoint_error_mm=np.linalg.norm(hist[t]-ref[t])*1000.,
                            R=hist[t,0],Z=hist[t,1]))
        print("traced case",case,flush=True)
    write_csv("fieldlines.csv",rows)
    # Convergence: repeat all representative two-turn comparisons at twice the time resolution.
    quadrature=[]; p=pp+f['shifts'][chosen,:,None,:]
    for label,idx in sources:
        current=(np.zeros(len(pt)) if idx is None else f['currents'][idx,chosen])
        xyz,dl=magnetic_source(p,vv,ii,pt,vt,current)
        for layer,X in curves:
            for ip,it,phi,curve,start in startpoints(X,layer):
                low=track(*start,phi,2,96,xyz,dl)[96::96]
                high=track(*start,phi,2,192,xyz,dl)[192::192]
                quadrature.append(np.linalg.norm(high-low,axis=1)*1000)
    # Re-evaluate the fixed layouts, currents, and all test perturbations on an independent grid.
    XX,NN,WW,fit=surface(.07,nphi=144,ntheta=72,steps=288,turns=180,nq=144)
    x=XX.reshape(-1,3); n=NN.reshape(-1,3);w=np.sqrt(WW.ravel()/WW.sum())
    p2,v2,i2=public_coils(144)
    tu=np.arange(96)/96*2*np.pi
    C0=pt.mean(axis=1)
    e=pt[:,0]-C0
    g=pt[:,len(pt[0])//4]-C0
    pts=C0[:,None,:]+np.cos(tu)[None,:,None]*e[:,None,:]+np.sin(tu)[None,:,None]*g[:,None,:]
    dl2=2*np.pi/96*(-np.sin(tu)[None,:,None]*e[:,None,:]+np.cos(tu)[None,:,None]*g[:,None,:])
    A=columns(x,n,pts,dl2,np.ones(len(pt)))*w[:,None]
    y0=columns(x,n,p2,v2,i2).sum(axis=1)
    gridrows=[]
    for case,s in enumerate(f['shifts']):
        y=(columns(x,n,p2+s[:,None,:],v2,i2).sum(axis=1)-y0)*w
        for lbl,idx in sources[1:]:
            val=y+A@f['currents'][idx,case]
            gridrows.append(dict(case=case,layout=lbl,total_ratio=np.linalg.norm(val)/np.linalg.norm(y),
                                 odd_ratio=np.linalg.norm(odd(val))/np.linalg.norm(odd(y))))
    write_csv('refined_fields.csv',gridrows)
    # Wire separations with dense points. Return sampled nearest approaches, not certified bounds.
    mtree=cKDTree(public_coils(512)[0].reshape(-1,3))
    rr=np.arange(256)/256*2*np.pi
    pts=C0[:,None,:]+np.cos(rr)[None,:,None]*e[:,None,:]+np.sin(rr)[None,:,None]*g[:,None,:]
    gapmain=float(mtree.query(pts.reshape(-1,3))[0].min())
    gtrim=min(cKDTree(pts[k]).query(pts[:k].reshape(-1,3))[0].min() for k in range(1,len(pts)))
    gapmon=float(cKDTree(XX.reshape(-1,3)).query(pts.reshape(-1,3))[0].min())
    diagnostics=dict(inner_fit_rms_m=inside_fit,refined_fit_rms_m=fit,
         refined_nominal_normal_rms_uT=np.linalg.norm(y0*w)*1.e6,
         step_doubling_max_endpoint_mm=float(np.max(quadrature)),
         step_doubling_rms_endpoint_mm=float(np.sqrt(np.mean(np.square(quadrature)))),
         min_trim_main_sampled_m=gapmain,min_trim_trim_sampled_m=float(gtrim),
         min_trim_surface_sampled_m=gapmon)
    (OUT/'validation.json').write_text(json.dumps(diagnostics,indent=2))
    print(diagnostics,flush=True)


if __name__=="__main__":
    validation()
