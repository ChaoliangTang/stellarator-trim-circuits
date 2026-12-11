"""Direct invariant-manifold cuts on the 5/12 Poincare section."""
import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np
import pandas as pd
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, root

from experiment import OUT
from geometry import public_coils, track
from validation import magnetic_source


@njit(fastmath=True, cache=True, error_model='numpy')
def tangent(r, z, cs, sn, fil):
    """The original Biot-Savart sum, with contiguous columns for CPU SIMD."""
    x, y = r*cs, r*sn
    bx, by, bz = 0., 0., 0.
    for j in range(fil.shape[1]):
        dx, dy, dz = x-fil[0,j], y-fil[1,j], z-fil[2,j]
        a, b, c = fil[3,j], fil[4,j], fil[5,j]
        dd = dx*dx+dy*dy+dz*dz
        inv = 1./(dd*np.sqrt(dd))
        bx += (b*dz-c*dy)*inv
        by += (c*dx-a*dz)*inv
        bz += (a*dy-b*dx)*inv
    scale = r/(-sn*bx+cs*by)
    return scale*(cs*bx+sn*by), scale*bz


@njit(cache=True)
def return_map(x, n, direction, fil, cs, sn, turns=12):
    r, z = x
    h = direction*2*np.pi/n
    for cycle in range(turns):
        for k in range(n):
            i = 2*k
            ar, az = tangent(r,z,cs[i],direction*sn[i],fil)
            br, bz = tangent(r+h*ar/2,z+h*az/2,cs[i+1],direction*sn[i+1],fil)
            cr, cz = tangent(r+h*br/2,z+h*bz/2,cs[i+1],direction*sn[i+1],fil)
            dr, dz = tangent(r+h*cr,z+h*cz,cs[i+2],direction*sn[i+2],fil)
            r += h*(ar+2*br+2*cr+dr)/6
            z += h*(az+2*bz+2*cz+dz)/6
    return np.array([r,z])


def geometry(case, layout, steps):
    data = np.load(OUT/'fields.npz')
    control = pd.read_csv(OUT/'harmonic_control.csv')
    i = control.index[(control.case==case)&(control.layout==layout)][0]
    amps = np.load(OUT/'harmonic_controls.npz')['physical_currents_At'][i]
    p, v, cur = public_coils()
    p, v = magnetic_source(p+data['shifts'][case,:,None,:], v, cur,
                           data['trim_xyz'], data['trim_dl'], amps)
    points = pd.read_csv(OUT/'harmonic_periodic_points.csv')
    if layout=='untrimmed':
        points = pd.read_csv(OUT/'periodic_points.csv').rename(columns={'steps_per_turn':'steps'})
    points = points[(points.case==case)&(points.layout==layout)&(points.steps==steps)]
    pos = ['R_m','Z_m']
    saddle, center = (None, None)
    if len(points):
        saddle = points.loc[points.Greene_residue<0,pos].to_numpy()[0]
        center = points.loc[points.Greene_residue>0,pos].to_numpy()[0]
    t = np.pi*np.arange(2*steps+1)/steps
    args = (np.ascontiguousarray(np.column_stack((p,v)).T), np.cos(t), np.sin(t))
    return saddle, center, p, v, args


def differential(fn, x, h=1e-6):
    return np.column_stack([(fn(x+h*e)-fn(x-h*e))/(2*h) for e in np.eye(2)])


def locate_points(fn):
    """Radially solve the tangential defect, then solve for its radial zero."""
    import json
    from experiment import surface
    data = np.load(OUT/'fields.npz')
    offset = json.loads((OUT/'periodic_orbit.json').read_text())['offset_m']
    def section(x):
        return np.column_stack((np.hypot(x[:,0],x[:,1]),x[:,2]))
    inner = section(data['X'][0])
    outer = section(surface(.09)[0][0])
    radial = (outer-inner)/.02
    base = inner+(offset-.07)*radial
    phases = np.linspace(0,2*np.pi,len(base)+1)
    def spline(a):
        return CubicSpline(phases,np.vstack((a,a[0])),axis=0,bc_type='periodic')
    sw, dw = spline(base), spline(radial)
    def rz(theta):
        c, d, u = sw(theta), dw(theta), sw(theta,1)
        u = u/np.linalg.norm(u)
        def residual(a):
            x=c+a*d
            return fn(x)-x
        a = brentq(lambda a:u@residual(a),-.012,.012,xtol=9e-14)
        return c+a*d, np.array([u[1],-u[0]])@residual(a)
    phases = np.linspace(-.07,2*np.pi/12+.07,21)
    signs = np.array([rz(t)[1] for t in phases])
    center, saddle = None, None
    for i in np.nonzero(signs[1:]*signs[:-1]<0)[0]:
        th = brentq(lambda t:rz(t)[1],phases[i],phases[i+1],xtol=2e-11)
        point = rz(th)[0]
        residue = (2.-np.trace(differential(fn,point)))/4.
        if 0.<residue<1. and center is None: center = point
        if residue < 0 and saddle is None: saddle = point
        if center is not None and saddle is not None: break
    if center is None or saddle is None:
        raise RuntimeError('No separate elliptic and hyperbolic orbit resolved within scanned phase interval.')
    return saddle, center


def common_cut(case):
    table = pd.read_csv(OUT/'harmonic_periodic_points.csv')
    zz=table[(table.case==case)&(table.steps==384)].groupby('layout').Z_m
    lo, hi = zz.min().max(), zz.max().min()
    if not lo<hi: raise RuntimeError('No common cut interval.')
    return (lo+hi)/2


def write_records(path, records):
    if records:
        temp=path.with_suffix('.part')
        with temp.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=records[0].keys())
            w.writeheader(); w.writerows(records)
        temp.replace(path)


def trace_branch(fn, saddle, center, vec, multiplier, amplitude, cuts):
    """Follow consecutive whole P^12 intersections from the saddle into its lobe."""
    vec = vec/np.linalg.norm(vec)
    if vec[1]*(center[1]-saddle[1])<0:
        vec=-vec
    points = [saddle+amplitude*vec]
    hits={}
    max_steps = min(8000, int(np.ceil(1.6*np.log(.30/amplitude)/np.log(multiplier))))
    for k in range(1,max_steps+1):
        points.append(fn(points[-1]))
        if np.linalg.norm(points[-1]-saddle)>.32: break
        for key, z in cuts.items():
            if key not in hits and (points[-1][1]-z)*(points[-2][1]-z)<=0:
                hits[key]=k
        if len(hits)==len(cuts) and k>=max(hits.values())+2: break
    xy=np.array(points)
    crossings={}
    for key,k in hits.items():
        z=cuts[key]
        s=xy[max(0,k-3):min(len(xy),k+3)]
        if s[-1,1]<s[0,1]: s=s[::-1]
        if len(s)<4 or (np.diff(s[:,1])<=0).any():
            raise RuntimeError('Crossing not bracketed by a locally monotone manifold segment.')
        linear=np.interp(z,s[:,1],s[:,0])
        cubic=float(CubicSpline(s[:,1],s[:,0])(z))
        crossings[key]=(cubic,linear,k)
    return crossings,xy,max_steps


def measure_map(source_xyz, source_dl, saddle_RZ, center_RZ, steps=384,
                direction=1, seed_offsets_m=(20e-6,10e-6), shared_z=None):
    """Shoot one given saddle and measure its incipient lobe in the raw coil field.

    source_xyz has shape (N,3) in metres. source_dl is the corresponding
    current-weighted line quadrature, in A m. Both roots must come from the
    same phi=0 section, physical coil field and forward 12-turn map resolution.
    direction=-1 traces the forward-stable branch; +1 traces the unstable one.
    Returns a diagnostic dictionary, one row per seed and cut, and raw paths
    indexed by seed offset in metres. No files are read or written.
    """
    t=np.pi*np.arange(2*steps+1)/steps
    fil=np.ascontiguousarray(np.column_stack((source_xyz,source_dl)).T)
    args=(fil,np.cos(t),np.sin(t))
    xs,oc=np.asarray(saddle_RZ,dtype=float),np.asarray(center_RZ,dtype=float)
    fn=lambda z:return_map(z,steps,direction,*args)
    pf=lambda z:return_map(z,steps,1,*args)
    check=oc+np.array([.0008,.0004])
    err=np.linalg.norm(fn(check)-track(*check,0.,12,steps,source_xyz,source_dl,direction)[-1])
    ss=xs.copy()
    sol=root(lambda z:fn(z)-z,ss,tol=2e-12,options={'maxfev':60})
    if np.linalg.norm(fn(sol.x)-sol.x)<np.linalg.norm(fn(ss)-ss): ss=sol.x
    closure=np.linalg.norm(fn(ss)-ss)
    if closure>2e-10: raise RuntimeError(f'Failed saddle shooting, closure {closure}')
    vals,vec=np.linalg.eig(differential(fn,ss))
    k=np.argmax(vals.real)
    if not np.isreal(vals).all() or vals[k]<=1: raise RuntimeError('Missing expanding multiplier.')
    mult=float(vals[k].real)
    diag=dict(steps=steps,direction=direction,saddle_R_m=ss[0],saddle_Z_m=ss[1],
              forward_saddle_shift_m=np.linalg.norm(ss-xs),center_R_m=oc[0],center_Z_m=oc[1],
              center_forward_closure_m=np.linalg.norm(pf(oc)-oc),closure_m=closure,
              multiplier=mult,scalar_map_difference_m=err)
    cuts={'center':oc[1]}
    if shared_z is not None and min(ss[1],oc[1])<shared_z<max(ss[1],oc[1]): cuts['shared']=shared_z
    rows=[];paths={}
    for amp in seed_offsets_m:
        hit,seq,limit=trace_branch(fn,ss,oc,vec[:,k].real,mult,amp,cuts)
        paths[amp]=seq
        for key,z in cuts.items():
            rr,linear,iterate=hit.get(key,(np.nan,np.nan,-1))
            rows.append(dict(steps=steps,seed_um=round(amp*1e6),direction=direction,
                        cut=key,Z_cut_m=z,center_R_m=oc[0],R_cut_m=rr,
                        linear_R_cut_m=linear,iterate=iterate,iterations=len(seq)-1,limit=limit))
    return diag,rows,paths


def evaluate(job):
    case,layout=job
    common=common_cut(case)
    rows=[];paths=[];shoots=[]
    prefix=OUT/f'island_{case}_{layout}'
    for n,amplitudes in [(192,[20e-6]),(384,[20e-6,10e-6])]:
        xs,oc,p,v,args=geometry(case,layout,n)
        pf=lambda z:return_map(z,n,1,*args)
        if xs is None: xs,oc=locate_points(pf)
        for direct in [1,-1]:
            try:
                diag, crossings, sequences=measure_map(p,v,xs,oc,n,direct,amplitudes,common)
            except RuntimeError as exc:
                write_records(Path(str(prefix)+'_failure.csv'),[dict(case=case,layout=layout,steps=n,
                              direction=direct,reason=str(exc))])
                print(case,layout,'unresolved',exc,flush=True)
                return case,layout
            shoots.append(dict(case=case,layout=layout,**diag))
            rows.extend(dict(case=case,layout=layout,**cross) for cross in crossings)
            if n==384:
                for i,(r,z) in enumerate(sequences[10e-6]):
                    paths.append(dict(case=case,layout=layout,direction=direct,k=i,R_m=r,Z_m=z))
            write_records(Path(str(prefix)+'_crossings.csv'),rows)
            write_records(Path(str(prefix)+'_shooting.csv'),shoots)
            print(case,layout,n,direct,'completed',flush=True)
    write_records(Path(str(prefix)+'_paths.csv'),paths)
    return case,layout


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    tables=[pd.read_csv(p) for p in sorted(OUT.glob('island_*_crossings.csv'))]
    if not tables: raise RuntimeError('Missing completed manifold runs.')
    source=pd.concat(tables,ignore_index=True)
    results=[]
    for (case,layout),data in source.groupby(['case','layout']):
        completed=(OUT/f'island_{case}_{layout}_paths.csv').is_file()
        for cut in ['center','shared']:
            for n,seed in [(192,20),(384,20),(384,10)]:
                grp=data[(data.cut==cut)&(data.steps==n)&(data.seed_um==seed)]
                r=grp.R_cut_m.to_numpy()
                linear=grp.linear_R_cut_m.to_numpy()
                if set(grp.direction)=={-1,1} and np.isfinite(r).all(): status='resolved'
                elif len(grp): status='only one branch resolved'
                elif not completed: status='not measured after reverse saddle failure'
                else: status='cut outside initial saddle-to-center interval'
                row=dict(case=case,layout=layout,cut=cut,steps=n,seed_um=seed,availability=status,
                         Z_cut_m=grp.Z_cut_m.iloc[0] if len(grp) else np.nan,
                         R_center_m=grp.center_R_m.iloc[0] if len(grp) else np.nan)
                if status=='resolved':
                    center=row['R_center_m']
                    row.update(R_left_m=np.min(r),R_right_m=np.max(r),
                               spans_O_R=(min(r)<center<max(r)) if cut=='center' else None,
                               separation_mm=1000*(max(r)-min(r)),
                               linear_separation_mm=1000*(max(linear)-min(linear)))
                results.append(row)
    summary=pd.DataFrame(results)
    summary.to_csv(OUT/'island_separations.csv',index=False)
    finest=summary.query('steps==384 & seed_um==10 & cut=="center" & availability=="resolved"').set_index(['case','layout'])
    if not finest.spans_O_R.all(): raise ValueError('A centered cut does not enclose the elliptic point.')
    contrasts=[]
    for (case,cut),part in summary.groupby(['case','cut']):
        d=part.query('steps==384 & seed_um==10').set_index('layout').separation_mm
        for name in d.index:
            a=part[part.layout==name].set_index(['steps','seed_um'])
            finest_value=d[name]
            contrasts.append(dict(case=case,cut=cut,layout=name,width_mm=finest_value,
                availability=a.loc[(384,10),'availability'],
                fixed_cut_Z_m=a.loc[(384,10),'Z_cut_m'],
                temporal_difference_um=1000*(a.loc[(384,20),'separation_mm']-a.loc[(192,20),'separation_mm']),
                launch_difference_um=1000*(a.loc[(384,10),'separation_mm']-a.loc[(384,20),'separation_mm']),
                linear_interpolation_difference_um=1000*(a.loc[(384,10),'linear_separation_mm']-finest_value),
                joint_over_this=d['joint8']/finest_value))
    pd.DataFrame(contrasts).to_csv(OUT/'island_comparison.csv',index=False)
    fig,axs=plt.subplots(1,3,figsize=(10.2,3.25),layout='constrained',
                         gridspec_kw={'width_ratios':[1,1,1.25]})
    colors={1:'#246a78',-1:'#c26937'}
    for ax,layout,title in zip(axs[:2],('joint8','harmonic8'),
                               ('(a)  Surface + return','(b)  With harmonics')):
        path=pd.read_csv(OUT/f'island_2_{layout}_paths.csv')
        shoot=pd.read_csv(OUT/f'island_2_{layout}_shooting.csv').query('steps==384 & direction==1').iloc[0]
        r=finest.loc[(2,layout)]; s=summary.query('case==2 & layout==@layout & cut=="shared" & steps==384 & seed_um==10').iloc[0]
        for direction,piece in path.groupby('direction'):
            ax.plot(piece.R_m,piece.Z_m,color=colors[direction],lw=1.65)
        ax.hlines(r.Z_cut_m,r.R_left_m,r.R_right_m,lw=1.2,color='#202833')
        ax.hlines(s.Z_cut_m,s.R_left_m,s.R_right_m,lw=1.2,linestyle=':',color='#202833')
        ax.scatter(shoot.center_R_m,shoot.center_Z_m,color='k',s=18,zorder=3)
        ax.scatter(shoot.saddle_R_m,shoot.saddle_Z_m,color='k',marker='x',s=28,zorder=3)
        ax.set(title=title,xlabel='R (m)',xlim=(1.2812,1.2933),ylim=(-.006,.084))
        ax.ticklabel_format(axis='x',useOffset=False)
    axs[0].set_ylabel('Z (m)')
    axs[0].legend(handles=[Line2D([0],[0],color=colors[d],label=l) for d,l in [(1,'Unstable'),(-1,'Stable')]],
                  loc='lower left',frameon=False,fontsize=7)
    ax=axs[2]
    palette={'untrimmed':'#69717b','joint8':'#246a78','harmonic8':'#c26937'}
    for j,layout in enumerate(['untrimmed','joint8','harmonic8']):
        subset=finest.xs(layout,level='layout').sort_index()
        x=np.array([[0,2,11].index(c) for c in subset.index])+(j-1)*.16
        ax.scatter(x,subset.separation_mm,color=palette[layout],s=35,marker=['x','o','D'][j],
                   label=['Untrimmed','Surface + return','With harmonics'][j])
    ax.set(title='(c)  Cuts through elliptic points',ylabel='Branch separation (mm)',
           xlabel='Displacement realization',xticks=[0,1,2],xticklabels=['0','2','11'],yscale='log')
    ax.set_yticks([.2,.5,1,2,5],labels=['0.2','0.5','1','2','5'])
    ax.grid(axis='y',alpha=.2)
    ax.legend(frameon=False,fontsize=7,loc='best')
    for ax in axs:
        ax.title.set_fontsize(10)
        ax.tick_params(labelsize=8)
    fig.savefig(OUT.parent/'figures/island_cuts.png',dpi=220,bbox_inches='tight')
    plt.close(fig)


def check_source_quadrature():
    """Double filament quadrature and check the published map, at fixed points and on the cut."""
    from scipy.signal import resample
    dat=np.load(OUT/'fields.npz')
    table=pd.read_csv(OUT/'harmonic_control.csv')
    currents=np.load(OUT/'harmonic_controls.npz')['physical_currents_At']
    trims=dat['trim_xyz']
    n_trim=trims.shape[1]
    trim_p=resample(trims,2*n_trim,axis=1)
    # The weights in trim_dl already include the original quadrature step.
    trim_v=resample(dat['trim_dl'],2*n_trim,axis=1)/2
    main_p,main_v,main_I=public_coils(192)
    n=384
    a=np.pi*np.arange(2*n+1)/n
    ang=(np.cos(a),np.sin(a))
    rows=[]
    for file in sorted(OUT.glob('island_*_shooting.csv')):
        available=pd.read_csv(file).query('steps==384 & direction==1')
        if available.empty: continue
        pts=available.iloc[0]
        case=int(pts['case']); name=pts.layout
        idx=table.index[(table.case==case)&(table.layout==name)][0]
        pf,vf=magnetic_source(main_p+dat['shifts'][case,:,None,:],main_v,main_I,trim_p,trim_v,currents[idx])
        fine=np.ascontiguousarray(np.column_stack((pf,vf)).T)
        _,_,_,_,coarse=geometry(case,name,n)
        cuts=pd.read_csv(OUT/f'island_{case}_{name}_crossings.csv').query('cut=="center" & steps==384 & seed_um==10')
        positions=[('elliptic',np.array([pts.center_R_m,pts.center_Z_m])),
                   ('hyperbolic',np.array([pts.saddle_R_m,pts.saddle_Z_m]))]
        positions.extend((f'crossing_{int(v.direction)}',np.array([v.R_cut_m,v.Z_cut_m])) for _,v in cuts.iterrows())
        for role,point in positions:
            reference=return_map(point,n,1,*coarse)
            improved=return_map(point,n,1,fine,*ang)
            lower=np.inf
            if role in ('elliptic','hyperbolic'):
                cur=point.copy()
                for i in range(1,12):
                    cur=return_map(cur,n,1,*coarse,1)
                    lower=min(lower,np.linalg.norm(cur-point))
            rows.append(dict(case=case,layout=name,position=role,
                map_difference_m=np.linalg.norm(improved-reference),
                initial_R_m=point[0],initial_Z_m=point[1],
                min_lower_period_return_m=lower if np.isfinite(lower) else None))
    write_records(OUT/'island_source_quadrature.csv',rows)


def probe_failure():
    """Inspect the secondary bracketed reverse saddle of the weak untrimmed case."""
    n=192
    old=pd.read_csv(OUT/'island_0_untrimmed_shooting.csv').iloc[0]
    _,_,_,_,args=geometry(0,'untrimmed',n)
    fn=lambda z:return_map(z,n,-1,*args)
    saddle,_=locate_points(fn)
    forward=np.array([old.saddle_R_m,old.saddle_Z_m])
    write_records(OUT/'island_0_untrimmed_reverse_probe.csv',[dict(
        case=0,layout='untrimmed',steps=n,R_m=saddle[0],Z_m=saddle[1],
        closure_m=np.linalg.norm(fn(saddle)-saddle),shift_from_forward_m=np.linalg.norm(saddle-forward))])


def bench():
    for n in [192,384]:
        x, o, p, v, args = geometry(2,'joint8',n)
        return_map(x,n,1,*args)
        start = time.perf_counter()
        good = return_map(o,n,1,*args)
        print('steps',n,'one twelve-turn map seconds',time.perf_counter()-start,flush=True)
        for direction in [-1,1]:
            seed=o+np.array([.001,.0004])
            a = return_map(seed,n,direction,*args)
            b = track(*seed,0.,12,n,p,v,direction)[-1]
            print('scalar/SIMD difference',direction,np.linalg.norm(a-b),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--bench',action='store_true')
    parser.add_argument('--report',action='store_true')
    parser.add_argument('--check-source',action='store_true')
    parser.add_argument('--probe-failure',action='store_true')
    parser.add_argument('--workers',type=int,choices=[1,2,3],default=3)
    parser.add_argument('--cases',nargs='+',type=int,default=[2,0,11])
    parser.add_argument('--layouts',nargs='+',default=['joint8','harmonic8','untrimmed'])
    arg=parser.parse_args()
    if arg.bench: bench()
    elif arg.report: report()
    elif arg.check_source: check_source_quadrature()
    elif arg.probe_failure: probe_failure()
    else:
        jobs=[(case,layout) for case in arg.cases for layout in arg.layouts]
        with ProcessPoolExecutor(arg.workers) as pool:
            for j in pool.map(evaluate,jobs): print('completed',j,flush=True)
