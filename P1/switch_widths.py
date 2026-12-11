"""Measure matched-switch separations on an O-point cut and a shared physical cut."""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from experiment import OUT,write_csv
from geometry import public_coils
from island_experiment import measure_map
from validation import magnetic_source


def measure(job):
    case,arm=job
    prefix='switch_'+arm.split('_')[0] if '_' in arm else 'switch'
    points=pd.read_csv(OUT/(prefix+'_orbits.csv'))
    controls=np.load(OUT/(prefix+'_currents.npz'))
    case_rows=points[(points.case==case)&(points.steps==384)]
    spans=[(g.Z_m.min(),g.Z_m.max()) for _,g in case_rows.groupby('arm')]
    low,high=max(s[0] for s in spans),min(s[1] for s in spans)
    shared=(low+high)/2 if high>low else None
    dat=np.load(OUT/'fields.npz')
    current=controls['currents_At'][(controls['case']==case)&(controls['arm']==arm)][0]
    p,v,i=public_coils()
    xyz,dl=magnetic_source(p+dat['shifts'][case,:,None,:],v,i,dat['trim_xyz'],dat['trim_dl'],current)
    results=[]
    for n,amps in [(192,(20.e-6,)),(384,(10.e-6,20.e-6) if case==2 else (10.e-6,))]:
        g=points[(points.case==case)&(points.arm==arm)&(points.steps==n)]
        center=g.loc[g.orbit=='elliptic',['R_m','Z_m']].to_numpy()[0]
        saddle=g.loc[g.orbit=='hyperbolic',['R_m','Z_m']].to_numpy()[0]
        for direct in (1,-1):
            diag,crossings,_=measure_map(xyz,dl,saddle,center,n,direct,amps,shared)
            for cross in crossings:
                results.append(dict(case=case,arm=arm,**cross,saddle_shift_m=diag['forward_saddle_shift_m'],
                                    scalar_difference_m=diag['scalar_map_difference_m']))
    print('width',case,arm,flush=True)
    return results


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=3)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--sham',action='store_true')
    group.add_argument('--exact',action='store_true')
    args=ap.parse_args()
    label='sham' if args.sham else 'exact' if args.exact else ''
    cases=(2,) if label else (2,0,11)
    arms=[label+'_'+arm if label else arm for arm in ('minus','plus')]
    jobs=[(c,a) for c in cases for a in arms]
    with ProcessPoolExecutor(args.workers) as pool:
        rows=[r for group in pool.map(measure,jobs) for r in group]
    prefix='switch_'+label if label else 'switch'
    write_csv(prefix+'_widths.csv',rows)
