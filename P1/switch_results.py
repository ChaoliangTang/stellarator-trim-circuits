"""Summarize matched-current validation from the archived direct solves and draw figure 7."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment import OUT

FIG = Path(__file__).resolve().parent/'figures'


def branch_separations(name):
    frame=pd.read_csv(OUT/(name+'_widths.csv'))
    g=frame[(frame.steps==384)&(frame.seed_um==10)]
    left=g[g.direction==-1].set_index(['case','arm','cut'])
    right=g[g.direction==1].set_index(['case','arm','cut'])
    return (left.R_cut_m-right.R_cut_m).abs().mul(1e3)


def summarize():
    rows=[]
    for name,folder in [('active','switch'),('control','switch_sham'),('calibrated','switch_exact')]:
        if not (OUT/(folder+'_orbits.csv')).is_file(): continue
        design=pd.read_csv(OUT/(folder+'_design.csv'))
        if 'steps' in design: design=design[design.steps==384]
        field=pd.read_csv(OUT/(folder+'_validation.csv'))
        fluxfile={'switch':'switch','switch_sham':'sham','switch_exact':'exact'}[folder]
        flux=pd.read_csv(OUT/('ribbon_flux_'+fluxfile+'.csv'))
        flux=flux[(flux.steps==384)&(flux.gauss_order==8)]
        widths=(branch_separations(folder) if (OUT/(folder+'_widths.csv')).exists() else None)
        for case,group in flux.groupby('case'):
            ab=sorted(group.layout)
            for arm in ab:
                f=field[(field.case==case)&(field.arm==arm)].iloc[0]
                a=group[group.layout==arm].iloc[0]
                d=design[(design.case==case)&(design.arm==arm)].iloc[0]
                rows.append(dict(protocol=name,case=case,arm=arm,surface_rms_uT=f.surface_rms_uT,
                                 sum_squared_At2=d.sum_squared_At2,peak_At=d.peak_At if 'peak_At' in d else d.max_At,
                                 nonlinear_fundamental_m_rad=f.fundamental_m_rad,
                                 actual_return_R_mm=f.return_R_mm,actual_return_Z_mm=f.return_Z_mm,
                                 elliptic_residue=a.elliptic_residue,hyperbolic_residue=a.hyperbolic_residue,
                                 ribbon_uWb=a.ribbon_action_uWb,stokes_residual_uWb=a.stokes_mismatch_uWb,
                                 center_cut_mm=widths.get((case,arm,'center'),np.nan) if widths is not None else np.nan,
                                 common_cut_mm=widths.get((case,arm,'shared'),np.nan) if widths is not None else np.nan))
    return pd.DataFrame(rows)


def plot(summary):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':210})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(9.6,3.9),width_ratios=(1.24,1))
    for filename,prefix,label,col,marker in [('switch_validation.csv','','Resonant switch','#277486','o'),
                                            ('switch_sham_validation.csv','sham_','Off-resonant control','#aa5e37','s')]:
        v=pd.read_csv(OUT/filename).pivot(index='case',columns='arm',values='fundamental_m_rad')
        gain=v[prefix+'plus']/v[prefix+'minus']
        ax.plot(gain.index,gain,'-',color=col,lw=.65,alpha=.37)
        ax.scatter(gain.index,gain,s=25,color=col,marker=marker,label=label)
    ax.axhline(1,color='#4b5660',lw=.7,ls=':')
    ax.set(yscale='log',xlabel='Main-coil displacement realization',ylabel='Ratio of 5/12 harmonic amplitudes (+ / −)',xticks=[0,2,4,6,8,11],
           title='(a) Full-field harmonic on the nominal surface')
    ax.legend(frameon=False,loc='upper left',fontsize=8)
    groups=[('active',0,'0'),('active',2,'2'),('active',11,'11'),('control',2,'2 control')]
    if (summary.protocol=='calibrated').any(): groups.append(('calibrated',2,'2 calibrated'))
    for i,(name,case,label) in enumerate(groups):
        subset=summary[(summary.protocol==name)&(summary.case==case)].sort_values('arm')
        if len(subset)!=2: raise ValueError((name,case))
        x=subset.ribbon_uWb.abs().to_numpy()
        bx.plot(x,[i,i],color='0.62',lw=1.2)
        bx.scatter(x[0],i,color='#26758a',s=38,marker='o',label='Minus arm' if i==0 else None,zorder=3)
        bx.scatter(x[1],i,color='#b95832',s=40,marker='D',label='Plus arm' if i==0 else None,zorder=3)
    bx.set(xscale='log',yticks=np.arange(len(groups)),yticklabels=[g[2] for g in groups],
           xlabel='Absolute O–X ribbon flux (µWb)',title='(b) Flux between closed periodic orbits')
    bx.invert_yaxis();bx.legend(frameon=False,loc='lower right',fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG/'matched_switch.png',bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    summary=summarize()
    summary.to_csv(OUT/'switch_summary.csv',index=False)
    plot(summary)
