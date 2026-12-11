"""Plot recovered experimental widths and the independent MUSE image coverage diagnostic."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
fig,axes=plt.subplots(1,2,figsize=(9.8,3.5),gridspec_kw={'width_ratios':[1.02,1.15]})
color=['#165978','#b45628']
with (BASE/'w7x'/'markers.csv').open() as stream:
    table=[r for r in csv.DictReader(stream) if r['figure']=='13']
ax=axes[0]
for j,lobe in enumerate(['A','B']):
    for i,phase in enumerate([0,144,216,288,72]):
        r=next(r for r in table if int(r['phase_mod_360_deg'])==phase and r['lobe']==lobe)
        x=i+(-.11 if j==0 else .11)
        mid=float(r['width_cm'])
        lower=float(r['lower_cm']) if r['lower_cm'] else None
        upper=float(r['upper_cm'])
        ax.scatter(x,mid,c=color[j],s=28,marker=['o','D'][j],label=('Lobe '+lobe if i==0 else None),zorder=2)
        ax.vlines(x,mid if lower is None else lower,upper,color=color[j],lw=1.3)
        ax.hlines(upper,x-.055,x+.055,color=color[j],lw=1.)
        if lower is not None: ax.hlines(lower,x-.055,x+.055,color=color[j],lw=1.)
ax.axvline(1.5,color='.80',lw=1)
ax.axvline(3.5,color='.80',lw=1)
ax.set_xticks(range(5),['0°','144°','216°','288°','72°'])
ax.set(xlabel='Commanded phase (equal-load pairs grouped)',ylabel='Local island-lobe width (cm)',
       title='(a) W7-X, 100 A phase scan',ylim=(0,22))
ax.legend(frameon=False,ncol=2,loc='lower left',fontsize=8)
ax=axes[1]
with (BASE/'muse_direction'/'direction_profile.csv').open() as f: profiles=list(csv.DictReader(f))
for direction,col in zip(['co','counter'],color):
    for kind,line,mark in [('photo','-','o'),('gc','--',None)]:
        rows=[r for r in profiles if r['data']==direction+'_'+kind]
        x=[.5*(float(r['rho_low'])+float(r['rho_high'])) for r in rows]
        y=[float(r['angular_occupancy']) for r in rows]
        kindname={'photo':'image','gc':'model'}[kind]
        ax.plot(x,y,ls=line,marker=mark,ms=3.6,lw=1.3,color=col,label=f'{direction.capitalize()}, {kindname}')
ax.set(xlabel='Projected radius (image-normalised)',ylabel='Fraction of angular sectors occupied',
       title='(b) MUSE, beam direction reversed',ylim=(-.06,1.06),xlim=(.1,1.0))
ax.legend(frameon=False,ncol=2,fontsize=7.6,loc='lower right')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(labelsize=8.5)
fig.tight_layout()
fig.savefig(BASE.parent/'figures'/'device_measurements.png',dpi=230,bbox_inches='tight')
plt.close(fig)

