"""Generate the publication figures and summary from archived numeric outputs."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from geometry import BASE,public_coils
from experiment import OUT

FIG=BASE/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.facecolor':'white','figure.facecolor':'white','axes.titlelocation':'left'})
cols={'series':'#465876','split8':'#b54b31','split_all':'#147468','untrimmed':'#888b91'}
def save(fig,name):
    fig.savefig(FIG/name,dpi=225,bbox_inches='tight',pad_inches=.05);plt.close(fig)


def main():
    dat=np.load(OUT/'fields.npz')
    metadata=json.loads((OUT/'design.json').read_text())
    corrections=pd.read_csv(OUT/'correction.csv')
    ranks=metadata['split_order'][:8];m=metadata['pair_count']
    fig=plt.figure(figsize=(9,3.8),layout='constrained')
    ax=fig.add_subplot(1,2,1,projection='3d')
    X=dat['X']; sli=slice(0,len(X)//2+1)
    xx=np.concatenate((X[sli],X[sli,:1]),axis=1)
    ax.plot_surface(xx[:,:,0],xx[:,:,1],xx[:,:,2],color='#a5d9cf',alpha=.68,linewidth=0,shade=False)
    pp,_,_=public_coils()
    for c in pp:
        if np.mean(c[:,1])>0:
            c=np.vstack((c,c[:1]));ax.plot(*c.T,color='#58616c',lw=.8,alpha=.65)
    for i,c in enumerate(dat['trim_xyz'][:m]):
        c=np.vstack((c,c[:1]));ax.plot(*c.T,color=cols['split8'] if i in ranks else '#1a6572',lw=1.8 if i in ranks else .7)
    ax.set_box_aspect((2.2,1.3,.9));ax.view_init(24,-76);ax.set_axis_off()
    ax.set_title('(a)  One field period',fontsize=11,pad=-2)
    ax.legend(handles=[Line2D([0],[0],color='#58616c',label='Main coil'),Line2D([0],[0],color='#1a6572',label='Planar trim'),Line2D([0],[0],color=cols['split8'],label='Selected split')],loc='lower center',bbox_to_anchor=(.5,-.01),frameon=False,ncol=3,fontsize=8,handlelength=1.2)
    ax=fig.add_subplot(1,2,2)
    cor=pd.read_csv(OUT/'correlated_shifts.csv')
    ax.plot(cor.rho,cor.predicted_rms_floor,'-',color=cols['series'],lw=2,label='Linear covariance')
    ax.scatter(cor.rho,cor.realized_rms_floor,color=cols['split8'],label='Exact shifted fields',s=36,zorder=3)
    ax.set(xlabel='Translation correlation between periods',ylabel='Odd RMS / total RMS',ylim=(-.04,1.08),xticks=[-1,-.5,0,.5,1])
    ax.set_title('(b)  Series-connected correction floor',fontsize=11);ax.grid(axis='y',alpha=.17);ax.legend(frameon=False,fontsize=8)
    save(fig,'geometry_floor.png')

    fig,axs=plt.subplots(1,2,figsize=(9,3.55),layout='constrained')
    for cap,color in [(250,'#93703b'),(1000,cols['split8']),(4000,cols['split_all'])]:
        d=corrections[corrections.cap_At==cap];v=d.groupby('nsplit').total_ratio.median()
        axs[0].plot(np.arange(len(v)),v,'o-',lw=1.6,ms=4,color=color,label=f'{cap:,} At')
    axs[0].set_xticks(np.arange(7),[0,2,4,8,16,32,64])
    axs[0].set(xlabel='Number of split pairs',ylabel='Residual / initial normal-field RMS',ylim=(.55,.9))
    axs[0].set_title('(a)  Current ceiling and circuit count',fontsize=11)
    axs[0].legend(frameon=False,fontsize=8);axs[0].grid(axis='y',alpha=.17)
    d=corrections[corrections.cap_At==1000].pivot(index='case',columns='nsplit',values='total_ratio')
    rd=pd.read_csv(OUT/'random_layouts.csv').groupby('layout').total_ratio.median().values
    positions=[0,1,2,3];series=[d[0],rd,d[8],d[64]]
    for k,(values,col) in enumerate(zip(series,[cols['series'],'#888b91',cols['split8'],cols['split_all']])):
        sv=np.sort(values)
        axs[1].scatter(k+np.linspace(-.12,.12,len(sv)),sv,s=10,alpha=.5,color=col)
        axs[1].hlines(np.median(sv),k-.24,k+.24,color=col,lw=3)
    axs[1].set_xticks(positions,['Series\n32 draws','Random 8\n16 medians','Ranked 8\n32 draws','All split\n32 draws'],fontsize=8)
    axs[1].set(ylabel='Residual / initial normal-field RMS',ylim=(.38,1.01))
    axs[1].set_title('(b)  Layout comparisons at 1,000 At',fontsize=11);axs[1].grid(axis='y',alpha=.17)
    save(fig,'circuit_performance.png')

    tr=pd.read_csv(OUT/'fieldlines.csv').query('case<12 & turn==2').copy()
    tr['sq']=tr.normal_displacement_mm**2
    tr=np.sqrt(tr.groupby(['case','surface','layout']).sq.mean()).unstack().reset_index()
    fig,axs=plt.subplots(1,2,figsize=(9,3.6),layout='constrained')
    for off,layer,mark in [(-.12,'fitted','o'),(.12,'inner','s')]:
        rows=tr.query('surface==@layer')
        names=['series','split8','split_all']
        y=np.column_stack([rows[x]/rows.untrimmed for x in names])
        for j,name in enumerate(names):
            axs[0].vlines(j+off,np.percentile(y[:,j],25),np.percentile(y[:,j],75),color=cols[name],lw=2)
        axs[0].scatter(np.arange(3)+off,np.median(y,axis=0),c=[cols[n] for n in names],marker=mark,s=40,edgecolor='white',linewidth=.5)
    axs[0].axhline(1,ls='--',lw=.9,color='#999999');axs[0].set_xticks([0,1,2],['Series','8 split','All split'])
    axs[0].set(ylabel='Two-turn normal displacement ratio',ylim=(.05,1.4));axs[0].set_title('(a)  Two section pairs across two surfaces',fontsize=11)
    axs[0].legend(handles=[Line2D([0],[0],marker=mk,linestyle='',color='#5c646b',label=lab) for mk,lab in [('o','Objective surface'),('s','Inner surface')]],frameon=False,fontsize=8,loc='upper right')
    direct=pd.read_csv(OUT/'twelve_return.csv')
    joint=pd.read_csv(OUT/'joint_objective.csv')
    for name in ['series','split8','split_all']:
        a=direct.query('layout==@name').odd_vector_mm
        b=joint.query('layout==@name').groupby('weight_T_per_m').measured_return_mm.median()
        axs[1].plot([0,.2,1.],[np.median(a),b[.2],b[1.]],'o-',color=cols[name],label={'series':'Series','split8':'8 split','split_all':'All split'}[name],ms=4)
    axs[1].axhline(np.median(direct.query('layout=="untrimmed"').odd_vector_mm),color='#888',lw=1,ls='--',label='Untrimmed')
    axs[1].set(xlabel='Weight on return error (T/m)',ylabel='Median odd return displacement (mm)',xticks=[0,.2,.5,1],ylim=(0,None))
    axs[1].set_title('(b)  Return at the 5/12 periodic line',fontsize=11);axs[1].legend(frameon=False,fontsize=8,ncol=2)
    save(fig,'fieldline_response.png')

    if (OUT/'manifold_crossings.csv').exists() and (OUT/'manifold_paths.csv').exists():
        pts=pd.read_csv(OUT/'periodic_points.csv').query('steps_per_turn==384')
        cross=pd.read_csv(OUT/'manifold_crossings.csv').query('steps==384')
        curves=pd.read_csv(OUT/'manifold_paths.csv')
        fig,axs=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
        for j,(key,group) in enumerate(pts.groupby('layout',sort=False)):
            ec=group[group.Greene_residue>0].Greene_residue
            hc=-group[group.Greene_residue<0].Greene_residue
            x={'untrimmed':0,'surface8':1,'joint8':2}[key]
            axs[0].scatter(x-.10,ec,marker='o',s=48,color='#276b74',label='Elliptic' if j==0 else None)
            axs[0].scatter(x+.10,hc,marker='x',s=56,color='#b54b31',label='Hyperbolic' if j==0 else None)
        axs[0].set_xticks([0,1,2],['Untrimmed','Surface only','Joint target'])
        axs[0].set(xlim=(-.4,2.4),yscale='log',ylabel='Absolute Greene residue')
        axs[0].set_title('(a)  Stability of the 5/12 periodic lines',fontsize=11)
        axs[0].legend(frameon=False,loc='upper left');axs[0].grid(axis='y',alpha=.15)
        for (direction,sign),grp in curves.groupby(['direction','sign']):
            valid=grp[(grp.Z>-.035)&(grp.Z<.135)&(grp.R>1.26)&(grp.R<1.32)]
            diff=np.where(np.diff(valid.k.values)!=1)[0]+1
            for seq in np.split(valid[['R','Z']].values,diff):
                if len(seq)>1:axs[1].plot(seq[:,0],seq[:,1],color='#287581' if direction==1 else '#b86134',lw=1.2,alpha=.9)
        xy=pts[pts.layout=='joint8']
        oa=xy[xy.Greene_residue>0].iloc[0];xa=xy[xy.Greene_residue<0].iloc[0]
        axs[1].scatter(oa.R_m,oa.Z_m,marker='o',color='#172c37',s=28,zorder=5)
        axs[1].scatter(xa.R_m,xa.Z_m,marker='x',color='#172c37',s=45,zorder=5)
        if len(cross):
            rr=np.sort(cross.R_intersection_m)
            axs[1].hlines(oa.Z_m,rr[0],rr[-1],color='#172c37',ls='--',lw=.9)
        axs[1].set(xlabel='R (m)',ylabel='Z (m)',xlim=(1.266,1.313),ylim=(-.012,.127))
        axs[1].set_title('(b)  Manifold branches in the corrected field',fontsize=11)
        axs[1].legend(handles=[Line2D([0],[0],color='#287581',label='Unstable'),Line2D([0],[0],color='#b86134',label='Stable')],loc='upper left',frameon=False,fontsize=8)
        save(fig,'periodic_topology.png')

    h=pd.read_csv(OUT/'harmonic_control.csv')
    fig,axs=plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
    styles=[('untrimmed','Untrimmed','#686e72','x',-.18),
            ('joint8','Surface + return','#287581','o',0.),
            ('harmonic8','With harmonics','#b54b31','D',.18)]
    for key,label,color,marker,offset in styles:
        d=h[h.layout==key].sort_values('case')
        axs[0].scatter(d['case']+offset,d.fine_nonlinear_norm_m,s=24,marker=marker,
                       color=color,label=label,zorder=3)
        if key!='untrimmed':
            axs[1].scatter(d['case']+offset,d.total_field_ratio,s=25,marker=marker,
                           color=color,zorder=3)
    for case,d in h.groupby('case'):
        d=d.set_index('layout')
        axs[1].plot([case,case+.18],[d.loc['joint8','total_field_ratio'],
                                    d.loc['harmonic8','total_field_ratio']],lw=.9,color='#8e999b')
    for ax in axs:
        ax.set_xlabel('Displacement realization')
        ax.set_xticks(range(12))
        ax.grid(axis='y',alpha=.15)
    axs[0].set(yscale='log',ylabel='Radial-drift amplitude (m/rad)')
    axs[0].set_title('(a)  Selected nonlinear Fourier amplitudes',fontsize=11)
    axs[0].legend(frameon=False,fontsize=8,loc='center left')
    axs[1].set(ylabel='Residual / initial normal-field RMS')
    axs[1].set_title('(b)  Surface-field cost of harmonic control',fontsize=11)
    save(fig,'harmonic_tradeoff.png')


if __name__=='__main__':main()
