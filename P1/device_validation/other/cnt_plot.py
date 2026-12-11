"""Display calibrated beam support and independently retraced vacuum sections."""
import csv
import numpy as np
from numba import njit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from cnt_archive import HERE
from cnt_coils import coils,trace


@njit
def section(seeds,loops):
    traced=np.full((len(seeds),220,2),np.nan)
    for j in range(len(seeds)):
        r,z=seeds[j,0],seeds[j,1]
        for k in range(traced.shape[1]):
            r,z=trace(r,z,np.pi/2,5*np.pi/2,256,loops)
            traced[j,k]=np.array([r,z])
            if not np.isfinite(r+z):break
    return traced


def load_rows(filename):
    with (HERE/filename).open() as stream:return list(csv.DictReader(stream))


def main():
    # Same midplane launch grid and six island-neighborhood starts in both models.
    seeds=np.column_stack((np.arange(.23,.461,.01),np.zeros(24)))
    seeds=np.vstack((seeds,[[r,-.015] for r in (.177,.180,.183)],[[r,.028] for r in (.183,.186,.189)]))
    measured=np.array([[float(r["R_mm"]),float(r["Z_mm"])] for r in load_rows("cnt_beam_cells.csv")
                       if float(r["bin_mm"])==2])
    roots=[r for r in load_rows("cnt_retraced_period3.csv") if int(r["steps_per_turn"])==512]
    fig,axes=plt.subplots(1,2,figsize=(9.3,3.8),layout="constrained",sharex=True,sharey=True)
    for ax,corr,title in zip(axes,[False,True],["Nominal device filaments","Measured-map fit to interlocked coils"]):
        d=section(seeds,coils(3.18,corr))*1000
        ax.scatter(*measured.T,s=1,c="#8797a0",alpha=.60,edgecolors="none",rasterized=True)
        ax.scatter(d[:,:,0],d[:,:,1],s=.43,c="#155d69",alpha=.75,edgecolors="none",rasterized=True)
        if corr:
            for tag,mark in [("elliptic","o"),("hyperbolic","x")]:
                pts=np.array([[float(r["R_m"]),float(r["Z_m"])] for r in roots if r["local_type"]==tag])*1000
                if mark=="o":
                    ax.scatter(*pts.T,marker=mark,s=19,facecolors="none",edgecolors="#c42632",linewidths=.85)
                else:
                    ax.scatter(*pts.T,marker=mark,s=19,color="#c42632",linewidths=.85)
        ax.set(aspect="equal",xlim=(142,523),ylim=(-124,143),xlabel="R (mm)",title=title)
    axes[0].set_ylabel("Z (mm)")
    handles=[Line2D([],[],marker=".",linestyle="none",color=c,markersize=6,label=l) for c,l in
             [("#8797a0","Measured occupied cells"),("#155d69","Retraced section")]]
    handles +=[Line2D([],[],marker=mark,linestyle="none",color="#c42632",markerfacecolor="none",
                      markersize=4,label=label) for mark,label in [("o","Elliptic"),("x","Hyperbolic")]]
    fig.legend(handles=handles,loc="outside lower center",ncol=4,frameon=False,fontsize=8)
    fig.savefig(HERE/"cnt_heldout_map.png",dpi=185,bbox_inches="tight",pad_inches=.09)


if __name__=="__main__":
    main()
