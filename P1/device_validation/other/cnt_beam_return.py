"""Test two independently traced device maps against measured section support at ratio 3.18."""
import csv
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from cnt_archive import HERE,table
from cnt_coils import coils,trace


@njit
def propagate(points,loops,steps,direction):
    out=np.zeros((2,len(points),2))
    for j in range(len(points)):
        r,z=points[j,0]/1000,points[j,1]/1000
        for k in range(3):
            r,z=trace(r,z,np.pi/2,np.pi/2+direction*2*np.pi,steps,loops)
            if k==0: out[0,j]=np.array([r,z])*1000
        out[1,j]=np.array([r,z])*1000
    return out


def main():
    with (HERE/"cnt_beam_cells.csv").open() as stream: cells=list(csv.DictReader(stream))
    all_metrics=[]
    travel_rows=[]
    for width in (2,4):
        chosen=[q for q in cells if float(q["bin_mm"])==width]
        centers=np.array([[float(q["R_mm"]),float(q["Z_mm"])] for q in chosen])
        labels=np.array([q["color"] for q in chosen])
        trees={color:cKDTree(centers[labels==color]) for color in ("red","blue")}
        trees["all"]=cKDTree(centers)
        for steps,direction in ((128,1),(256,1),(256,-1)):
            results={}
            for corr in (False,True):
                answers=propagate(centers,coils(3.18,corr),steps,direction)
                for turns,mapped in zip((1,3),answers):
                    finite=np.all(np.isfinite(mapped),axis=1)
                    for assignment in ["all","same"]:
                        distances=np.full(len(centers),np.inf)
                        for color in ("red","blue"):
                            sel=(labels==color)&finite
                            tree=trees[color if assignment=="same" else "all"]
                            distances[sel]=tree.query(mapped[sel])[0]
                        # Capped mean includes rejected traces at the full penalty.
                        d=distances[finite]
                        if turns==3 and assignment=="same":
                            results[corr]=(np.linalg.norm(mapped-centers,axis=1),distances)
                        all_metrics.append(dict(bin_mm=width,steps_per_turn=steps,direction=direction,
                            turns=turns,assignment=assignment,coil_model="IL_fit_only" if corr else "nominal",
                            seeded=len(centers),finite=len(d),median_finite_mm=np.median(d),
                            p90_finite_mm=np.quantile(d,.9),within_5mm=np.mean(distances<=5),
                            within_10mm=np.mean(distances<=10),mean_capped20_mm=np.mean(np.minimum(distances,20.))))
            d0,d1=results[False][0],results[True][0]
            for level in (0.,5.,10.,20.):
                for matched in (False,True):
                    both=(d0>=level)&(d1>=level)&np.isfinite(d0+d1)
                    if matched: both &= (np.maximum(d0,d1)<=1.25*np.minimum(d0,d1))
                    if not np.any(both): continue
                    for corr in (False,True):
                        travel,miss=results[corr]
                        travel_rows.append(dict(bin_mm=width,steps_per_turn=steps,direction=direction,
                              min_both_travel_mm=level,travel_ratio_limit=1.25 if matched else "none",
                              paired_seeds=int(np.sum(both)),model="IL_fit_only" if corr else "nominal",
                              median_travel_mm=np.median(travel[both]),median_miss_mm=np.median(miss[both]),
                              p90_miss_mm=np.quantile(miss[both],.9),within_5mm=np.mean(miss[both]<=5)))
    table("cnt_measured_return.csv",all_metrics)
    table("cnt_return_travel_control.csv",travel_rows)
    for r in all_metrics:
        if r["bin_mm"]==2 and r["steps_per_turn"]==256 and r["direction"]==1:print(r)


if __name__=="__main__":
    main()
