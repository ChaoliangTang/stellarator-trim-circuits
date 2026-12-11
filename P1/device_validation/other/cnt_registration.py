"""Evaluate rigid offset of the measured scan within the 3 mm camera-position allowance."""
import csv
import numpy as np
from scipy.spatial import cKDTree
from cnt_archive import HERE,table
from cnt_beam_return import propagate
from cnt_coils import coils


with (HERE/"cnt_beam_cells.csv").open() as stream:
    cell=[r for r in csv.DictReader(stream) if float(r["bin_mm"])==2.]
centers=np.array([[float(c["R_mm"]),float(c["Z_mm"])] for c in cell])
colors=np.asarray([c["color"] for c in cell])
trees={col:cKDTree(centers[colors==col]) for col in ("red","blue")}
offsets=[np.zeros(2)]+[3*np.array([np.cos(p),np.sin(p)]) for p in np.arange(8)*np.pi/4]
rows=[]
for shift in offsets:
    for corrected in (False,True):
        answer=propagate(centers+shift,coils(3.18,corrected),128,1)[1]-shift
        ds=np.full(len(centers),np.inf)
        for col,tree in trees.items():
            sel=(colors==col)&np.all(np.isfinite(answer),axis=1)
            ds[sel]=tree.query(answer[sel])[0]
        rows.append(dict(dR_mm=shift[0],dZ_mm=shift[1],model="IL_fit_only" if corrected else "nominal",
                         seeds=len(ds),finite=np.sum(np.isfinite(ds)),median_mm=np.median(ds),
                         p90_mm=np.quantile(ds,.9),within_5mm=np.mean(ds<=5)))
table("cnt_registration.csv",rows)
