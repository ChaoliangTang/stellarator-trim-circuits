"""Plot a calibrated measured frame and leave-one-spot-out position errors."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from optical_repeatability import ROOT, INPUT, rod_map


def main():
    with (ROOT/"spot_predictions.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    fname="0515Y11-1.jpg"
    frame=[r for r in rows if r["file"]==fname]
    measured=np.array([[float(r["measured_R_mm"]),float(r["measured_Z_mm"])] for r in frame])
    pred=np.array([[float(r["vmec_R_mm"]),float(r["vmec_Z_mm"])] for r in frame])
    img=np.asarray(Image.open(INPUT/"Data/RawImages/0515/360"/fname).convert("RGB"))
    r,g,b=np.moveaxis(img,2,0)
    yy,xx=np.nonzero((g>120)&(g.astype(float)-np.maximum(r,b)>35))
    project,_,_=rod_map("Fig11/b")
    xy=project(xx,yy)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.6,3.2),layout="constrained",width_ratios=[1,1.42])
    ax.scatter(xy[:,0],xy[:,1],s=1,c="#2a7c64",alpha=.38,edgecolors="none",label="Fluorescent pixels",rasterized=True)
    for a,p in zip(measured,pred): ax.plot([a[0],p[0]],[a[1],p[1]],color="0.25",lw=1)
    ax.scatter(*pred.T,marker="x",s=30,c="#b64318",label="Held-out prediction")
    ax.set(xlim=(measured[:,0].min()-6,measured[:,0].max()+6),ylim=(measured[:,1].min()-7,measured[:,1].max()+8),
           aspect="equal",xlabel="Section R (mm)",ylabel="Section Z (mm)",title="(a) MUSE at 360 A")
    ax.legend(frameon=False,fontsize=7.3,loc="best")
    names=["vmec_error_mm","native_vmec_angle_error_mm","ellipse_error_mm","unregistered_vmec_error_mm","circle_error_mm"]
    labels=["Registered VMEC, straight angle","Registered VMEC, native angle","Fitted ellipse","Unregistered VMEC, straight angle","Fitted circle"]
    for i,name in enumerate(names):
        files=sorted({r["file"] for r in rows})
        vals=[np.median([float(r[name]) for r in rows if r["file"]==f]) for f in files]
        bx.scatter(vals,i+np.linspace(-.14,.14,len(vals)),s=14,color="#568398",alpha=.8,label="One median per frame" if i==0 else None)
        bx.plot(np.median([float(r[name]) for r in rows]),i,"D",ms=5,color="#272727",label="Pooled median" if i==0 else None)
    bx.set(yticks=range(len(names)),yticklabels=labels,xlabel="Held-out position error (mm)",title="(b) Eight eligible frames")
    bx.invert_yaxis(); bx.grid(axis="x",alpha=.2);bx.legend(frameon=False,fontsize=7,loc="upper right")
    fig.savefig(ROOT/"muse_optical_test.png",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    main()
