"""Extract published CNT numerical transform markers and digitize the held-out beam map."""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import tarfile
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pypdf import PdfReader
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
URL = "https://arxiv.org/src/1602.04867v2"
SHA = "89b0a339cd87ff51fe6517b55fad8c59cda502f45faef533a79dc8e9bfdbf57a"
RATIOS = [2.92, 3.04, 3.18, 3.33, 3.50, 3.68, 3.89, 4.12, 4.38]
REDS = [1, .890625, .777344, .666016, .552734, .443115, .333252, .223633, .109863]
# Raw PDF content-stream path coordinates (ten per PostScript point).
YTICKS = [719.18, 1251.68, 1782.50, 2315, 2846.68, 3377.50, 3909.18]
XTICKS = [[668.32,1196.68,1725.82,2255,2784.18,3313.32,3842.5,4371.68],
          [4901.68,5430.82,5960,6489.18,7018.32,7547.5,8076.68,8605.82,9135]]
# PDF points read from the R=20,30,40,50 cm / Z=-10,-5,0,5,10,15 cm ticks.
TICKS = {
    2: ([156.195,261.555,366.91,472.27], [103.60,156.28,208.97,261.64,314.32,367.0]),
    13: ([199.48,296.90,394.32,491.74], [110.97,159.68,208.39,257.10,305.81,354.52]),
}


def table(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def markers(page):
    """A filled circle consists of four Bezier arcs. Take its opposite extrema."""
    ycal = np.polyfit(YTICKS, np.arange(.30, .43, .02),1)
    xcals = [np.polyfit(v,np.arange(len(v))*2.,1) for v in XTICKS]
    ops = page.get_contents().operations
    current = None
    rows = []
    for j,(v,op) in enumerate(ops):
        if op == b"rg":
            current = RATIOS[REDS.index(float(v[0]))]
        if op == b"g":
            current = None
        if current is None or op != b"m" or j+5 >= len(ops):
            continue
        if [o for _,o in ops[j+1:j+6]] != [b"c"]*4+[b"f"]:
            continue
        vertices = np.asarray([v, *[w[-2:] for w,_ in ops[j+1:j+5]]],float)
        diam=np.ptp(vertices,axis=0)
        assert any(np.allclose(diam,t,atol=1.1) for t in (30.,66.67)), (j,vertices)
        x, y = (vertices.max(0)+vertices.min(0))/2
        arm = int(x>4800)
        rows.append(dict(geometry=["nominal","inferred"][arm],current_ratio=current,
                         radius_cm=np.polyval(xcals[arm],x),iota=np.polyval(ycal,y),
                         marker_diameter_pt=np.mean(diam)/10))
    return rows


def raster_points(page,n,black_threshold,color_threshold,split_colors=False):
    rgb = np.asarray(page.images[0].image.convert("RGB"))
    assert rgb.shape == (3000,2400,3)
    scale_r = np.polyfit(TICKS[n][0],[200,300,400,500],1)
    scale_z = np.polyfit(TICKS[n][1],[-100,-50,0,50,100,150],1)
    r = np.polyval(scale_r,(np.arange(2400)+.5)*.24)
    z = np.polyval(scale_z,(3000-np.arange(3000)-.5)*.24)
    # Common interiors of the two (differently scaled) lower panels in millimetres.
    ir = np.flatnonzero((r>150.5)&(r<549.5))
    iz = np.flatnonzero((z>-129.5)&(z<149.5))
    arr = rgb[iz[0]:iz[-1]+1,ir[0]:ir[-1]+1].astype(np.int16)
    red, green, blue = arr.transpose(2,0,1)
    maximum, minimum = arr.max(2),arr.min(2)
    black = (maximum < black_threshold)&(maximum-minimum<12)
    color = (np.maximum(red,blue)-green>color_threshold)&(green<170)
    def physical(mask):
        y,x=np.nonzero(mask)
        return np.column_stack((r[ir[x]],z[iz[y]]))
    if split_colors: return physical(color&(red>blue)),physical(color&(blue>red))
    return physical(black),physical(color)


def map_distance(points,width):
    # Share the same observed support. Downweight densely overplotted marker clusters.
    occupied = [set(map(tuple,np.unique(np.floor(exp/width).astype(int),axis=0)))
                for _,exp in points]
    common = occupied[0] & occupied[1]
    xy=(np.array(sorted(common))+.5)*width
    d=[cKDTree(model).query(xy)[0] for model,_ in points]
    return xy,d,len(common)/len(occupied[0]|occupied[1])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,help="Previously downloaded arXiv v2 source archive")
    args=parser.parse_args()
    raw=args.source.read_bytes() if args.source else urllib.request.urlopen(URL,timeout=90).read()
    assert hashlib.sha256(raw).hexdigest()==SHA
    archive=tarfile.open(fileobj=io.BytesIO(raw))
    def fig(n):
        member=f"figure{n}a_{n}b-eps-converted-to.pdf"
        return PdfReader(io.BytesIO(archive.extractfile(member).read())).pages[0]
    prof=markers(fig(14))
    ops=fig(11).get_contents().operations
    # Only the ten Fig. 11(a) optimization paths run from (860,5400) to x=5470 in 15 lines.
    finals=[]
    for j,(v,op) in enumerate(ops[:-16]):
        if op!=b"m" or list(v)!=[860,5400]: continue
        if any(o!=b"l" for _,o in ops[j+1:j+16]) or ops[j+16][1]!=b"S": continue
        x,y=ops[j+15][0]
        assert float(x)==5470
        finals.append((float(y)-5400)/72)
    assert len(finals)==10
    table("cnt_IL_fit.csv",[dict(coil=1+j//5,parameter=["dx","dy","dz","a","b"][j%5],
                                 value_SI=v/1000) for j,v in enumerate(finals)])
    table("cnt_iota_markers.csv",prof)
    summary=[]
    for geom in ["nominal","inferred"]:
        for ratio in RATIOS:
            ys=[r["iota"] for r in prof if (r["geometry"],r["current_ratio"])==(geom,ratio)]
            summary.append(dict(geometry=geom,current_ratio=ratio,markers=len(ys),iota_min=min(ys),
                                iota_max=max(ys),min_minus_one_third=min(ys)-1/3,
                                signed_interval_gap=max(min(ys)-1/3,1/3-max(ys),0.)))
    table("cnt_iota_ranges.csv",summary)
    pages={n:fig(n) for n in [2,13]}
    colors=[raster_points(pages[n],n,110,55,split_colors=True) for n in (2,13)]
    registered=[]
    for width in (2.,4.):
        by_color=[]
        for observed in zip(*colors):
            sets=[set(map(tuple,np.unique(np.floor(p/width).astype(int),axis=0))) for p in observed]
            by_color.append(sets[0]&sets[1])
        # Exclude cell centers ambiguous between the two displayed colors.
        for label,left,right in [("red",0,1),("blue",1,0)]:
            for i,j in sorted(by_color[left]-by_color[right]):
                registered.append(dict(bin_mm=width,color=label,R_mm=(i+.5)*width,Z_mm=(j+.5)*width))
    table("cnt_beam_cells.csv",registered)
    checks=[]
    for black,color in [(110,55),(65,80),(150,40)]:
        points=[raster_points(pages[n],n,black,color) for n in (2,13)]
        for width in (1.,2.,3.,4.,6.):
            xy,ds,jaccard=map_distance(points,width)
            for model,d in zip(["nominal","inferred"],ds):
                checks.append(dict(geometry=model,black_threshold=black,color_threshold=color,
                                   bin_mm=width,paired_cells=len(xy),measurement_jaccard=jaccard,
                                   median_mm=np.median(d),mean_mm=np.mean(d),
                                   rms_mm=np.sqrt(np.mean(d*d)),p90_mm=np.quantile(d,.9)))
            if (black,color,width)==(110,55,2.):
                primary=(xy,ds)
    table("cnt_map_sensitivity.csv",checks)
    xy,ds=primary
    table("cnt_map_common_2mm.csv",[dict(R_mm=x,Z_mm=y,nominal_mm=a,inferred_mm=b)
                                    for (x,y),a,b in zip(xy,*ds)])
    figout,(ax,bx)=plt.subplots(1,2,figsize=(8.5,3.5),layout="constrained")
    for geom,shade in [("nominal","#7054a4"),("inferred","#037a80")]:
        for ratio,style in [(3.18,"-"),(3.33,"--")]:
            pts=sorted((p["radius_cm"],p["iota"]) for p in prof if p["geometry"]==geom
                       and p["current_ratio"]==ratio)
            xx,yy=np.array(pts).T
            ax.plot(xx,yy,linestyle=style,marker=".",markersize=3,color=shade,
                    label=f"{geom}, {ratio:.2f}")
    ax.axhline(1/3,color=".3",lw=1)
    ax.set(xlabel="Average minor radius (cm)",ylabel="Published numerical rotational transform")
    ax.legend(frameon=False,fontsize=8)
    for d,geom,col in zip(ds,["nominal","inferred"],["#7054a4","#037a80"]):
        bx.plot(np.sort(d),np.arange(1,len(d)+1)/len(d),label=geom,color=col)
    bx.set(xlabel="Distance to displayed model support (mm)",ylabel="Fraction of common cells",
           xlim=(0,12),ylim=(0,1.01))
    bx.legend(frameon=False)
    figout.savefig(HERE/"cnt_device_checks.png",dpi=180)
    for row in summary:
        if row["current_ratio"] in (3.18,3.33): print(row)
    print([r for r in checks if r["black_threshold"]==110 and r["bin_mm"]==2.])


if __name__=="__main__":
    main()
