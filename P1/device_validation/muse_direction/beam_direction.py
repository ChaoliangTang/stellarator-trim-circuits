"""Compare radial angular coverage in MUSE Fig. 9 measurements and guiding-centre plots."""
from pathlib import Path
from itertools import product
import csv
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
INPUT=ROOT.parent/'muse'/'members'/'Data_Paper'/'Figures'/'Fig9'
# Radial bands in the image-defined projected ellipse; no conversion to millimetres.
BANDS=np.arange(0.1,1.01,0.1)
FILES={'co_photo':'co365exp.jpg','counter_photo':'counter365exp.jpg',
       'co_gc':'co365.png','counter_gc':'counter365.png'}


def mask_for(name, level):
    im=np.asarray(Image.open(INPUT/FILES[name]).convert('RGB'),dtype=float)/255.
    red,green,blue=im.transpose((2,0,1))
    if name.endswith('photo'):
        valid=green>level*np.quantile(green,.995)
        return valid
    # Light and dark grid lines, axis labels and the white page have no chroma.
    mask=(np.max(im,axis=2)-np.min(im,axis=2))>.19
    # Remove the isolated single symbol in the labelled legend; its position is
    # identified from the legend frame, independent of the counts in the core.
    row=190 if name=='co_gc' else 166
    mask[row-7:row+8,140:157]=False
    return mask


def analyze(mask, offset=(0.,0.), sectors=36, q=0.01):
    y,x=np.nonzero(mask)
    left,right=np.quantile(x,[q,1-q])
    bot,top=np.quantile(y,[q,1-q])
    rx,ry=(right-left)/2,(top-bot)/2
    nx=(x-(left+right)/2)/rx-offset[0]
    ny=(y-(bot+top)/2)/ry-offset[1]
    rho=np.hypot(nx,ny)
    angle=(np.arctan2(ny,nx)+2*np.pi)%(2*np.pi)
    counts=np.histogram2d(rho,angle,[BANDS,np.linspace(0,2*np.pi,sectors+1)])[0]
    occupancy=np.mean(counts>0,axis=1)
    # Compare three inner bands (0.2–0.5) with three outer bands (0.6–0.9).
    ratio=np.mean(occupancy[1:4])/np.mean(occupancy[5:8])
    return occupancy,ratio


def run():
    masks_by_level={(name,level):mask_for(name,level) for name in FILES for level in (.20,.35,.50)}
    masks={name:masks_by_level[name,.35] for name in FILES}
    print({k:(v.sum(),np.min(np.nonzero(v),axis=1),np.max(np.nonzero(v),axis=1)) for k,v in masks.items()})
    for name,mask in masks.items():
        print(name,analyze(mask))
    records=[]
    for level,q,sectors,sx,sy in product((.20,.35,.50),(.005,.01,.02),(24,36,48),(-.06,0.,.06),(-.06,0.,.06)):
        record=dict(photo_threshold_fraction=level,axis_quantile=q,sectors=sectors,dx_axis=sx,dy_axis=sy)
        curves={}
        for name in FILES:
            occ,score=analyze(masks_by_level[name,level],(sx,sy),sectors,q)
            record[name]=score
            curves[name]=occ
        for direction,opposite in [('co','counter'),('counter','co')]:
            def rmse(label):
                a,b=curves[direction+'_photo'],curves[label+'_gc']
                return np.sqrt(np.mean((a-b)**2))
            record[direction+'_same_rmse']=rmse(direction)
            record[direction+'_opposite_rmse']=rmse(opposite)
        records.append(record)
    with (ROOT/'direction_sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    with (ROOT/'direction_profile.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['data','rho_low','rho_high','angular_occupancy'])
        for name,mask in masks.items():
            occ,_=analyze(mask)
            w.writerows(zip([name]*len(occ),BANDS[:-1],BANDS[1:],occ))

if __name__=='__main__':
    run()

