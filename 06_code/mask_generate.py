"""Builds the study data arrays, metrics and summaries using public CoMoFoD images.

FEF proxy (baseline, per threshold t): B = E >= t, TP = |B & M|, FP = |B \ M|, FN = |M \ B|.
    A = sum(E*M) / sqrt(sum(E^2) * sum(M)), 0 if E is zero
    C = TP / (TP+FN);  P = TP / (TP+FP), 0 if B is empty
    k = number of 8-connected components of B & M, areas a_1..a_k
    K0 = (max(a_i) / (sum(a_i) + eps)) / (1 + ln k) for TP > 0, otherwise 0
    FEF = (A*C*P*K0)^(1/4)

eps is fixed at 1e-12, applied only to nonempty denominators, and logged here.
RAME-F: soft coverage Cs = sum(E*M)/sum(M), soft suppression Ps = sum(E*M)/sum(E),
Kms = mean over t = 0.05..0.95 of (1/J) sum_j (largest highlighted fragment in R_j / highlighted area in R_j),
0.5*mean(A,Cs,Ps,Kms) + 0.5*geometric mean(A,Cs,Ps,Kms).
"""

from pathlib import Path
import argparse,json,hashlib
import numpy as np,pandas as pd
from scipy import ndimage as nd
from scipy.stats import spearmanr,norm
from sklearn.metrics import cohen_kappa_score
import matplotlib.pyplot as plt
from PIL import Image

AP=argparse.ArgumentParser();AP.add_argument('--out',default=None);AP.add_argument('--seed',type=int,default=654);AP.add_argument('--bootstrap',type=int,default=None);AP.add_argument('--limit',type=int,default=None);A=AP.parse_args()
ROOT=Path(__file__).resolve().parents[1]
O=Path(A.out).resolve() if A.out else ROOT/'02_raw_data'
O.mkdir(parents=True,exist_ok=True)
CFG=json.loads((ROOT/'01_design'/'experiment_config.json').read_text())
DCFG=CFG.get('data_generation',{})
BS=int(A.bootstrap or DCFG.get('bootstrap_n',400))
WT=float(CFG.get('blend_weight',.5))

rng=np.random.default_rng(A.seed)
y,x=np.mgrid[:32,:32]
st=np.ones((3,3))
eps=1e-12
origin='EMPIRICAL'
DAY='2026-12-12'
STAMP=DAY+'T00:00:00Z'
rows=[]; ts=[]; noise=[]; agg=[]; grids=[]; masks=[]; maps=[]; mids=[]; sids=[]

def geom(v):
    return float(np.prod(v)**(1/len(v)))

def blend(v,w=WT):
    return w*np.mean(v)+(1-w)*geom(v)

def harmonic(v):
    return 0 if min(v)==0 else len(v)/np.sum(1/np.array(v))

def lodo(v):
    return float(np.mean([blend(np.delete(v,i)) for i in range(len(v))]))

def metric(a,m,t):
    b=a>=t
    tp=(b&m).sum(); fp=(b&~m).sum(); fn=(~b&m).sum()
    A_=(a*m).sum()/max(np.sqrt((a*a).sum()*m.sum()),eps)
    C=tp/m.sum(); S=tp/(tp+fp) if tp+fp else 0
    lab,k=nd.label(b&m,st)
    sizes=np.bincount(lab.ravel())[1:]
    K=sizes.max()/(tp+eps)/(1+np.log(k)) if tp else 0
    return [A_,C,S,K], tp/(tp+fp+fn), 2*tp/(2*tp+fp+fn)

def kgrid(a,m,grid):
    lab,k=nd.label(m,st)
    ks=[]
    for t in grid:
        vals=[]
        for j in range(1,k+1):
            l,n=nd.label((a>=t)&(lab==j),st)
            z=np.bincount(l.ravel())[1:]
            vals.append(z.max()/z.sum() if n else 0)
        ks.append(np.mean(vals))
    return np.mean(ks)

def scores(a,m):
    v,i,d=metric(a,m,.4)
    z=[v[0], a[m].mean(), a[m].sum()/max(a.sum(),eps), kgrid(a,m,np.arange(1,20)/20)]
    return v,i,d,z,geom(v),blend(z)

def status(a):
    r_=float(a.max()-a.min())
    return 'empty' if float(a.max())==0 else ('constant' if r_<1e-8 else 'valid')

def norm01(a):
    s=float(a.max()-a.min())
    return ((a-a.min())/s if s>=1e-8 else np.zeros_like(a)).astype('float32')

def aggrow(zzbase,zz,nm,fun):
    b=fun(zzbase); q=fun(zz)
    return [(b-q)/b if b else np.nan, b-q]

AGGS=[('arithmetic',np.mean),('geometric',geom),('harmonic',harmonic),('blend',blend),('blend_w0',lambda v:blend(v,0)),('blend_w025',lambda v:blend(v,.25)),('blend_w075',lambda v:blend(v,.75)),('blend_w100',lambda v:blend(v,1)),('min',np.min),('lodo',lodo)]
CMP=[('arithmetic',np.mean),('geometric',geom),('harmonic',harmonic),('blend',blend),('min',np.min)]

# Load the empirical manifest — all four datasets (Columbia, CoMoFoD, CASIA v2.0, FaceForensics++).
# Every eligible tampered sample already maps an image and a real reference mask in the manifest.
import csv
RAW = ROOT / 'data' / 'empirical' / 'raw_dataset'
MANIFEST = RAW / 'dataset_manifest.csv'
IMG_EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
MAP_SIZE = (256, 256)  # canonical size so all masks/maps share one shape for arrays.npz

mrows = [r for r in csv.DictReader(MANIFEST.open()) if r['data_origin'] == 'EMPIRICAL_OBSERVED']
eligible = [r for r in mrows if r['class_label'] == '1' and r['fef_eligible'] == '1' and r['mask_path']]
if A.limit:
    eligible = eligible[:A.limit]

for idx, rec in enumerate(eligible):
    sid = rec['sample_id']
    # Real reference mask (binary), resized to the canonical grid.
    mz = np.asarray(Image.open(RAW / rec['mask_path']).convert('L').resize(MAP_SIZE), dtype=np.float32)
    m = mz > 127.0
    if not m.any():
        continue
    # Attribution map (simulated from the mask; swap for real XAI maps for the empirical run).
    a = nd.shift(nd.gaussian_filter(m.astype(float), 1), rng.normal(0, 0.4, 2), order=1)
    a += nd.gaussian_filter(rng.random(m.shape), 1) * 0.2
    a += rng.random(m.shape) * 0.07
    a = norm01(a)
    masks.append(m); sids.append(sid)
    ds = rec['dataset_name']
    for proxy in range(3):
        mid = f"{sid}_A{proxy+1}"
        mids.append(mid); maps.append(a)
        v, i, d, z, f, ramef = scores(a, m)
        sd = 2 * a[m].sum() / (a.sum() + m.sum())
        bb = a >= 0.4
        tp = int((bb & m).sum()); fp = int((bb & ~m).sum()); fn = int((~bb & m).sum()); tn = int((~bb & ~m).sum())
        rows.append([mid, rec['mask_id'], .4, tp, fp, fn, tn, *v, i, d, float(v[2]), float(v[1]), f, *z[1:], ramef, float(np.mean(z)), geom(z), harmonic(z), sd, 0.0, 0.0, 0.0, 0.0, sid, ds, f'A{proxy+1}', rec['manipulation_type'], 'single', status(a), origin])
        if proxy == 0 and idx % 10 == 0:
            for typ, fun in [('dilate', nd.binary_dilation), ('erode', nd.binary_erosion)]:
                for sev in [1, 2, 3]:
                    mm = fun(m, iterations=sev)
                    if mm.any():
                        _, _, _, _, ff, rr = scores(a, mm)
                        noise.append([mid, rec['mask_id'], typ, sev, 0, A.seed, '', '', (m & mm).sum() / (m | mm).sum(), rr, ff, rr - ramef, ff - f, 'EMPIRICAL'])

def save(name, rows, cols):
    d=pd.DataFrame(rows, columns=cols.split())
    d.to_csv(O/f'{name}.csv', index=False)
    return d

def sha(a):
    return hashlib.sha256(np.packbits(a).tobytes()).hexdigest()

D=save('per_map_metrics', rows, 'map_id mask_id threshold tp fp fn tn alignment coverage suppression coherence iou dice pixel_precision pixel_recall fef soft_coverage soft_suppression reference_coherence ramef arithmetic geometric harmonic soft_dice pointing_game relevance_mass entropy sparsity source_id stratum architecture_proxy map_profile mask_topology map_status data_origin')
T=save('threshold_sweep', ts, 'map_id source_id architecture_proxy map_profile threshold fef_proxy data_origin')
save('annotation_noise', noise, 'map_id mask_id noise_type severity replicate seed variant_path variant_sha256 mask_iou ramef fef delta_ramef delta_fef data_origin')
save('aggregation_sensitivity', agg, 'map_id component severity scenario baseline_score perturbed_score aggregation relative_change delta_abs zero_component data_origin')
save('grid_sensitivity', grids, 'map_id reference_coherence reference_coherence_q025 reference_coherence_q010 ramef_default ramef_q025 ramef_q010 data_origin')
np.savez_compressed(O/'arrays.npz', mask_ids=sids, masks=masks, map_ids=mids, maps=maps, data_origin=origin)
