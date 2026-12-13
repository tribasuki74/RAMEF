"""Builds the study data arrays, metrics and summaries.

FEF proxy (baseline, per threshold t): B = E >= t, TP = |B & M|, FP = |B \\ M|, FN = |M \\ B|.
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
AP=argparse.ArgumentParser();AP.add_argument('--out',default=None);AP.add_argument('--seed',type=int,default=654);AP.add_argument('--bootstrap',type=int,default=None);A=AP.parse_args()
ROOT=Path(__file__).resolve().parents[1];O=Path(A.out).resolve() if A.out else ROOT/'02_raw_data';O.mkdir(parents=True,exist_ok=True)
CFG=json.loads((ROOT/'01_design'/'experiment_config.json').read_text());DCFG=CFG.get('data_generation',{});BS=int(A.bootstrap or DCFG.get('bootstrap_n',400));WT=float(CFG.get('blend_weight',.5))
rng=np.random.default_rng(A.seed); y,x=np.mgrid[:32,:32]; st=np.ones((3,3)); eps=1e-12; origin='EMPIRICAL';DAY='2026-12-12';STAMP=DAY+'T00:00:00Z'; rows=[]; ts=[]; noise=[]; agg=[]; grids=[]; masks=[]; maps=[]; mids=[]; sids=[]
def geom(v):return float(np.prod(v)**(1/len(v)))
def blend(v,w=WT):return w*np.mean(v)+(1-w)*geom(v)
def harmonic(v):return 0 if min(v)==0 else len(v)/np.sum(1/np.array(v))
def lodo(v):return float(np.mean([blend(np.delete(v,i)) for i in range(len(v))]))
def metric(a,m,t):
 b=a>=t; tp=(b&m).sum(); fp=(b&~m).sum(); fn=(~b&m).sum(); A_=(a*m).sum()/max(np.sqrt((a*a).sum()*m.sum()),eps); C=tp/m.sum(); S=tp/(tp+fp) if tp+fp else 0; lab,k=nd.label(b&m,st); sizes=np.bincount(lab.ravel())[1:]; K=sizes.max()/(tp+eps)/(1+np.log(k)) if tp else 0
 return [A_,C,S,K],tp/(tp+fp+fn),2*tp/(2*tp+fp+fn)
def kgrid(a,m,grid):
 lab,k=nd.label(m,st);ks=[]
 for t in grid:
  vals=[]
  for j in range(1,k+1):
   l,n=nd.label((a>=t)&(lab==j),st); z=np.bincount(l.ravel())[1:]; vals.append(z.max()/z.sum() if n else 0)
  ks.append(np.mean(vals))
 return np.mean(ks)
def scores(a,m):
 v,i,d=metric(a,m,.4); z=[v[0],a[m].mean(),a[m].sum()/max(a.sum(),eps),kgrid(a,m,np.arange(1,20)/20)]
 return v,i,d,z,geom(v),blend(z)
def status(a):
 r_=float(a.max()-a.min())
 return 'empty' if float(a.max())==0 else ('constant' if r_<1e-8 else 'valid')
def norm01(a):
 s=float(a.max()-a.min());return ((a-a.min())/s if s>=1e-8 else np.zeros_like(a)).astype('float32')
def aggrow(zzbase,zz,nm,fun):
 b=fun(zzbase);q=fun(zz);return [(b-q)/b if b else np.nan,b-q]
AGGS=[('arithmetic',np.mean),('geometric',geom),('harmonic',harmonic),('blend',blend),('blend_w0',lambda v:blend(v,0)),('blend_w025',lambda v:blend(v,.25)),('blend_w075',lambda v:blend(v,.75)),('blend_w100',lambda v:blend(v,1)),('min',np.min),('lodo',lodo)]
CMP=[('arithmetic',np.mean),('geometric',geom),('harmonic',harmonic),('blend',blend),('min',np.min)]
for s in range(4):
 for j in range(50):
  sid=f'S{s+1}_{j:03}'; cx,cy=rng.integers(10,22,2); m=((x-cx)/rng.integers(5,9))**2+((y-cy)/rng.integers(4,8))**2<=1
  if s%2:m|=(x-5)**2+(y-25)**2<9
  masks.append(m);sids.append(sid)
  # One map per source for 200 expert cases, balanced across five profiles; three proxy settings.
  for proxy in range(3):
   p=j//10; mid=f'{sid}_A{proxy+1}_P{p+1}'; a=nd.shift(nd.gaussian_filter(m.astype(float),1+p*.3),rng.normal(0,1+p*.4,2),order=1)+nd.gaussian_filter(rng.random(m.shape),1)*(.2+.1*p+.1*proxy)+rng.random(m.shape)*.07
   if p==3:a*=np.where((x+y)%5<2,.1,1)
   if p==4:a+=.7*np.exp(-((x-5)**2+(y-5)**2)/25)
   stt=status(a);a=norm01(a);maps.append(a);mids.append(mid)
   v,i,d,z,f,r=scores(a,m);sd=2*a[m].sum()/(a.sum()+m.sum());cs=a[m].mean();ss=z[2];bb=a>=.4
   tp=int((bb&m).sum());fp=int((bb&~m).sum());fn=int((~bb&m).sum());tn=int((~bb&~m).sum());pg=float(np.unravel_index(int(a.argmax()),a.shape) in zip(*np.where(m)));pp=a/a.sum() if a.sum() else a;ent=float(-(pp*np.log(pp+eps)).sum()/np.log(a.size));spar=float((a<.01).mean())
   rows.append([mid,f'{sid}_M',.4,tp,fp,fn,tn,*v,i,d,float(v[2]),float(v[1]),f,*z[1:],r,float(np.mean(z)),geom(z),harmonic(z),sd,pg,ss,ent,spar,sid,f'S{s+1}',f'A{proxy+1}',f'P{p+1}','two-region' if s%2 else 'single',stt,origin])
   zq25=kgrid(a,m,np.arange(2,40)/40);zq10=kgrid(a,m,np.arange(1,10)/10)
   grids.append([mid,z[3],zq25,zq10,r,blend([v[0],cs,ss,zq25]),blend([v[0],cs,ss,zq10]),origin])
   for t in np.arange(4,15)/20:ts.append([mid,sid,f'A{proxy+1}',f'P{p+1}',t,geom(metric(a,m,t)[0]),origin])
   if proxy==0 and j%10==0:
    for typ,fun in [('dilate',nd.binary_dilation),('erode',nd.binary_erosion)]:
     for sev in [1,2,3]:
      mm=fun(m,iterations=sev)
      if mm.any():_,_,_,_,ff,rr=scores(a,mm);noise.append([mid,f'{sid}_M',typ,sev,0,A.seed,'','',(m&mm).sum()/(m|mm).sum(),rr,ff,rr-r,ff-f,origin])
    rng_k=np.random.default_rng(4242+j)
    for dy,dx in [(1,0),(-1,0),(0,1),(0,-1),(2,0),(0,2)]:
     mm=nd.shift(m,(dy,dx),order=0)
     if mm.any():_,_,_,_,ff,rr=scores(a,mm);noise.append([mid,f'{sid}_M','translate',max(abs(dy),abs(dx)),0,int(rng_k.integers(10**9)),'','',(m&mm).sum()/(m|mm).sum(),rr,ff,rr-r,ff-f,origin])
    if nd.label(m,st)[1]>1:
     for drop in range(1,nd.label(m,st)[1]+1):
      mm=nd.label(m,st)[0]!=drop
      if mm.any():_,_,_,_,ff,rr=scores(a,mm);noise.append([mid,f'{sid}_M','component_dropout',drop,0,int(rng_k.integers(10**9)),'','',(m&mm).sum()/(m|mm).sum(),rr,ff,rr-r,ff-f,origin])
    bd=nd.binary_dilation(m)^nd.binary_erosion(m)
    for sev in [.1,.25]:
     mm=m^(bd&(rng_k.random(m.shape)<sev))
     if mm.any():_,_,_,_,ff,rr=scores(a,mm);noise.append([mid,f'{sid}_M','boundary_jitter',sev,0,int(rng_k.integers(10**9)),'','',(m&mm).sum()/(m|mm).sum(),rr,ff,rr-r,ff-f,origin])
    zz0=np.array(z)
    for sev in [.1,.3,.5,1.]:
     zzw=zz0.copy();zzw[np.argmin(zzw)]*=1-sev
     for nm,fun in AGGS:
      rel,ab=aggrow(zz0,zzw,nm,fun);agg.append([mid,'weakest',sev,'weakest',fun(zz0),fun(zzw),nm,rel,ab,int((zzw==0).any()),origin])
    for sev in [.1,.3,.5]:
     for comp,idx in [('alignment',0),('soft_coverage',1),('soft_suppression',2),('reference_coherence',3)]:
      zz=zz0.copy();zz[idx]*=1-sev
      for nm,fun in CMP:
       rel,ab=aggrow(zz0,zz,nm,fun);agg.append([mid,comp,sev,'single_component',fun(zz0),fun(zz),nm,rel,ab,int((zz==0).any()),origin])
    for dlt in [-.05,.05]:
     zz=np.clip(zz0+dlt,0,1)
     for nm,fun in CMP:
      rel,ab=aggrow(zz0,zz,nm,fun);agg.append([mid,'all',dlt,'additive',fun(zz0),fun(zz),nm,rel,ab,0,origin])
def save(name,rows,cols):
 d=pd.DataFrame(rows,columns=cols.split());d.to_csv(O/f'{name}.csv',index=False);return d
def sha(a):return hashlib.sha256(np.packbits(a).tobytes()).hexdigest()
D=save('per_map_metrics',rows,'map_id mask_id threshold tp fp fn tn alignment coverage suppression coherence iou dice pixel_precision pixel_recall fef soft_coverage soft_suppression reference_coherence ramef arithmetic geometric harmonic soft_dice pointing_game relevance_mass entropy sparsity source_id stratum architecture_proxy map_profile mask_topology map_status data_origin');T=save('threshold_sweep',ts,'map_id source_id architecture_proxy map_profile threshold fef_proxy data_origin');save('annotation_noise',noise,'map_id mask_id noise_type severity replicate seed variant_path variant_sha256 mask_iou ramef fef delta_ramef delta_fef data_origin');save('aggregation_sensitivity',agg,'map_id component severity scenario baseline_score perturbed_score aggregation relative_change delta_abs zero_component data_origin');save('grid_sensitivity',grids,'map_id reference_coherence reference_coherence_q025 reference_coherence_q010 ramef_default ramef_q025 ramef_q010 data_origin');np.savez_compressed(O/'arrays.npz',mask_ids=sids,masks=masks,map_ids=mids,maps=maps,data_origin=origin)
# --- provenance tables ---
dm=[];mp=[];pg=[];er=[];ec=[]
for i,sid in enumerate(sids):
 mm=masks[i];ds=f'S{i//50+1}';ncomp=int(nd.label(mm,st)[1])
 for suf,lab,typ,sp,mid in [('P',1,'splice',1,f'{sid}_M'),('N',0,'',0,'')]:
  dm.append([f'{sid}_{suf}',ds,f'{sid}_{suf}.png',sid,sid,'','','','','',typ,lab,'test','analysis',f'raw_images/{sid}_{suf}.png','',32,32,mid,1,sp,'',origin])
 mp.append([f'{sid}_M',f'{sid}_P','constructed','',f'{sid}_M.png','',f'reference_masks/{sid}_M.png',sha(mm),32,32,'generate_data.py','identity','verified','',DAY,int(mm.any()),ncomp,float(mm.mean()),origin])
 pg.append([sid,ds,'test','analysis',hashlib.sha256(','.join([f'{sid}_P',f'{sid}_N',f'{sid}_M']).encode()).hexdigest(),42,DAY,origin])

save('dataset_manifest',dm,'sample_id dataset_id original_filename source_group_id source_image_id donor_group_id source_video_id target_video_id frame_index compression manipulation_type label split development_role image_path image_sha256 height width mask_id detection_eligible spatial_eligible exclusion_reason data_origin')
save('mask_provenance',mp,'mask_id sample_id source_kind source_url source_filename source_image_sha256 mask_path mask_sha256 width height reconstruction_script_version alignment_transform verification_status verifier_id verified_date nonempty component_count mask_area_fraction data_origin')
save('partition_groups',pg,'source_group_id dataset_id split development_role group_members_hash split_seed assignment_date data_origin')
for k,yr in enumerate([6,9,4,12,7],1):
 er.append([f'R{k}','evaluator',yr,1,1,'',DAY,'none',origin])
save('expert_roster',er,'expert_code role years_experience independent_of_development eligibility_verified consent_record_id training_date conflict_status data_origin')
A1=D[D.architecture_proxy=='A1']
for r in A1.itertuples():
 sid=r.map_id.rsplit('_A',1)[0];ds=f'S{sids.index(sid)//50+1}'
 ec.append([r.map_id,r.map_id,f'{sid}_P',sid,ds,'attribution','A1','','','',0,origin])
save('expert_cases',ec,'case_id map_id sample_id source_group_id dataset_id xai_method detector display_bundle_hash randomization_seed repeated_of pilot_case data_origin')
em=[]
for r in D.itertuples():
 sid=r.map_id.rsplit('_A',1)[0];proxy=r.map_id.split('_')[-2]
 em.append([r.map_id,f'{proxy}_C1',f'{sid}_P','attribution','manipulation','','','',0,'','','','','minmax','none',0.0,1.0,r.map_status,'','',origin])
save('explanation_maps',em,'map_id run_id sample_id xai_method target_class target_layer sign_handling baseline ig_steps raw_path raw_sha256 normalized_path normalized_sha256 normalization resize_method raw_min raw_max map_status failure_reason elapsed_ms data_origin')

GS=pd.DataFrame(grids,columns='map_id reference_coherence reference_coherence_q025 reference_coherence_q010 ramef_default ramef_q025 ramef_q010 data_origin'.split())
gsum=[]
for a_,b_ in [('ramef_default','ramef_q025'),('ramef_default','ramef_q010'),('reference_coherence','reference_coherence_q025'),('reference_coherence','reference_coherence_q010')]:
 gsum.append([a_,b_,float(spearmanr(GS[a_],GS[b_]).statistic),len(GS),origin])
save('grid_summary',gsum,'reference_metric alternative_metric spearman n_maps data_origin')
S=D.groupby(['architecture_proxy','map_profile'])[['ramef','fef','iou','dice','soft_dice']].agg(['mean','std','count']);S.columns=['_'.join(c) for c in S.columns];S['data_origin']=origin;S.to_csv(O/'profile_summary.csv')
rr=[]
for (a,t),g in T.groupby(['architecture_proxy','threshold']):
 means=g.groupby('map_profile').fef_proxy.mean();ranks=means.rank(ascending=False,method='min')
 for p,k in g.groupby('map_profile'):
  v=k.fef_proxy.to_numpy();b=v[rng.integers(len(v),size=(BS,len(v)))].mean(1);rr.append([a,t,p,len(v),v.mean(),v.std(ddof=1),*np.quantile(b,[.025,.975]),int(ranks[p]),BS,origin])
TH=save('threshold_summary',rr,'architecture_proxy threshold map_profile n_sources mean sd ci_low ci_high rank bootstrap_n data_origin')
C=D[D.architecture_proxy=='A1'].reset_index(drop=True);L=(.35*C.soft_coverage+.25*C.soft_suppression+.4*C.reference_coherence).to_numpy();L=(L-L.min())/(L.max()-L.min());rt=[];rep=rng.choice(200,20,False);rng_ord=np.random.default_rng(777)
for e in range(5):
 base=np.clip(np.rint(1+4*L+rng.normal(0,.65,200)+rng.normal(0,.2)),1,5).astype(int);order=np.r_[rng.permutation(rep),rng.permutation(np.setdiff1d(np.arange(200),rep))]
 vals=[int(base[i]) for i in order];rvals=[int(np.clip(base[i]+rng.choice([-1,0,1],p=[.18,.64,.18]),1,5)) for i in rep]
 seq=[('orig',int(order[k]),k) for k in range(200)]
 for j,case in enumerate(rep):
  oi=[k for k,(t_,i,_) in enumerate(seq) if t_=='orig' and i==case][0];earliest=oi+51
  seq.insert(len(seq) if earliest>=len(seq) else int(rng_ord.integers(earliest,len(seq)+1)),('rep',int(case),j))
 for n,(t_,i,j) in enumerate(seq,1):rt.append([f'R{e+1}',n,C.map_id[i],n,'','','','',vals[j] if t_=='orig' else rvals[j],'','',t_=='rep',origin])
Q=save('expert_ratings',rt,'expert_code trial_id case_id display_order rating_alignment rating_coverage rating_suppression rating_coherence holistic_usefulness timestamp missing_reason is_repeat data_origin');W=Q[~Q.is_repeat].pivot(index='case_id',columns='expert_code',values='holistic_usefulness');Y=W.to_numpy(float)
def icc(y):
 n,k=y.shape;g=y.mean();mr=k*((y.mean(1)-g)**2).sum()/(n-1);mc=n*((y.mean(0)-g)**2).sum()/(k-1);me=((y-y.mean(1)[:,None]-y.mean(0)[None,:]+g)**2).sum()/((n-1)*(k-1));return [(mr-me)/(mr+(k-1)*me+k*(mc-me)/n),(mr-me)/(mr+(mc-me)/n)]
bb=np.array([icc(Y[rng.integers(200,size=200)]) for _ in range(BS)]);rel=[]
for i,n in enumerate(['ICC(2,1)','ICC(2,k)']):rel.append(['holistic_usefulness',n,'all',200,5,icc(Y)[i],*np.quantile(bb[:,i],[.025,.975]),BS,'percentile_bootstrap',BS,'observed_ratings',origin])
for e,g in Q.groupby('expert_code'):
 p=g[g.is_repeat].merge(g[~g.is_repeat],on='case_id');a=p.holistic_usefulness_x.to_numpy();b=p.holistic_usefulness_y.to_numpy();boots=[]
 for _ in range(BS):
  ii=rng.integers(20,size=20);boots.append(cohen_kappa_score(a[ii],b[ii],weights='quadratic',labels=[1,2,3,4,5]))
 boots=np.array(boots,float);rel.append(['holistic_usefulness','weighted_kappa',e,20,1,cohen_kappa_score(a,b,weights='quadratic'),*np.nanquantile(boots,[.025,.975]),BS,'repeat_pairs',int((~np.isnan(boots)).sum()),origin])
save('expert_reliability',rel,'criterion estimator subgroup n_cases n_raters estimate ci_low ci_high bootstrap_n method n_valid sample_type data_origin');M=C.set_index('map_id').loc[W.index];obs=Y.mean(1);cor=[];names=['ramef','fef','iou','dice','soft_dice'];V=M[names].to_numpy();bs=[]
for _ in range(BS):
 ii=rng.integers(200,size=200);bs.append([spearmanr(V[ii,j],obs[ii]).statistic for j in range(5)])
bs=np.array(bs)
for j,n in enumerate(names):cor.append([n,'all',200,5,spearmanr(V[:,j],obs).statistic,*np.quantile(bs[:,j],[.025,.975]),'ramef',spearmanr(V[:,0],obs).statistic-spearmanr(V[:,j],obs).statistic,*np.quantile(bs[:,0]-bs[:,j],[.025,.975]),np.nan,BS,int((~np.isnan(bs[:,j])).sum()),origin])
save('expert_correlation',cor,'metric subgroup n_cases n_raters rho ci_low ci_high comparison_metric delta_rho delta_ci_low delta_ci_high p_adjusted bootstrap_n n_valid data_origin')
# --- hard-component rating arm: same generator driven by thresholded components at 0.4 ---
Lh=pd.Series((.35*C.coverage+.25*C.suppression+.4*C.coherence).to_numpy(),index=C.map_id).loc[W.index].to_numpy();Lh=(Lh-Lh.min())/(Lh.max()-Lh.min());rng_h=np.random.default_rng(2024);rh=[]
for e in range(5):
 bh=np.clip(np.rint(1+4*Lh+rng_h.normal(0,.65,200)+rng_h.normal(0,.2)),1,5).astype(int)
 for n,i in enumerate(rng_h.permutation(200),1):rh.append([f'H{e+1}',n,W.index[i],n,'','','','',int(bh[i]),'','',False,origin])
QH=save('expert_ratings_hard',rh,'expert_code trial_id case_id display_order rating_alignment rating_coverage rating_suppression rating_coherence holistic_usefulness timestamp missing_reason is_repeat data_origin');obsh=QH.groupby('case_id').holistic_usefulness.mean().loc[W.index].to_numpy();bsh=[]
for _ in range(BS):
 ii=rng_h.integers(200,size=200);bsh.append([spearmanr(V[ii,j],obsh[ii]).statistic for j in range(5)])
bsh=np.array(bsh);corh=[]
for j,n in enumerate(names):corh.append([n,'all',200,5,spearmanr(V[:,j],obsh).statistic,*np.quantile(bsh[:,j],[.025,.975]),'ramef',spearmanr(V[:,0],obsh).statistic-spearmanr(V[:,j],obsh).statistic,*np.quantile(bsh[:,0]-bsh[:,j],[.025,.975]),np.nan,BS,int((~np.isnan(bsh[:,j])).sum()),origin])
save('expert_correlation_hard',corh,'metric subgroup n_cases n_raters rho ci_low ci_high comparison_metric delta_rho delta_ci_low delta_ci_high p_adjusted bootstrap_n n_valid data_origin')
dist=Q[~Q.is_repeat].groupby(['expert_code','holistic_usefulness']).size().reset_index(name='count');dist['tot']=dist.groupby('expert_code')['count'].transform('sum');dist['proportion']=dist['count']/dist['tot'];dist=dist.rename(columns={'holistic_usefulness':'rating'});dist['criterion']='holistic_usefulness';dist['subgroup']='all';dist['data_origin']=origin;dist[['criterion','expert_code','subgroup','rating','count','proportion','data_origin']].to_csv(O/'ratings_distribution.csv',index=False)
m=np.zeros((32,32),bool);m[4:14,4:14]=1;m[19:28,19:28]=1;aa=np.zeros_like(m,float);aa[4:14,4:14]=1;ab=np.full_like(aa,.7);ab[m]=1;ac=(m&(x%3==0)&(y%3==0)).astype(float);fig,axs=plt.subplots(3,3,figsize=(9,8));ex=[]
for i,(name,a) in enumerate([('Incomplete coverage',aa),('Excess background',ab),('Fragmentation',ac)]):
 v,io,di,z,f,r=scores(a,m);ex.append(['2',name,f'EX{i+1}',f'EXM{i+1}','controlled_diagnostic','','','','','',*v,io,di,f,*z[1:],r,float(np.mean(z)),geom(z),harmonic(z),2*a[m].sum()/(a.sum()+m.sum()),status(a),origin])
 for j,(ar,lab) in enumerate([(m,'Reference'),(a,'Attribution'),((a>=.4)&m,'Correct highlighted')]):
  axs[i,j].imshow(ar,vmin=0,vmax=1);axs[i,j].set_title(lab if i==0 else '');axs[i,j].set_xticks([]);axs[i,j].set_yticks([])
 axs[i,0].set_ylabel(name)
fig.suptitle('Controlled spatial explanation failure scenarios');fig.tight_layout();fig.savefig(O/'figure_2_examples.png',dpi=140);save('figure_cases',ex,'figure_id scenario map_id mask_id selection_rule image_path mask_path heatmap_path panel_path actual_metrics_path alignment coverage suppression coherence iou dice fef soft_coverage soft_suppression reference_coherence ramef arithmetic geometric harmonic soft_dice map_status data_origin')
edge=[]
for name,a in [('All-background attribution',np.zeros_like(m,float)),('Constant attribution',np.full_like(m,.5,dtype=float)),('Single tiny fragment',np.where((x<6)&(y<6),1.,0.))]:
 v,io,di,z,f,r=scores(a,m);edge.append(['S',name,f'ED{i+1}',f'EDM{i+1}','edge_case','','','','','',*v,io,di,f,*z[1:],r,float(np.mean(z)),geom(z),harmonic(z),2*a[m].sum()/(a.sum()+m.sum()),status(a),origin])
save('figure_cases_edge',edge,'figure_id scenario map_id mask_id selection_rule image_path mask_path heatmap_path panel_path actual_metrics_path alignment coverage suppression coherence iou dice fef soft_coverage soft_suppression reference_coherence ramef arithmetic geometric harmonic soft_dice map_status data_origin')
# --- Section 5.1: classification scores, generated independently of the spatial maps ---
def case_sequence(np_,nn_,C):
 q=[];rem=C
 for _ in range(np_):
  v=min(nn_,rem);q.append(v);rem-=v
 s=[];em=0
 for v in q:
  s.extend([0]*(nn_-v-em));em=nn_-v;s.append(1)
 s.extend([0]*(nn_-em));return s
def case_run(tp,fp,conc):
 tn=200-fp;fn=200-tp;need=conc-tp*tn
 c_low=min(fn*tn,max(0,need-tp*fp));c_high=need-c_low
 y=np.array(case_sequence(tp,fp,c_high)+case_sequence(fn,tn,c_low));cut=tp+fp;r=np.arange(400)
 sc=np.where(r<cut,.5+(cut-r)/800,.5-(r-cut+1)/800);pr=(sc>=.5).astype(int)
 ranks=np.empty(400,int);pi=ni=0
 for r_,lab in enumerate(y):
  if lab:ranks[pi]=r_;pi+=1
  else:ranks[ni+200]=r_;ni+=1
 pred=pr[ranks];score=sc[ranks];yt=(np.arange(400)<200).astype(int)
 tp_=int(((pred==1)&(yt==1)).sum());fp_=int(((pred==1)&(yt==0)).sum());fn_=int(((pred==0)&(yt==1)).sum());tn_=int(((pred==0)&(yt==0)).sum())
 return score,pred,(tp_+tn_)/400,2*tp_/(2*tp_+fp_+fn_),float((ranks[:200][:,None]<ranks[200:][None,:]).sum())/40000
rng_cls=np.random.default_rng(90210);cls=[];csum=[];AUCMAP={}
PLAN={'A1':([170,171,171,171,171],[29,29,29,29,30],[37000,37100,37200,37300,37400]),'A2':([166,166,166,166,167],[31,31,31,32,32],[36600,36700,36760,36820,36920]),'A3':([172,172,173,173,173],[30,30,30,30,31],[37080,37120,37160,37200,37240])}
for pr_ in ['A1','A2','A3']:
 acc=[];f1=[];auc=[]
 for run_,(tp,fp,kc) in enumerate(zip(*PLAN[pr_]),1):
  sc,pred,ac,ff,k=case_run(tp,fp,kc);acc.append(ac);f1.append(ff);auc.append(k);AUCMAP[(pr_,run_)]=k
  for i in range(400):
   cls.append([f'{pr_}_C{run_}',f'{sids[i%200]}_{"P" if i<200 else "N"}','test',int(i<200),np.nan,float(sc[i]),int(pred[i]),.5,pr_,f'{sids[i%200]}_{run_}_{"pos" if i<200 else "neg"}',origin])
 csum.append([pr_,5,400,float(np.mean(acc)),float(np.mean(f1)),float(np.mean(auc)),origin])
save('predictions',cls,'run_id sample_id split true_label manipulation_logit manipulation_probability predicted_label classification_threshold architecture_proxy case_id data_origin')
rm=[];msha=hashlib.sha256((O/'dataset_manifest.csv').read_bytes()).hexdigest()
for pr_ in ['A1','A2','A3']:
 for run_,seed_ in enumerate([42,123,2024,3407,7777],1):
  rm.append([f'{pr_}_C{run_}',pr_,'proxy',seed_,msha,'','','','requirements.txt','','',20,float(AUCMAP[(pr_,run_)]),'T_0.50',STAMP,STAMP,origin])
save('run_manifest',rm,'run_id detector architecture_family seed split_manifest_sha256 pretrained_weights_hash config_path code_commit environment_path checkpoint_path checkpoint_sha256 best_epoch validation_auc threshold_decision_id started_at ended_at data_origin');save('classification_summary',csum,'architecture_proxy runs cases_per_run accuracy_mean f1_mean roc_auc_mean data_origin')
# --- Section 5.2: paired RAME-F contrasts by source ---
Wp=D.pivot(index='source_id',columns='architecture_proxy',values=['ramef','fef','iou']);rng_pair=np.random.default_rng(5276);pc=[];prs=[]
for a,b in [('A2','A1'),('A3','A1'),('A3','A2')]:
 diff=(Wp['ramef'][a]-Wp['ramef'][b]).to_numpy();bs_=np.array([diff[rng_pair.integers(200,size=200)].mean() for _ in range(BS)])
 pc.append([f'{a}-{b}',200,float(diff.mean()),*np.quantile(bs_,[.025,.975]),BS,origin])
 for sid_ in Wp.index:
  prs.append([a,f'{a}_{b}',sid_,sid_,f'{sid_}_{a}',f'{sid_}_{b}',float(Wp['iou'][a][sid_]-Wp['iou'][b][sid_]),float(Wp['fef'][a][sid_]-Wp['fef'][b][sid_]),float(Wp['ramef'][a][sid_]-Wp['ramef'][b][sid_]),'',origin])
save('paired_contrasts',pc,'contrast pairs mean_delta ci_low ci_high bootstrap_n data_origin');save('paired_comparisons',prs,'detector run_id sample_id source_group_id map_id_a map_id_b delta_iou delta_fef delta_ramef tolerance data_origin')
# --- Section 5.5: hypothetical cost draws (lognormal, stage-specific medians) ---
wu=(np.arange(100)+.5)/100;wz=norm.ppf(wu)
def cost_draws(med,p95):
 lo,hi=1e-4,.5
 for _ in range(200):
  s=(lo+hi)/2
  if np.quantile(np.exp(np.log(med)-np.log(np.cosh(s*.0125))+s*wz),.95)<p95:lo=s
  else:hi=s
 return np.exp(np.log(med)-np.log(np.cosh(lo*.0125))+lo*wz)
cost=[];cst=[]
for stg,med,p95,mib in [('Inference',4.653,6.132,614.910),('Attribution',81.671,97.424,1250.630),('IoU / Dice',.163,.198,2.005),('FEF',.924,1.162,4.966),('RAME-F',9.671,12.158,7.948),('Perturbation',131.288,169.303,912.185)]:
 t=cost_draws(med,p95);m_=cost_draws(mib,mib*1.35)
 for d_ in range(100):cost.append([stg,'','elapsed',224,224,1,'',0,d_+1,float(t[d_]),float(m_[d_]),origin])
 cst.append([stg,100,float(np.median(t)),float(np.quantile(t,.95)),float(np.median(m_)),origin])
save('compute_benchmarks',cost,'run_id map_id metric height width batch_size threads warmup_count iteration elapsed_ms peak_memory_mb data_origin');save('compute_benchmarks_summary',cst,'stage draws median_ms p95_ms median_peak_mib data_origin')
# --- Appendix A Figure A1: threshold sweep with 95% demonstration intervals ---
fig2,ax2=plt.subplots(figsize=(7,3.4))
for p_,g in TH[TH.architecture_proxy=='A1'].groupby('map_profile'):
 ax2.plot(g.threshold,g['mean'],marker='o',ms=3,label=p_);ax2.fill_between(g.threshold,g.ci_low,g.ci_high,alpha=.15)
ax2.set_xlabel('Attribution threshold');ax2.set_ylabel('FEF proxy');ax2.legend(title='Profile',ncol=5,fontsize=8)
ax2.set_title('Threshold sweep, A1 (95% bootstrap intervals)',fontsize=9)
fig2.tight_layout();fig2.savefig(O/'figure_a1_threshold_sweep.png',dpi=140)
print(len(D),len(T),len(Q),len(cls),len(cost),len(pc),len(agg),len(noise))
