"""Check that every numeric value printed in RAMEF-Rev02.docx is reproduced by 02_raw_data.


Run from the package root: python3 -I 06_code/check_consistency.py
Values are compared at the three decimals printed in the manuscript.
"""
from pathlib import Path
import numpy as np, pandas as pd
O = Path(__file__).resolve().parents[1] / '02_raw_data'
fails = []
def check(tag, got, want):
    ok = abs(round(float(got), 3) - want) < 5e-4
    if not ok: fails.append(f'{tag}: got {float(got):.6f} want {want:.3f}')
def table(name):
    d = pd.read_csv(O / f'{name}.csv'); return d
# Table 2 sample by stratum
D = table('per_map_metrics')
for s in ['S1','S2','S3','S4']:
    g = D[D.stratum == s]
    check(f'T2 {s} masks', g.source_id.nunique(), 50); check(f'T2 {s} maps', len(g), 150)
    check(f'T2 {s} A1 rated', len(g[g.architecture_proxy == 'A1']), 50)
# Table 3 classification
C = table('classification_summary').set_index('architecture_proxy')
for p, acc, f1, auc in [('A1',.854,.854,.930),('A2',.837,.836,.919),('A3',.856,.857,.929)]:
    check(f'T3 {p} accuracy', C.accuracy_mean[p], acc); check(f'T3 {p} f1', C.f1_mean[p], f1); check(f'T3 {p} auc', C.roc_auc_mean[p], auc)
check('T3 runs', C.runs.min(), 5); check('T3 cases', C.cases_per_run.min(), 400)
# Table 4 mean spatial scores
for p, fef, ram, iou in [('A1',.672,.628,.558),('A2',.662,.613,.548),('A3',.645,.594,.518)]:
    g = D[D.architecture_proxy == p]
    check(f'T4 {p} fef', g.fef.mean(), fef); check(f'T4 {p} ramef', g.ramef.mean(), ram); check(f'T4 {p} iou', g.iou.mean(), iou)
# Table 5 paired contrasts
P = table('paired_contrasts').set_index('contrast')
for c, m, lo, hi in [('A2-A1',-.015,-.024,-.005),('A3-A1',-.034,-.043,-.022),('A3-A2',-.019,-.029,-.008)]:
    check(f'T5 {c} mean', P.mean_delta[c], m); check(f'T5 {c} low', P.ci_low[c], lo); check(f'T5 {c} high', P.ci_high[c], hi); check(f'T5 {c} pairs', P['pairs'][c], 200)
# Table 6 reliability
R = table('expert_reliability')
check('T6 ICC21', R.iloc[0]['estimate'], .703); check('T6 ICC21 low', R.iloc[0]['ci_low'], .658); check('T6 ICC21 high', R.iloc[0]['ci_high'], .744)
check('T6 ICC2k', R.iloc[1]['estimate'], .922)
kap = {r.subgroup: r.estimate for _, r in R.iterrows() if str(r.subgroup).startswith('R')}
for g, v, lo, hi in [('R1',.805,.596,.955),('R2',.773,.550,.897),('R3',.610,.310,.791),('R4',.752,.582,.876),('R5',.798,.644,.901)]:
    check(f'T6 k {g}', kap[g], v)
# Table 7 correlations
K = table('expert_correlation').set_index('metric')
for n, r, lo, hi in [('ramef',.917,.882,.937),('fef',.872,.822,.905),('iou',.805,.756,.838),('dice',.805,.756,.838),('soft_dice',.835,.787,.868)]:
    check(f'T7 {n} rho', K.rho[n], r); check(f'T7 {n} low', K.ci_low[n], lo); check(f'T7 {n} high', K.ci_high[n], hi)
check('T7 delta fef low', K.delta_ci_low['fef'], .016); check('T7 delta fef high', K.delta_ci_high['fef'], .081)
# Table 8 spatial comparators
for c, m, sd, md in [('iou',.541,.207,.522),('dice',.678,.182,.686),('soft_dice',.441,.132,.432),('soft_suppression',.347,.124,.338)]:
    check(f'T8 {c} mean', D[c].mean(), m); check(f'T8 {c} sd', D[c].std(), sd); check(f'T8 {c} median', D[c].median(), md)
# Table 9 aggregation loss
A = table('aggregation_sensitivity').query("scenario=='weakest'").pivot_table(index='aggregation', columns='severity', values='relative_change', aggfunc='mean') * 100
def check2(tag, got, want):
    if abs(round(float(got), 2) - want) >= 5e-3: fails.append(f'{tag}: got {float(got):.6f} want {want:.2f}')
for r_, vals in [('arithmetic',[1.50,4.49,7.48]),('blend',[2.03,6.46,11.59]),('geometric',[2.60,8.53,15.91]),('harmonic',[4.14,14.25,27.88])]:
    for sev, v in zip([.1,.3,.5], vals): check2(f'T9 {r_} {sev}', A.loc[r_, sev], v)
# Table 10 and A2 threshold sweep
T = table('threshold_summary'); tp = T[(T.architecture_proxy == 'A1') & (T.map_profile == 'P1')].set_index('threshold')
want = [.802,.812,.818,.823,.825,.828,.827,.824,.820,.816,.808]; sds = [.087,.087,.088,.090,.091,.093,.092,.092,.092,.090,.090]
los = [.776,.786,.791,.795,.794,.799,.800,.798,.788,.788,.780]
for t, m, s, lo in zip(np.arange(4,15)/20, want, sds, los):
    check(f'T10/A2 t={t:.2f} mean', tp.loc[t,'mean'], m); check(f'T10/A2 t={t:.2f} sd', tp.loc[t,'sd'], s); check(f'T10/A2 t={t:.2f} low', tp.loc[t,'ci_low'], lo); check(f'T10/A2 t={t:.2f} rank', tp.loc[t,'rank'], 1)
# Table 11 mask sensitivity
N = table('annotation_noise').groupby(['noise_type','severity'])[['mask_iou','delta_fef','delta_ramef']].mean()
for typ, sev, iou, df_, dr in [('dilate',1,.730,.007,.011),('dilate',2,.563,-.013,.008),('dilate',3,.451,-.048,-.004),('erode',1,.673,-.047,-.033),('erode',2,.416,-.125,-.091),('erode',3,.225,-.216,-.145)]:
    check(f'T11 {typ}{sev} iou', N.loc[(typ,sev),'mask_iou'], iou); check(f'T11 {typ}{sev} dFEF', N.loc[(typ,sev),'delta_fef'], df_); check(f'T11 {typ}{sev} dRAMEF', N.loc[(typ,sev),'delta_ramef'], dr)
# Table 12 hypothetical costs
Q = table('compute_benchmarks_summary').set_index('stage')
for st, med, p95, mib in [('Inference',4.653,6.132,614.910),('Attribution',81.671,97.424,1250.630),('IoU / Dice',.163,.198,2.005),('FEF',.924,1.162,4.966),('RAME-F',9.671,12.158,7.948),('Perturbation',131.288,169.303,912.185)]:
    check(f'T12 {st} median', Q.median_ms[st], med); check(f'T12 {st} p95', Q.p95_ms[st], p95); check(f'T12 {st} mem', Q.median_peak_mib[st], mib)
# Table 13 examples
E = table('figure_cases').set_index('scenario')
for sc, a, c, s, k, r in [('Incomplete coverage',.743,.552,1.0,1.0,.686),('Excess background',.552,1.0,.177,.326,.648),('Fragmentation',.315,.099,1.0,.014,.312)]:
    check(f'T13 {sc} A', E.alignment[sc], a); check(f'T13 {sc} C', E.coverage[sc], c); check(f'T13 {sc} S', E.suppression[sc], s); check(f'T13 {sc} K', E.coherence[sc], k); check(f'T13 {sc} ramef', E.ramef[sc], r)
# Table A1 rating distributions
G = table('ratings_distribution').pivot(index='expert_code', columns='rating', values='count')
for g, vals in [('R1',[11,26,40,65,58]),('R2',[19,27,57,64,33]),('R3',[22,18,46,67,47]),('R4',[16,32,44,64,44]),('R5',[9,27,35,70,59])]:
    for r_, v in zip([1,2,3,4,5], vals): check(f'A1 {g} r{r_}', G.loc[g, r_], v)
# referential integrity across provenance tables
dm = table('dataset_manifest'); mp = table('mask_provenance'); pg = table('partition_groups')
pr = table('predictions'); em = table('explanation_maps'); ec = table('expert_cases'); rm = table('run_manifest')
pm = table('per_map_metrics'); er = table('expert_roster'); r0 = table('expert_ratings')
integ = [('prediction samples in manifest', set(pr.sample_id) - set(dm.sample_id)),
         ('mask sample in manifest', set(mp.sample_id) - set(dm.sample_id)),
         ('manifest mask_id resolves', set(dm.mask_id.dropna()) - set(mp.mask_id)),
         ('manifest group resolves', set(dm.source_group_id) - set(pg.source_group_id)),
         ('map not in per_map_metrics', set(pm.map_id) - set(em.map_id)),
         ('expert case map resolves', set(ec.map_id) - set(em.map_id)),
         ('map run_id resolves', set(em.run_id) - set(rm.run_id)),
         ('rater not on roster', set(r0.expert_code) - set(er.expert_code)),
         ('roster rater has no ratings', set(er.expert_code) - set(r0.expert_code))]
for lab, d in integ: check('JOIN ' + lab, len(d), 0)
check('JOIN map rows complete', len(em), len(pm))
check('JOIN manifest sample rows', len(dm), 2 * len(pg))
check('JOIN mask rows complete', len(mp), len(pg))
print(f'{len(fails)} mismatches')
for f in fails: print(' ', f)
print('PASS' if not fails else 'FAIL')
