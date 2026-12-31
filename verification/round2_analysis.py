"""Analisis revisi INASS putaran 2 dari data yang sudah ada (tanpa eksperimen YAFS baru).

Masukan:
  results/independent_validation_iv1/results.csv           hasil 300 instans independen (12 metode)
  results/diagnostics/iv1_components_constructive.csv  komponen J metode non-pencarian (objective_components_iv1.py)
  results/diagnostics/selection_diagnostic.csv         pencarian GA/PSO/Random yang direproduksi (selection_diagnostic.py)
  results/diagnostics/run_level_reporting.csv, repair_ablation.csv, cpu_replay.csv
Keluaran: results/diagnostics/round2/*.csv

Aturan:
  - Gap hotspot G = H_c - H_c* dihitung untuk semua instans (stage 1 tersertifikasi pada 300/300).
  - Gap laju cloud terhadap F_c* hanya untuk baris yang (a) stage 2 optimal dan terverifikasi DAN (b) H_c == H_c*.
    Baris dengan H_c != H_c* berada di luar himpunan pembanding stage 2; laju cloudnya tetap dilaporkan secara deskriptif.
  - Strata: optimum hotspot nol (H_c* = 0) vs positif (H_c* > 0).
  - Interval: bootstrap persentil berpasangan atas instans, 10.000 ulangan, seed 20261110, per strata/rezim.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'diagnostics' / 'round2'
ORDER = ['Greedy', 'GreedyDesc', 'GreedyRand', 'MinLatency', 'MinLatencyDesc', 'MinLatencyRand', 'Nearest', 'GA', 'PSO', 'Random',
         'Random_B1', 'Random_B100']
PAIRS = [('GreedyDesc', 'Greedy'), ('MinLatencyDesc', 'MinLatency'), ('GA', 'GreedyDesc'), ('PSO', 'GreedyDesc'),
         ('Random', 'GreedyDesc'), ('GA', 'Random'), ('PSO', 'Random'), ('Random_B100', 'Random_B1'), ('Random', 'Random_B100')]
B, SEED = 10000, 20261110


def boot_ci(x, rng):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def iv1_table(res_csv, comp_csv, diag_csv):
    r = pd.read_csv(res_csv)
    comp = pd.read_csv(comp_csv)
    assert comp.reproduces_stored.all()
    d = pd.read_csv(diag_csv); d = d[d.source == 'iv1'].copy(); d['index'] = d.instance.astype(int)
    assert d.reproduces_stored.all() and len(d) == 900
    dsel = d.rename(columns=dict(sel_J='J', sel_misses='misses', sel_cloud_share='cloud_share', sel_latency='latency',
                                 sel_imbalance='imbalance'))[['index', 'algorithm', 'J', 'misses', 'cloud_share', 'latency', 'imbalance']]
    comp = pd.concat([comp.drop(columns='reproduces_stored'), dsel])
    t = r.merge(comp, on=['index', 'algorithm'], how='left', validate='one_to_one')
    assert t.J.notna().all() and np.allclose(t.J, t.objective)
    t['opt_cloud_rps'] = np.where(t.excess_cloud_rps.notna(), t.cloud_rps - t.excess_cloud_rps, np.nan)
    t['stratum'] = np.where(t.opt_hotspot_cloud > 0, 'positive', 'zero')
    t['rate_eligible'] = t.stage2_verified & (t.hotspot_cloud == t.opt_hotspot_cloud)
    t['excess_rps_eligible'] = np.where(t.rate_eligible, t.cloud_rps - t.opt_cloud_rps, np.nan)
    t['excess_rel_eligible'] = np.where(t.rate_eligible & (t.opt_cloud_rps > 0), t.excess_rps_eligible / t.opt_cloud_rps, np.nan)
    t['total_rps'] = np.nan  # diisi di bawah dari porsi (cloud_share = cloud_rps / total)
    t.loc[t.cloud_share > 0, 'total_rps'] = t.cloud_rps / t.cloud_share
    keep = ['index', 'regime', 'stratum', 'algorithm', 'budget', 'seed', 'feasible', 'opt_hotspot_cloud', 'hotspot_cloud', 'gap',
            'services_cloud', 'cloud_rps', 'cloud_share', 'stage2_verified', 'opt_cloud_rps', 'rate_eligible', 'excess_rps_eligible',
            'excess_rel_eligible', 'J', 'misses', 'latency', 'imbalance', 'load_ratio', 'services', 'hotspots', 'nodes_fog']
    return t[keep].sort_values(['index', 'algorithm'])


def summarize_iv1(t):
    rows = []
    for (reg, st), g0 in [(('all', 'all'), t)] + [((a, 'all'), g) for a, g in t.groupby('regime')] + \
            [(('all', s), g) for s, g in t.groupby('stratum')] + [((a, s), g) for (a, s), g in t.groupby(['regime', 'stratum'])]:
        for alg, g in g0.groupby('algorithm'):
            el = g[g.rate_eligible]
            rows.append(dict(regime=reg, stratum=st, algorithm=alg, instances=len(g), attain=int((g.gap == 0).sum()),
                             attain_rate=(g.gap == 0).mean(), gap_mean=g.gap.mean(), gap_median=g.gap.median(),
                             gap_p90=g.gap.quantile(0.9), gap_max=g.gap.max(),
                             gap_0=int((g.gap == 0).sum()), gap_1=int((g.gap == 1).sum()), gap_2=int((g.gap == 2).sum()),
                             gap_3to5=int(g.gap.between(3, 5).sum()), gap_6plus=int((g.gap >= 6).sum()),
                             services_cloud_mean=g.services_cloud.mean(), cloud_share_mean=g.cloud_share.mean(),
                             misses_total=int(g.misses.sum()), latency_mean=g.latency.mean(),
                             stage2_verified=int(g.stage2_verified.sum()), rate_eligible=len(el),
                             rate_at_optimum=int((el.excess_rps_eligible.abs() <= 1e-6 * np.maximum(1, el.opt_cloud_rps)).sum()),
                             excess_rel_median=el.excess_rel_eligible.median() if el.excess_rel_eligible.notna().any() else np.nan, excess_rel_max=el.excess_rel_eligible.max()))
    s = pd.DataFrame(rows)
    s['algorithm'] = pd.Categorical(s.algorithm, ORDER)
    return s.sort_values(['regime', 'stratum', 'algorithm'])


def paired_iv1(t):
    rng = np.random.default_rng(SEED)
    out = []
    for metric in ('gap', 'services_cloud', 'cloud_share', 'J'):
        p = t.pivot_table(index='index', columns='algorithm', values=metric)
        meta = t.groupby('index')[['regime', 'stratum']].first()
        for a, b in PAIRS:
            diff = (p[a] - p[b]).rename('d').to_frame().join(meta)
            groups = [('all', 'all', diff)] + [(r, 'all', g) for r, g in diff.groupby('regime')] + \
                     [('all', s, g) for s, g in diff.groupby('stratum')] + [(r, s, g) for (r, s), g in diff.groupby(['regime', 'stratum'])]
            for reg, st, g in groups:
                x = g.d.values; tol = 1e-9 if metric in ('cloud_share', 'J') else 0
                lo, hi = boot_ci(x, rng)
                out.append(dict(metric=metric, comparison=f'{a} - {b}', regime=reg, stratum=st, n=len(x), mean_diff=x.mean(),
                                ci95_low=lo, ci95_high=hi, median_diff=np.median(x), lower=int((x < -tol).sum()),
                                equal=int((np.abs(x) <= tol).sum()), higher=int((x > tol).sum())))
    return pd.DataFrame(out)


def tradeoff_iv1(t):
    """Instans di mana metode pencarian lebih baik pada J tetapi lebih buruk pada hotspot dibanding GreedyDesc, dan sebaliknya."""
    p = {m: t.pivot_table(index='index', columns='algorithm', values=m) for m in ('gap', 'J', 'services_cloud', 'cloud_share')}
    meta = t.groupby('index')[['regime', 'stratum']].first()
    rows = []
    for a in ('GA', 'PSO', 'Random'):
        b = 'GreedyDesc'
        df = pd.DataFrame(dict(gap_a=p['gap'][a], gap_b=p['gap'][b], J_a=p['J'][a], J_b=p['J'][b])).join(meta)
        for reg, g in [('all', df)] + list(df.groupby('regime')):
            rows.append(dict(search=a, reference=b, regime=reg, n=len(g),
                             J_lower_gap_higher=int(((g.J_a < g.J_b - 1e-9) & (g.gap_a > g.gap_b)).sum()),
                             J_lower_gap_equal=int(((g.J_a < g.J_b - 1e-9) & (g.gap_a == g.gap_b)).sum()),
                             J_lower_gap_lower=int(((g.J_a < g.J_b - 1e-9) & (g.gap_a < g.gap_b)).sum()),
                             J_notlower_gap_higher=int(((g.J_a >= g.J_b - 1e-9) & (g.gap_a > g.gap_b)).sum()),
                             J_notlower=int((g.J_a >= g.J_b - 1e-9).sum())))
    return pd.DataFrame(rows)


def deteriorations(t):
    p = t.pivot_table(index='index', columns='algorithm', values='gap')
    meta = t.groupby('index')[['regime', 'stratum', 'opt_hotspot_cloud', 'services', 'hotspots', 'load_ratio']].first()
    w = p[p.GreedyDesc > p.Greedy][['Greedy', 'GreedyDesc']].join(meta)
    w['increase'] = w.GreedyDesc - w.Greedy
    return w.reset_index().sort_values(['increase', 'index'], ascending=[False, True])


def selection_summary(diag):
    d = diag.copy()
    d['group'] = np.where(d.source == 'iv1', 'iv1/' + d.regime.astype(str), d.family)
    rows = []
    for (grp, alg), g in d.groupby(['group', 'algorithm']):
        rows.append(dict(group=grp, algorithm=alg, n=len(g), reproduced=int(g.reproduces_stored.sum()),
                         pools_all_feasible=int(g.pool_all_feasible.sum()),
                         selected_optimal=int((g.classification == 'selected_optimal').sum()),
                         selection_mismatch=int((g.classification == 'selection_mismatch').sum()),
                         pool_not_optimal=int((g.classification == 'pool_not_optimal').sum()),
                         hotfirst_optimal=int((g.gap_hf == 0).sum()), gap_J_mean=g.gap_J.mean(), gap_hf_mean=g.gap_hf.mean(),
                         gap_J_max=g.gap_J.max(), gap_hf_max=g.gap_hf.max(),
                         hf_services_cloud_minus_J=(g.hf_services_cloud - g.sel_services_cloud).mean(),
                         hf_cloud_rps_minus_J=(g.hf_cloud_rps - g.sel_cloud_rps).mean(),
                         hf_J_minus_J=(g.hf_J - g.sel_J).mean()))
    s = pd.DataFrame(rows)
    tot = s.groupby('algorithm')[['n', 'reproduced', 'pools_all_feasible', 'selected_optimal', 'selection_mismatch', 'pool_not_optimal',
                                  'hotfirst_optimal']].sum().reset_index().assign(group='all')
    return pd.concat([s, tot], ignore_index=True)


def main_family(run_csv, abl_csv):
    r = pd.read_csv(run_csv)
    a = pd.read_csv(abl_csv)
    opt = a.drop_duplicates('instance')[['instance', 'opt_hot_cloud', 'opt_cloud_rps', 'optimum_certified']]
    r = r[r.package != 'baseline_v2'].copy()
    r['instance'] = r.package + '/' + r.condition.where(r.package == 'concentration_location_v2', r.condition) + '/'
    # instance key in ablation: package/condition/apps_x/run_n
    a_keys = opt.instance.str.split('/')
    opt['package'] = np.where(opt.instance.str.startswith('concentration'), 'concentration_location_v2',
                              'validation_v2/' + a_keys.str[1])
    opt['condition'] = np.where(opt.instance.str.startswith('concentration'), a_keys.str[1], a_keys.str[2])
    opt['run'] = a_keys.str[-1]
    m = r.drop(columns='instance').merge(opt, on=['package', 'condition', 'run'], how='inner', validate='many_to_one')
    m['family'] = m.package.map({'concentration_location_v2': 'main', 'validation_v2/heterogeneous': 'heterogeneous',
                                 'validation_v2/capacity_sim': 'capacity'})
    m['gap'] = m.hotspot_cloud - m.opt_hot_cloud
    m['rate_eligible'] = m.optimum_certified & (m.gap == 0)
    m['excess_rps_eligible'] = np.where(m.rate_eligible, m.cloud_rps - m.opt_cloud_rps, np.nan)
    rows = []
    for (fam, alg), g in m.groupby(['family', 'algorithm']):
        el = g[g.rate_eligible]
        rows.append(dict(family=fam, algorithm=alg, executions=len(g), attain=int((g.gap == 0).sum()), gap_mean=g.gap.mean(),
                         gap_max=g.gap.max(), services_cloud_mean=g.services_cloud.mean(), cloud_rps_mean=g.cloud_rps.mean(),
                         cloud_share_mean=g.obj_cloud_rate_share.mean(), misses_total=int(g.obj_predicted_deadline_misses.sum()),
                         J_mean=g.objective.mean(), rate_eligible=len(el),
                         rate_at_optimum=int((el.excess_rps_eligible.abs() <= 1e-6).sum()),
                         excess_rps_eligible_max=el.excess_rps_eligible.max(),
                         noneligible_cloud_rps_below_Fc=int(((g.gap > 0) & (g.cloud_rps < g.opt_cloud_rps - 1e-6)).sum())))
    s = pd.DataFrame(rows)
    s['algorithm'] = pd.Categorical(s.algorithm, ORDER); return m, s.sort_values(['family', 'algorithm'])


def replay_tables(cpu_csv, run_csv):
    c = pd.read_csv(cpu_csv)
    c['d_ontime'] = c.ontime_shared - c.ontime_yafs; c['d_p95'] = c.p95_shared - c.p95_yafs
    c['d_completed'] = c.completed_shared - c.completed_yafs
    c['family'] = np.where(c.pkg == 'validation_v2', 'validation_v2/' + c.path.str.split('/').str[1], c.pkg)
    c['condition'] = c.path.str.split('/').str[-4].where(c.pkg != 'baseline_v2', 'baseline_v2')
    c.loc[c.pkg == 'validation_v2', 'condition'] = c.path.str.split('/').str[2]
    aff = c[(c.d_ontime.abs() > 1e-9) | (c.d_p95.abs() > 1e-6)]
    t = aff.groupby(['family', 'algorithm']).agg(runs_affected=('path', 'size'), ontime_changed=('d_ontime', lambda x: int((x.abs() > 1e-9).sum())),
                                                 min_d_ontime=('d_ontime', 'min'), p95_changed=('d_p95', lambda x: int((x.abs() > 1e-6).sum())),
                                                 median_d_p95_ms=('d_p95', 'median'), max_d_p95_ms=('d_p95', 'max'),
                                                 max_extra_ms=('max_extra_ms', 'max'), completion_changed=('d_completed', lambda x: int((x != 0).sum())))
    tot = c.groupby('family').agg(simulations=('path', 'size'), completion_changed=('d_completed', lambda x: int((x != 0).sum())),
                                  runs_ontime_changed=('d_ontime', lambda x: int((x.abs() > 1e-9).sum())),
                                  runs_p95_changed=('d_p95', lambda x: int((x.abs() > 1e-6).sum())))
    return aff, t.reset_index(), tot.reset_index()


def main(res_csv, comp_csv, diag_csv, run_csv, abl_csv, cpu_csv):
    OUT.mkdir(parents=True, exist_ok=True)
    t = iv1_table(res_csv, comp_csv, diag_csv); t.to_csv(OUT / 'iv1_objective_aligned.csv', index=False)
    summarize_iv1(t).round(4).to_csv(OUT / 'iv1_summary_by_regime_stratum.csv', index=False)
    paired_iv1(t).round(4).to_csv(OUT / 'iv1_paired_bootstrap.csv', index=False)
    tradeoff_iv1(t).to_csv(OUT / 'iv1_objective_tradeoff.csv', index=False)
    deteriorations(t).round(4).to_csv(OUT / 'iv1_greedydesc_deteriorations.csv', index=False)
    diag = pd.read_csv(diag_csv)
    selection_summary(diag).round(4).to_csv(OUT / 'selection_diagnostic_summary.csv', index=False)
    m, s = main_family(run_csv, abl_csv)
    m.to_csv(OUT / 'main_objective_aligned.csv', index=False); s.round(4).to_csv(OUT / 'main_summary_by_family.csv', index=False)
    aff, t2, tot = replay_tables(cpu_csv, run_csv)
    aff.to_csv(OUT / 'replay_affected_runs.csv', index=False); t2.round(4).to_csv(OUT / 'replay_affected_summary.csv', index=False)
    tot.to_csv(OUT / 'replay_totals_by_family.csv', index=False)
    print('done')


if __name__ == '__main__':
    main(*sys.argv[1:7])
