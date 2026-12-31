"""Ringkasan validasi instans independen. Pemakaian: python -m validation_independent.summarize RESULTS_DIR"""
import sys
from pathlib import Path
import pandas as pd
ORDER = ['Greedy', 'GreedyDesc', 'GreedyRand', 'MinLatency', 'MinLatencyDesc', 'MinLatencyRand', 'Nearest', 'GA', 'PSO', 'Random', 'Random_B1', 'Random_B100']

def main(d):
    d = Path(d); r = pd.read_csv(d / 'results.csv')
    inst = r.groupby('index').first()
    solver = inst.groupby('regime').agg(instances=('certified', 'size'), stage1_certified=('certified', 'mean'),
        stage2_verified=('stage2_verified', 'mean'), opt_hot_zero=('opt_hotspot_cloud', lambda x: (x == 0).mean()),
        opt_hot_mean=('opt_hotspot_cloud', 'mean'), stage1_time_max=('stage1_time_s', 'max'), stage2_time_median=('stage2_time_s', 'median'),
        stage2_time_max=('stage2_time_s', 'max'))
    c = r[r.certified].copy()
    c.loc[~c.stage2_verified | c.gap.ne(0), "excess_cloud_rps"] = float("nan")
    def agg(g):
        return pd.Series(dict(instances=len(g), feasible=g.feasible.mean(), attainment=(g.gap == 0).mean(), mean_gap=g.gap.mean(),
            max_gap=g.gap.max(), mean_excess_rps=g.excess_cloud_rps.mean(), services_cloud=g.services_cloud.mean(),
            median_time_s=g.placement_time_s.median()))
    by = c.groupby(['regime', 'algorithm']).apply(agg).reset_index()
    allr = c.groupby('algorithm').apply(agg).reset_index().assign(regime='all')
    t = pd.concat([allr, by]); t['algorithm'] = pd.Categorical(t['algorithm'], ORDER); t = t.sort_values(['regime', 'algorithm'])
    solver.round(4).to_csv(d / 'summary_solver.csv'); t.round(4).to_csv(d / 'summary_algorithms.csv', index=False)
    # pasangan: Desc vs manifest
    p = c.pivot_table(index='index', columns='algorithm', values='gap')
    pairs = {}
    for a, b in (('GreedyDesc', 'Greedy'), ('MinLatencyDesc', 'MinLatency'), ('GA', 'GreedyDesc'), ('Random', 'GreedyDesc')):
        pairs[f'{a} vs {b}'] = dict(better=int((p[a] < p[b]).sum()), equal=int((p[a] == p[b]).sum()), worse=int((p[a] > p[b]).sum()))
    pd.DataFrame(pairs).T.to_csv(d / 'summary_pairs.csv')
    print(solver.round(3).to_string()); print(t[t.regime == 'all'].round(3).to_string(index=False)); print(pd.DataFrame(pairs).T)
    return t

if __name__ == '__main__':
    main(sys.argv[1])
