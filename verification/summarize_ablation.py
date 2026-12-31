"""Ringkasan ablasi repair (butir 2). Pemakaian: python -m verification.summarize_ablation"""
import pandas as pd
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / 'results' / 'diagnostics'

def family(inst):
    p = inst.split('/')
    return 'main (concentration-location)' if p[0] == 'concentration_location_v2' else ('heterogeneous' if p[1] == 'heterogeneous' else 'capacity')

def main():
    d = pd.read_csv(OUT / 'repair_ablation.csv')
    d['family'] = d['instance'].map(family)
    d['nonuniform'] = d['condition'] != 'uniform'
    order = ['random_initial', 'random_repaired', 'best_of_1', 'best_of_10', 'best_of_100', 'best_of_1000', 'best_of_3000']
    g = d.groupby(['family', 'variant']).agg(
        instances=('instance', 'size'), feasible_share=('feasible', 'mean'),
        optimal_share=('gap', lambda x: (x == 0).mean() if x.notna().any() else float('nan')),
        mean_gap=('gap', 'mean'), max_gap=('gap', 'max'),
        pool_optimal_share=('pool_best_gap', lambda x: (x == 0).mean() if x.notna().any() else float('nan')),
        mean_services_cloud=('services_cloud', 'mean'), mean_cloud_rps=('cloud_rps', 'mean'),
        mean_excess_cloud_rps=('cloud_rps', 'mean'), mean_objective=('objective', 'mean'),
        mean_moved=('moved_by_repair', 'mean'), raw_feasible_share=('raw_feasible_share', 'mean'),
        mean_elapsed_s=('elapsed_s', 'mean'), reproduces_random=('reproduces_stored_random', 'mean')).reset_index()
    g['mean_excess_cloud_rps'] = d.assign(ex=d['cloud_rps'] - d['opt_cloud_rps']).groupby(['family', 'variant'])['ex'].mean().values
    g['variant'] = pd.Categorical(g['variant'], order); g = g.sort_values(['family', 'variant'])
    g.round(4).to_csv(OUT / 'repair_ablation_summary.csv', index=False)
    print(g.round(3).to_string(index=False))
    print('certified optima:', d['optimum_certified'].all(), ' reproduces stored Random (best_of_3000):',
          d[d.variant == 'best_of_3000']['reproduces_stored_random'].all())

if __name__ == '__main__':
    main()
