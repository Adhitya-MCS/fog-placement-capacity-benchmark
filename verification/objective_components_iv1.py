"""Komponen objective J untuk metode non-pencarian pada 300 instans independen (revisi INASS putaran 2). Tanpa YAFS.

results.csv iv1 menyimpan J total, hotspot cloud, jumlah layanan cloud, dan laju cloud, tetapi tidak menyimpan komponen J.
Skrip ini menjalankan ulang metode konstruktif dan Random_B1/Random_B100 dengan seed protokol yang sama
(stable_seed(master_seed, version, index, label)) dan mencatat komponen J; J total dan hotspot cloud harus sama dengan results.csv.
Komponen GA, PSO, dan Random (B = 3.000) diambil dari verification/selection_diagnostic.py (pencarian yang sama, direproduksi).

Pemakaian: python -m verification.objective_components_iv1 RESULTS_CSV --out CSV
"""
import argparse, contextlib, csv, io, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from validation_independent.generate import generate, stable_seed, PROTOCOL
from runner.search import optimize

LABELS = [('Greedy', 'Greedy', 1), ('GreedyDesc', 'GreedyDesc', 1), ('GreedyRand', 'GreedyRand', 1), ('MinLatency', 'MinLatency', 1),
          ('MinLatencyDesc', 'MinLatencyDesc', 1), ('MinLatencyRand', 'MinLatencyRand', 1), ('Nearest', 'Nearest', 1),
          ('Random_B1', 'Random', 1), ('Random_B100', 'Random', 100)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('results'); ap.add_argument('--out', required=True); a = ap.parse_args()
    stored = {(int(r['index']), r['algorithm']): r for r in csv.DictReader(open(a.results))}
    rows = []
    for idx in sorted({k[0] for k in stored}):
        g = generate(idx)
        hot = {str(x['id']) for x in g['applications'] if x['hotspot']}
        cloud = [e['id'] for e in g['topology']['entity'] if e['type'] == 'CLOUD'][0]
        for label, name, budget in LABELS:
            seed = stable_seed(PROTOCOL['master_seed'], PROTOCOL['version'], idx, label)
            with contextlib.redirect_stdout(io.StringIO()):
                alloc, info = optimize(name, g['topology'], g['applications'], g['users'], seed, budget)
            where = {x['app']: x['id_resource'] for x in alloc if not x['module_name'].endswith('_ACT')}
            hc = sum(1 for k, v in where.items() if v == cloud and k in hot)
            s = stored[(idx, label)]
            oc = info['objective_components']
            rows.append(dict(index=idx, algorithm=label, J=info['best_fitness'], misses=oc['predicted_deadline_misses'],
                             cloud_share=oc['cloud_rate_share'], latency=oc['mean_normalised_latency'], imbalance=oc['fog_cpu_imbalance'],
                             reproduces_stored=(hc == int(s['hotspot_cloud']) and abs(info['best_fitness'] - float(s['objective'])) < 1e-9)))
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), 'rows; reproduced', sum(r['reproduces_stored'] for r in rows))


if __name__ == '__main__':
    main()
