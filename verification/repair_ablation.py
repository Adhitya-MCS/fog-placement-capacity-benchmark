"""Ablasi repair dan jumlah sampel untuk Random best-of-budget (revisi INASS, butir 2). Tanpa YAFS.

Untuk setiap instans yang sudah ada (scenario/ di hasil), aliran kandidat acak direkonstruksi persis seperti RandomPlacement:
random.seed(seed_pencarian); kandidat_k = random_chrom(prob), dengan seed_pencarian = stable_seed(app_seed, workload, 'Random')
(runner/run_experiment.py). Repair (repair_chromosome) deterministik, sehingga anggaran 3.000 mereproduksi Random yang tersimpan.

Varian:
  random_initial   : kandidat ke-1 tanpa repair (ditandai infeasible bila melanggar CPU/RAM; tidak dibandingkan sebagai solusi sah)
  random_repaired  : kandidat ke-1 setelah repair
  best_of_B        : kandidat terbaik menurut objective algoritma (leksikografis) di antara B kandidat pertama yang di-repair,
                     B in {1,10,100,1000,3000}; seri dipecahkan oleh kemunculan pertama (sama dengan '<' di RandomPlacement)
  pool_best_gap_B  : diagnostik terpisah: gap hotspot terkecil di antara B kandidat pertama (bukan solusi pilihan objective)
Optimum: analysis.exact_placement.optimal_cloud_use (dua tahap), di-cache per instans (demand + kapasitas).

Pemakaian: python -m verification.repair_ablation PKG_DIR --out results/diagnostics/repair_ablation.csv [--start N --count M]
"""
import argparse, csv, hashlib, json, random, time, sys, contextlib, io
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from placements.metaheuristic import _common as C
from analysis.exact_placement import optimal_cloud_use

BUDGETS = (1, 10, 100, 1000, 3000)

def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:4], 'big')

def describe(chrom, prob, bounds, hot):
    cloud = prob.cloud_id
    comps = C.objective_components(chrom, prob, bounds)
    rate = lambda i: C._request_rate(i, prob)
    return dict(hot_cloud=sum(1 for i, n in enumerate(chrom) if n == cloud and i in hot),
                services_cloud=sum(1 for n in chrom if n == cloud),
                cloud_rps=round(sum(rate(i) for i, n in enumerate(chrom) if n == cloud), 6),
                objective=C._lexicographic_cost(chrom, prob, bounds),
                **{f'obj_{k}': v for k, v in comps.items()})

_opt_cache = {}
def optimum(topo, apps):
    key = hashlib.sha256(json.dumps([[e['id'], e['IPT'], e['RAM']] for e in topo['entity']] +
                                    [[m.get('cpu_rate'), m.get('RAM'), a.get('hotspot')] for a in apps for m in a['module'] if m['type'] == 'MODULE'],
                                    sort_keys=True).encode()).hexdigest()
    if key not in _opt_cache:
        with contextlib.redirect_stdout(io.StringIO()):
            o = optimal_cloud_use(topo, apps)
        _opt_cache[key] = (o['hotspot_cloud_optimum'], o['cloud_fps_optimum'], bool(o['stage1']['optimal'] and o.get('stage1_verified') and o.get('stage2_verified')))
    return _opt_cache[key]

def run_instance(run_dir):
    sc = run_dir / 'scenario'
    topo = json.loads((sc / 'networkDefinition.json').read_text())
    apps = json.loads((sc / 'appDefinition.json').read_text())
    users = json.loads((sc / 'usersDefinition.json').read_text())
    inst = json.loads((run_dir / 'Random' / 'instance.json').read_text())
    seed = stable_seed(inst['application_seed'], inst['workload'], 'Random')
    prob = C.build_problem(topo, apps, users, 1/3, 1/3, 1/3)
    bounds = C.precompute_normalization_bounds(prob)
    hot_apps = {str(a['id']) for a in apps if a.get('hotspot')}
    hot = {i for i in range(len(prob.services)) if str(prob.service_to_app[i]) in hot_apps}
    opt_h, opt_fps, certified = optimum(topo, apps)
    random.seed(seed)
    rows = []; best = None; best_cost = float('inf'); pool_min = 10**9; feas_raw = 0; moved_total = 0
    t0 = time.perf_counter()
    stored = json.loads((run_dir / 'Random' / 'placement.json').read_text())['services']
    for k in range(1, max(BUDGETS) + 1):
        raw = C.random_chrom(prob)
        raw_ok = C.evaluate_cpu_valid(raw, prob) and C.evaluate_ram_valid(raw, prob)
        feas_raw += raw_ok
        rep = C.repair_chromosome(raw, prob, bounds)
        assert C.evaluate_cpu_valid(rep, prob) and C.evaluate_ram_valid(rep, prob)
        moved = sum(a != b for a, b in zip(raw, rep)); moved_total += moved
        cost = C._lexicographic_cost(rep, prob, bounds)
        hc = sum(1 for i in hot if rep[i] == prob.cloud_id); pool_min = min(pool_min, hc)
        if cost < best_cost: best_cost, best, best_moved = cost, rep, moved
        if k == 1:
            d0 = describe(raw, prob, bounds, hot)
            rows.append(dict(variant='random_initial', budget=1, feasible=raw_ok, moved_by_repair=0, evaluations=1, **d0))
            rows.append(dict(variant='random_repaired', budget=1, feasible=True, moved_by_repair=moved, evaluations=1,
                             **describe(rep, prob, bounds, hot)))
        if k in BUDGETS:
            rows.append(dict(variant=f'best_of_{k}', budget=k, feasible=True, moved_by_repair=best_moved, evaluations=k,
                             elapsed_s=round(time.perf_counter() - t0, 4), raw_feasible_share=feas_raw / k,
                             mean_moved_by_repair=moved_total / k, pool_best_hot_cloud=pool_min,
                             **describe(best, prob, bounds, hot)))
    # reproduksi Random tersimpan
    stored_nodes = {(s['app']): s['node'] for s in stored}
    repro = all(stored_nodes[str(prob.service_to_app[i])] == best[i] for i in range(len(best)))
    base = dict(instance=str(run_dir.relative_to(ROOT / 'results')), condition=inst['load_condition'], run=inst['run'],
                ipt_scale=inst.get('ipt_scale', 1.0), search_seed=seed, opt_hot_cloud=opt_h, opt_cloud_rps=opt_fps,
                optimum_certified=certified, reproduces_stored_random=repro)
    for r in rows:
        r.update(base); r['gap'] = r['hot_cloud'] - opt_h if r['feasible'] and certified else None
        if 'pool_best_hot_cloud' in r: r['pool_best_gap'] = r['pool_best_hot_cloud'] - opt_h if certified else None
    return rows

FIELDS = ['instance', 'condition', 'run', 'ipt_scale', 'search_seed', 'variant', 'budget', 'feasible', 'evaluations', 'elapsed_s',
          'raw_feasible_share', 'mean_moved_by_repair', 'moved_by_repair', 'hot_cloud', 'opt_hot_cloud', 'gap', 'pool_best_hot_cloud',
          'pool_best_gap', 'services_cloud', 'cloud_rps', 'opt_cloud_rps', 'objective', 'obj_predicted_deadline_misses',
          'obj_cloud_rate_share', 'obj_mean_normalised_latency', 'obj_fog_cpu_imbalance', 'optimum_certified', 'reproduces_stored_random']

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('pkg'); ap.add_argument('--out', required=True)
    ap.add_argument('--start', type=int, default=0); ap.add_argument('--count', type=int, default=10**9)
    a = ap.parse_args()
    runs = sorted({p.parent.parent for p in Path(a.pkg).rglob('Random/instance.json')})[a.start:a.start + a.count]
    out = Path(a.out); new = not out.exists()
    with open(out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        if new: w.writeheader()
        for rd in runs:
            for r in run_instance(rd.resolve()): w.writerow(r)
    print(len(runs), 'instances')

if __name__ == '__main__':
    main()
