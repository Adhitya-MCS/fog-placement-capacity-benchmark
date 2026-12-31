"""Menjalankan validasi instans independen (protocol.json). Tanpa YAFS.
Pemakaian: python -m validation_independent.run --out DIR --indices A-B
Per instans menulis DIR/instances/<index>.json (definisi instans, acuan solver, hasil semua algoritma) dan baris ke DIR/results.csv.
Waktu: solver acuan dan placement diukur terpisah dengan time.perf_counter (wall clock).
"""
import argparse, contextlib, csv, hashlib, io, json, sys, time, platform
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from validation_independent.generate import generate, stable_seed, PROTOCOL, HERE
from analysis.exact_placement import optimal_cloud_use
from runner.search import optimize

def protocol_sha():
    return hashlib.sha256((HERE / 'protocol.json').read_bytes()).hexdigest()

def run_index(idx, out):
    g = generate(idx); P = PROTOCOL
    topo, apps, users = g['topology'], g['applications'], g['users']
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        ref = optimal_cloud_use(topo, apps, (P['reference']['time_limit_s_stage1'], P['reference']['time_limit_s_stage2']))
    solver_s = time.perf_counter() - t0
    certified = bool(ref['stage1']['optimal'] and ref.get('stage1_verified'))
    opt_h = ref.get('hotspot_cloud_optimum'); opt_rps = ref.get('cloud_fps_optimum')
    hot = {str(a['id']) for a in apps if a['hotspot']}; rate = {str(a['id']): a['fps'] for a in apps}
    nodes = {e['id']: e for e in topo['entity']}; cloud = [e['id'] for e in topo['entity'] if e['type'] == 'CLOUD'][0]
    algs = [(a, a, P['algorithms']['search_budget']) for a in P['algorithms']['evaluated']] + [('Random_B1', 'Random', 1), ('Random_B100', 'Random', 100)]
    res = []
    for label, name, budget in algs:
        seed = stable_seed(P['master_seed'], P['version'], idx, label)
        with contextlib.redirect_stdout(io.StringIO()):
            alloc, info = optimize(name, topo, apps, users, seed, budget)
        where = {str(a['app']): a['id_resource'] for a in alloc if not a['module_name'].endswith('_ACT')}
        if set(where) != set(rate):
            raise ValueError(f"Incomplete assignment for {idx}, {label}")
        load = {}
        for app, v in where.items():
            if v != cloud:
                c, r = load.get(v, (0.0, 0.0)); m = apps[int(app)]['module'][0]
                load[v] = (c + m['cpu_rate'], r + m['RAM'])
        feasible = all(c <= nodes[v]['IPT'] * (1 + 1e-9) and r <= nodes[v]['RAM'] + 1e-9 for v, (c, r) in load.items())
        hc = sum(1 for a, v in where.items() if v == cloud and a in hot)
        crps = sum(rate[a] for a, v in where.items() if v == cloud)
        res.append(dict(index=idx, algorithm=label, budget=budget if name == 'Random' or name in ('GA', 'PSO') else 1, seed=seed,
                        feasible=feasible, hotspot_cloud=hc, services_cloud=sum(1 for v in where.values() if v == cloud),
                        cloud_rps=crps, opt_hotspot_cloud=opt_h if certified else None,
                        gap=(hc - opt_h) if certified else None,
                        excess_cloud_rps=(crps - opt_rps) if (certified and opt_rps is not None and ref.get('stage2_verified')) else None,
                        objective=info['best_fitness'], evaluations=info['fitness_evaluations'], placement_time_s=info['execution_time_sec']))
    rec = dict(protocol_sha256=protocol_sha(), meta=g['meta'], solver=dict(time_s=solver_s, stage1=ref['stage1'], stage2=ref.get('stage2'),
               certified=certified, stage1_verified=ref.get('stage1_verified'), stage2_verified=ref.get('stage2_verified'),
               hotspot_cloud_optimum=opt_h, cloud_rps_optimum=opt_rps), results=res,
               instance=dict(topology=topo, applications=apps, users=users))
    (out / 'instances').mkdir(parents=True, exist_ok=True)
    (out / 'instances' / f'{idx:04d}.json').write_text(json.dumps(rec))
    m = g['meta']
    return [dict(**r, regime=m['regime'], load_ratio=m['load_ratio'], services=m['services'], hotspots=m['hotspots'],
                 nodes_fog=sum(m['counts'].values()), hotspot_selection=m['hotspot_selection'], base_rate_distribution=m['base_rate_distribution'],
                 solver_time_s=solver_s, stage1_time_s=ref['stage1'].get('solve_time_s'), stage2_time_s=(ref.get('stage2') or {}).get('solve_time_s'), certified=certified, stage1_status=ref['stage1']['status'],
                 stage2_status=(ref.get('stage2') or {}).get('status'),
                 stage2_verified=bool(certified and ref.get('stage2_verified') and (ref.get('stage2') or {}).get('optimal')),
                 environment=f"{platform.system()} {platform.machine()} Python {platform.python_version()}") for r in res]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--indices', required=True)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    lo, hi = map(int, a.indices.split('-'))
    csvp = out / 'results.csv'
    for idx in range(lo, hi + 1):
        if (out / 'instances' / f'{idx:04d}.json').exists(): continue
        rows = run_index(idx, out)
        new = not csvp.exists()
        with open(csvp, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new: w.writeheader()
            w.writerows(rows)
        print(idx, rows[0]['regime'], 'solver %.2fs' % rows[0]['solver_time_s'], 'certified', rows[0]['certified'], flush=True)

if __name__ == '__main__':
    main()
