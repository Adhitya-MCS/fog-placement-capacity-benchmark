"""Optimum placement eksak (MILP, scipy.optimize.milp / HiGHS) untuk metrik penggunaan cloud, per instans beban.

Pemakaian: python -m analysis.exact_placement RESULTS_ROOT   (menulis scenario/placementOptimum.json di tiap run yang belum punya)

Model: x[i, v] biner untuk layanan DET i dan node v (node fog L1/L2/L3 dan satu cloud).
  - setiap layanan ditempatkan tepat sekali;
  - per node fog: jumlah cpu_rate <= IPT dan jumlah RAM <= RAM node (admission statis yang sama dengan algoritma);
  - cloud tidak dibatasi (sesuai baseline).
Tahap 1: minimalkan jumlah layanan HOTSPOT di cloud.
Tahap 2: dengan nilai integer optimum tahap 1 dikunci, minimalkan total FPS layanan di cloud (metrik pendamping).
Toleransi gap relatif MILP = 0; hanya status optimal yang diterima. Alokasi hasil solver diperiksa ulang secara eksak.
Bila tahap 1 optimal tetapi tahap 2 gagal, optimum jumlah hotspot tetap sah dan optimum trafik dicatat tidak tersedia.

Bukan optimum latensi: jaringan, antrean, dan deadline tidak termasuk tujuan. Optimum dihitung sekali per instans beban dan
dipakai bersama oleh semua algoritma pada instans itu.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

FOG = ('L1', 'L2', 'L3')
EPS = 1e-9


def _services(applications):
    out = []
    for a in applications:
        for m in a['module']:
            if m['type'] == 'MODULE':
                out.append(dict(app=str(a['id']), module=m['name'], cpu=float(m['cpu_rate']), ram=float(m['RAM']),
                                fps=float(a['fps']), hot=bool(a.get('hotspot', False))))
    return out


def _solve(c, A_ub_rows, b_ub, A_eq, b_eq, n, time_limit=600.0):
    import time as _time
    _t0 = _time.perf_counter()
    constraints = [LinearConstraint(A_eq, b_eq, b_eq)]
    if len(A_ub_rows):
        constraints.append(LinearConstraint(np.array(A_ub_rows), -np.inf, np.array(b_ub)))
    res = milp(c=c, constraints=constraints, integrality=np.ones(n), bounds=Bounds(0, 1),
               options=dict(mip_rel_gap=0.0, disp=False, time_limit=float(time_limit)))
    info = dict(status=int(res.status), message=str(res.message), optimal=bool(res.status == 0 and res.success),
                objective=None if res.fun is None else float(res.fun),
                dual_bound=None if getattr(res, 'mip_dual_bound', None) is None else float(res.mip_dual_bound),
                mip_gap=None if getattr(res, 'mip_gap', None) is None else float(res.mip_gap),
                time_limit_s=float(time_limit), solve_time_s=_time.perf_counter() - _t0)
    return res, info


def verify(services, nodes, choice):
    """Pemeriksaan eksak: tiap layanan tepat sekali; CPU/RAM fog feasible. Mengembalikan (ok, hotspot_cloud, cloud_fps)."""
    if len(choice) != len(services):
        return False, None, None
    load = {}
    for s, v in zip(services, choice):
        if nodes[v]['type'] in FOG:
            cpu, ram = load.get(v, (0.0, 0.0))
            load[v] = (cpu + s['cpu'], ram + s['ram'])
    ok = all(cpu <= nodes[v]['IPT'] * (1 + EPS) and ram <= nodes[v]['RAM'] + EPS for v, (cpu, ram) in load.items())
    cloud = [s for s, v in zip(services, choice) if nodes[v]['type'] == 'CLOUD']
    return ok, sum(s['hot'] for s in cloud), sum(s['fps'] for s in cloud)


def optimal_cloud_use(topology, applications, time_limits=(600.0, 600.0)):
    """Optimum dua tahap. Kembalikan dict yang dapat ditulis sebagai JSON. time_limits = (tahap 1, tahap 2) detik;
    bawaan 600/600 sama dengan studi utama."""
    services = _services(applications)
    nodes = {e['id']: e for e in topology['entity']}
    node_ids = [e['id'] for e in topology['entity'] if e['type'] in FOG or e['type'] == 'CLOUD']
    clouds = [v for v in node_ids if nodes[v]['type'] == 'CLOUD']
    if len(clouds) != 1:
        raise ValueError('Model mengasumsikan tepat satu node cloud')
    cloud = clouds[0]
    S, V = len(services), len(node_ids)
    n = S * V
    col = lambda i, j: i * V + j
    A_eq = np.zeros((S, n))
    for i in range(S):
        A_eq[i, i * V:(i + 1) * V] = 1.0
    b_eq = np.ones(S)
    rows, rhs = [], []
    for j, v in enumerate(node_ids):
        if nodes[v]['type'] in FOG:
            cpu, ram = np.zeros(n), np.zeros(n)
            for i, s in enumerate(services):
                cpu[col(i, j)], ram[col(i, j)] = s['cpu'], s['ram']
            rows += [cpu, ram]
            rhs += [float(nodes[v]['IPT']), float(nodes[v]['RAM'])]
    jc = node_ids.index(cloud)
    hot_obj = np.zeros(n)
    fps_obj = np.zeros(n)
    for i, s in enumerate(services):
        hot_obj[col(i, jc)] = 1.0 if s['hot'] else 0.0
        fps_obj[col(i, jc)] = s['fps']
    out = dict(model='MILP x[service,node]; fog CPU and RAM admission; cloud unlimited',
               objective_stage1='min hotspot services in cloud', objective_stage2='min total fps in cloud given stage-1 optimum',
               not_a_latency_optimum=True, services=S, nodes=V, hotspot_services=int(sum(s['hot'] for s in services)))
    res1, info1 = _solve(hot_obj, rows, rhs, A_eq, b_eq, n, time_limits[0])
    out['stage1'] = info1
    if not info1['optimal']:
        out.update(hotspot_cloud_optimum=None, cloud_fps_optimum=None, verified=False)
        return out
    z1 = int(round(res1.fun))
    choice1 = [node_ids[int(np.argmax(res1.x[i * V:(i + 1) * V]))] for i in range(S)]
    ok1, hot1, _ = verify(services, nodes, choice1)
    out['hotspot_cloud_optimum'] = z1
    out['stage1_verified'] = bool(ok1 and hot1 == z1)
    res2, info2 = _solve(fps_obj, rows + [hot_obj], rhs + [float(z1)], A_eq, b_eq, n, time_limits[1])
    out['stage2'] = info2
    if info2['optimal']:
        choice2 = [node_ids[int(np.argmax(res2.x[i * V:(i + 1) * V]))] for i in range(S)]
        ok2, hot2, fps2 = verify(services, nodes, choice2)
        out['cloud_fps_optimum'] = float(fps2)
        out['stage2_verified'] = bool(ok2 and hot2 == z1 and math.isclose(fps2, res2.fun, rel_tol=1e-9, abs_tol=1e-6))
        out['allocation'] = [dict(app=s['app'], module=s['module'], node=v, tier=nodes[v]['type']) for s, v in zip(services, choice2)]
    else:
        out['cloud_fps_optimum'] = None
        out['stage2_verified'] = False
        out['allocation'] = [dict(app=s['app'], module=s['module'], node=v, tier=nodes[v]['type']) for s, v in zip(services, choice1)]
    out['verified'] = out['stage1_verified']
    return out


def annotate(root):
    """Tulis scenario/placementOptimum.json di setiap run di bawah root yang belum memilikinya."""
    root = Path(root)
    done = 0
    for scenario in sorted(root.glob('**/apps_*/run_*/scenario')):
        target = scenario / 'placementOptimum.json'
        if target.exists():
            continue
        topo = json.loads((scenario / 'networkDefinition.json').read_text())
        apps = json.loads((scenario / 'appDefinition.json').read_text())
        target.write_text(json.dumps(optimal_cloud_use(topo, apps), indent=2, allow_nan=False))
        done += 1
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('results', type=Path)
    args = p.parse_args()
    print(f'placementOptimum.json ditulis untuk {annotate(args.results)} instans di {args.results}')


if __name__ == '__main__':
    main()
