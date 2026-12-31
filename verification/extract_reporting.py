"""Ekstraksi pelaporan per simulasi dari hasil yang sudah ada (revisi INASS, butir 3). Tidak menjalankan ulang apa pun.

Keluaran (results/diagnostics/):
  run_level_reporting.csv : per simulasi: emitted, completed, on-time, completed-late, unfinished, rasio, p95 bersyarat
                            (hanya request selesai), hotspot di cloud, semua layanan di cloud, request/s ke cloud, dan untuk
                            placement: evaluasi aktual, batas, alasan berhenti, objective + komponen, waktu placement, repair.
  allocations_long.csv    : alokasi per paket, kondisi, run, algoritma, layanan (node dan tier).
Waktu placement = execution_time_sec dari runner.search.optimize (time.perf_counter di sekitar konstruksi/pencarian,
termasuk build_problem); TIDAK termasuk solver acuan atau simulasi YAFS.
Pemakaian: python -m verification.extract_reporting
"""
import csv, json, platform
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'diagnostics'
PKGS = ['baseline_v2', 'concentration_location_v2', 'ordering_diagnostic_v2', 'validation_v2/heterogeneous', 'validation_v2/capacity_sim']

def stop_reason(alg, t):
    ev, lim = t['fitness_evaluations'], t['evaluation_limit']
    if lim == 1: return 'single construction'
    if ev >= lim: return 'evaluation budget reached'
    return {'GA': 'population cost spread < 1e-12 (early convergence)', 'PSO': 'iteration limit'}.get(alg, 'other')

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, alloc = [], []
    for pkg in PKGS:
        for mfile in sorted((ROOT / 'results' / pkg).rglob('metrics.json')):
            d = mfile.parent; alg = d.name; run = d.parent.name; cond = d.parent.parent.parent.name
            m = json.loads(mfile.read_text()); t = json.loads((d / 'time_log.json').read_text())
            p = json.loads((d / 'placement.json').read_text())
            inst = json.loads((d / 'instance.json').read_text())
            ontime = round(m['ontime_delivery_ratio'] * m['emitted'])
            svc = p['services']
            oc = t.get('objective_components', {})
            rows.append(dict(package=pkg, condition=cond, run=run, algorithm=alg, ipt_scale=inst.get('ipt_scale', 1.0),
                emitted=m['emitted'], completed=m['completed'], ontime=ontime, completed_late=m['completed'] - ontime,
                unfinished=m['unfinished'], completion_ratio=m['completion_ratio'], ontime_ratio=m['ontime_delivery_ratio'],
                p95_completed_ms=m['p95_completed_response_ms'], p95_completed_hotspot_ms=m.get('p95_response_ms_hotspot'),
                p95_scope='conditional on completion (unfinished excluded)',
                hotspot_cloud=sum(1 for s in svc if s['tier'] == 'CLOUD' and s.get('hotspot')),
                services_cloud=sum(1 for s in svc if s['tier'] == 'CLOUD'),
                cloud_rps=round(sum(s['fps'] for s in svc if s['tier'] == 'CLOUD'), 6),
                evaluations=t['fitness_evaluations'], evaluation_limit=t['evaluation_limit'], stop_reason=stop_reason(alg, t),
                objective=t['best_fitness'], obj_predicted_deadline_misses=oc.get('predicted_deadline_misses'),
                obj_cloud_rate_share=oc.get('cloud_rate_share'), obj_mean_normalised_latency=oc.get('mean_normalised_latency'),
                obj_fog_cpu_imbalance=oc.get('fog_cpu_imbalance'), placement_time_s=t['execution_time_sec'],
                repair_calls=t.get('repair_calls'), repaired_genes=t.get('repaired_genes')))
            for s in svc:
                alloc.append(dict(package=pkg, condition=cond, run=run, algorithm=alg, app=s['app'], camera=s['camera'],
                                  hotspot=bool(s.get('hotspot')), fps=s['fps'], node=s['node'], tier=s['tier']))
    for name, data in (('run_level_reporting.csv', rows), ('allocations_long.csv', alloc)):
        with open(OUT / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (OUT / 'timing_environment.json').write_text(json.dumps(dict(
        note='Placement times were measured during these runs; '
             'they cover runner.search.optimize only (no reference solver, no YAFS).',
        python=platform.python_version(), platform=platform.platform(), machine=platform.machine(),
        processor=platform.processor()), indent=2))
    print(len(rows), 'simulations;', len(alloc), 'allocation rows')

if __name__ == '__main__':
    main()
