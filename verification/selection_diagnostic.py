"""Diagnostik pemilihan pada kumpulan kandidat identik (revisi INASS putaran 2). Tanpa YAFS; tidak mengubah baseline.

Pertanyaan: bila solusi hotspot-optimal sudah dievaluasi oleh pencarian, apakah objective J (leksikografis: miss, porsi laju cloud,
latensi, ketimpangan) memilih solusi lain? Pencarian dijalankan ulang dengan seed tersimpan dan anggaran 3.000 evaluasi. Setiap
kandidat yang dievaluasi direkam lewat pembungkus _common._compute_total_cost: pembungkus hanya membaca kromosom dan mengembalikan
nilai yang sama, tidak memakai RNG, sehingga lintasan pencarian identik dengan eksekusi asli (diperiksa: reproduces_stored).

Aturan pemilihan pada kumpulan kandidat P yang sama (semua kandidat P sudah lolos repair, jadi feasible; diperiksa):
  select_J        : kandidat dengan J terkecil, seri -> kemunculan pertama (sama dengan pencarian asli).
  select_hotfirst : kandidat dengan hotspot-cloud terkecil; seri -> J terkecil; seri -> kemunculan pertama.
Klasifikasi per (instans, algoritma), hanya bila optimum hotspot tersertifikasi:
  selected_optimal     : hot(select_J) == H*
  selection_mismatch   : hot(select_J) > H* dan min_P hot == H*   (optimum ada di P, tetapi J memilih yang lain)
  pool_not_optimal     : min_P hot > H*                            (P tidak memuat solusi hotspot-optimal)
Pemilihan hotfirst adalah pemilihan ulang post hoc atas P; ia tidak mengubah lintasan pencarian dan bukan algoritma baru.

Sumber instans:
  main : 580 aliran (130 concentration_location_v2 + 60 validation_v2/heterogeneous + 390 validation_v2/capacity_sim),
         seed = stable_seed(application_seed, workload, alg); optimum dari scenario/placementOptimum.json.
  iv1  : 300 instans independen (validation_independent.generate), seed = stable_seed(master_seed, version, index, alg);
         optimum dari results/independent_validation_iv1/results.csv (stage 1 tersertifikasi untuk semua instans).
Algoritma: GA, PSO, Random (anggaran 3.000).

Pemakaian: python -m verification.selection_diagnostic {main ROOT_RESULTS | iv1 RESULTS_CSV} --out CSV [--start N --count M]
"""
import argparse, contextlib, csv, hashlib, io, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from placements.metaheuristic import _common as C
from runner.search import optimize

ALGS = ('GA', 'PSO', 'Random')
BUDGET = 3000


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:4], 'big')


class Recorder:
    def __init__(self):
        self.orig = C._compute_total_cost
        self.rows = []
        self.hot = None

    def __enter__(self):
        rec = self
        def wrapped(chrom, prob, bounds, *, penalise_invalid=True):
            v = rec.orig(chrom, prob, bounds, penalise_invalid=penalise_invalid)
            if rec.hot is None:
                rec.hot = {i for i in range(len(prob.services)) if prob.service_to_app[i] in rec.hot_apps}
            cl = prob.cloud_id
            rec.rows.append((v, sum(1 for i in rec.hot if chrom[i] == cl), sum(1 for n in chrom if n == cl),
                             sum(C._request_rate(i, prob) for i, n in enumerate(chrom) if n == cl),
                             C.evaluate_cpu_valid(chrom, prob) and C.evaluate_ram_valid(chrom, prob)))
            return v
        C._compute_total_cost = wrapped
        return self

    def __exit__(self, *a):
        C._compute_total_cost = self.orig


def diagnose(topo, apps, users, seed, opt_h):
    rec = Recorder(); rec.hot_apps = {str(a['id']) for a in apps if a.get('hotspot')}
    with rec, contextlib.redirect_stdout(io.StringIO()):
        alloc, info = optimize(ALG_CUR[0], topo, apps, users, seed, BUDGET)
    P = rec.rows
    jsel = min(range(len(P)), key=lambda k: (P[k][0], k))
    hsel = min(range(len(P)), key=lambda k: (P[k][1], P[k][0], k))
    min_h = P[hsel][1]
    first_min = next(k for k in range(len(P)) if P[k][1] == min_h) + 1
    first_opt = next((k + 1 for k in range(len(P)) if opt_h is not None and P[k][1] == opt_h), None)
    sel_h = P[jsel][1]
    cls = None
    if opt_h is not None:
        cls = 'selected_optimal' if sel_h == opt_h else ('selection_mismatch' if min_h == opt_h else 'pool_not_optimal')
    oc = info['objective_components']
    return dict(evaluations=len(P), pool_all_feasible=all(r[4] for r in P), pool_distinct_hot_values=len({r[1] for r in P}),
                sel_J=P[jsel][0], sel_hot=sel_h, sel_services_cloud=P[jsel][2], sel_cloud_rps=round(P[jsel][3], 6),
                sel_eval_index=jsel + 1, sel_misses=oc['predicted_deadline_misses'], sel_cloud_share=oc['cloud_rate_share'],
                sel_latency=oc['mean_normalised_latency'], sel_imbalance=oc['fog_cpu_imbalance'],
                hf_J=P[hsel][0], hf_hot=min_h, hf_services_cloud=P[hsel][2], hf_cloud_rps=round(P[hsel][3], 6), hf_eval_index=hsel + 1,
                first_eval_min_hot=first_min, first_eval_opt_hot=first_opt, opt_hot=opt_h,
                gap_J=None if opt_h is None else sel_h - opt_h, gap_hf=None if opt_h is None else min_h - opt_h,
                classification=cls, search_best_fitness=info['best_fitness']), alloc


ALG_CUR = [None]
FIELDS = ['source', 'instance', 'family', 'condition', 'regime', 'algorithm', 'seed', 'opt_hot', 'opt_certified', 'opt_cloud_rps',
          'stage2_verified', 'reproduces_stored', 'evaluations', 'pool_all_feasible', 'pool_distinct_hot_values',
          'sel_J', 'sel_hot', 'sel_services_cloud', 'sel_cloud_rps', 'sel_eval_index', 'sel_misses', 'sel_cloud_share', 'sel_latency',
          'sel_imbalance', 'hf_J', 'hf_hot', 'hf_services_cloud', 'hf_cloud_rps', 'hf_eval_index', 'first_eval_min_hot',
          'first_eval_opt_hot', 'gap_J', 'gap_hf', 'classification', 'search_best_fitness']


def main_items(root):
    families = ('concentration_location_v2', 'validation_v2/heterogeneous', 'validation_v2/capacity_sim')
    runs = sorted({p.parent.parent for family in families
                   for p in (Path(root) / family).rglob('Random/instance.json')})
    for rd in runs:
        sc = rd / 'scenario'
        topo, apps, users = (json.loads((sc / f).read_text()) for f in ('networkDefinition.json', 'appDefinition.json', 'usersDefinition.json'))
        opt = json.loads((sc / 'placementOptimum.json').read_text())
        rel = str(rd.relative_to(Path(root)))
        fam = 'main' if rel.startswith('concentration_location_v2') else ('heterogeneous' if '/heterogeneous/' in rel else 'capacity')
        for alg in ALGS:
            inst = json.loads((rd / alg / 'instance.json').read_text())
            stored = {s['app']: s['node'] for s in json.loads((rd / alg / 'placement.json').read_text())['services']}
            certified = bool(opt['stage1']['optimal'] and opt.get('stage1_verified'))
            yield dict(source='main', instance=rel, family=fam, condition=inst['load_condition'], regime='', algorithm=alg,
                       seed=stable_seed(inst['application_seed'], inst['workload'], alg),
                       opt_hot=opt['hotspot_cloud_optimum'] if certified else None, opt_certified=certified,
                       opt_cloud_rps=opt.get('cloud_fps_optimum'), stage2_verified=bool((opt.get('stage2') or {}).get('optimal') and opt.get('stage2_verified', True))), \
                (topo, apps, users), ('alloc', stored)


def iv1_items(results_csv, start, count):
    from validation_independent.generate import generate, PROTOCOL
    rows = {}
    for r in csv.DictReader(open(results_csv)):
        rows[(int(r['index']), r['algorithm'])] = r
    idxs = sorted({k[0] for k in rows})[start:start + count]
    for idx in idxs:
        g = generate(idx)
        for alg in ALGS:
            r = rows[(idx, alg)]
            certified = r['certified'] == 'True'
            s2 = r['stage2_verified'] == 'True'
            opt_rps = float(r['cloud_rps']) - float(r['excess_cloud_rps']) if r['excess_cloud_rps'] not in ('', 'None') else None
            yield dict(source='iv1', instance=f'{idx:04d}', family='independent', condition='', regime=r['regime'], algorithm=alg,
                       seed=stable_seed(PROTOCOL['master_seed'], PROTOCOL['version'], idx, alg),
                       opt_hot=int(r['opt_hotspot_cloud']) if certified else None, opt_certified=certified,
                       opt_cloud_rps=opt_rps, stage2_verified=s2), \
                (g['topology'], g['applications'], g['users']), ('summary', (int(r['hotspot_cloud']), float(r['objective'])))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('source', choices=['main', 'iv1']); ap.add_argument('path')
    ap.add_argument('--out', required=True); ap.add_argument('--start', type=int, default=0); ap.add_argument('--count', type=int, default=10**9)
    a = ap.parse_args()
    if a.source == 'main':
        items = list(main_items(a.path))[a.start * 3:(a.start + a.count) * 3]
    else:
        items = iv1_items(a.path, a.start, a.count)
    out = Path(a.out); new = not out.exists(); n = 0
    with open(out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
        if new: w.writeheader()
        for base, (topo, apps, users), (kind, stored) in items:
            ALG_CUR[0] = base['algorithm']
            d, alloc = diagnose(topo, apps, users, base['seed'], base['opt_hot'])
            if kind == 'alloc':
                got = {x['app']: x['id_resource'] for x in alloc if not x['module_name'].endswith('_ACT')}
                repro = all(got[k] == v for k, v in stored.items())
            else:
                repro = d['sel_hot'] == stored[0] and abs(d['sel_J'] - stored[1]) < 1e-9
            w.writerow(dict(base, reproduces_stored=repro, **d)); f.flush(); n += 1
    print(n, 'rows')


if __name__ == '__main__':
    main()
