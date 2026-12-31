"""Definisi skenario baseline, satu-satunya skenario benchmark, dan kuncinya (config/baseline_lock.json).

Skenario = infrastruktur, aplikasi, trafik, jaringan, dan aturan admission bersama. Algoritma placement TIDAK bagian dari
skenario: peneliti lain memasukkan algoritmanya sendiri pada skenario yang sama. Bagian "evaluation" adalah protokol evaluasi
yang dipakai untuk algoritma baseline di repo ini.

Perubahan apa pun pada konfigurasi yang memengaruhi nilai di bawah membuat tes gagal sampai kunci diperbarui dengan
`python -m config.baseline --write` dan VERSION dinaikkan (hasil lama tidak boleh dicampur dengan versi baru).
Pemakaian: python -m config.baseline [--check | --write]
"""
import contextlib
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / 'config' / 'baseline_lock.json'
MANIFEST = ROOT / 'data' / 'cameras_CITYFLOW_EST.csv'
VERSION = 'baseline-v2'


def current_baseline():
    from config import app_params, protocol, topology_params as tp, users_params as up
    from generator.generate_scenario import generate_applications
    from generator.hierarchical_topology import generate_hierarchical_topology, load_cameras
    from placements.metaheuristic import _common as common

    cams = load_cameras(MANIFEST)
    topo, _ = generate_hierarchical_topology(cams)
    layers, multiplier, fixed = up.DESIGNS['normal'][0]
    with contextlib.redirect_stdout(io.StringIO()):
        apps = generate_applications(cams, layers, multiplier, 0, fixed_deadline=fixed)
    module = next(m for m in apps[0]['module'] if m['type'] == 'MODULE')
    count = Counter(e['type'] for e in topo['entity'])
    links = {}
    for l in topo['link']:
        links.setdefault(l['class'], dict(count=0, bandwidth_mbit_s=l['BW'] / 125, propagation_ms_one_way=l['PR']))
        links[l['class']]['count'] += 1
    engine = json.loads((ROOT / 'SOURCE_MANIFEST.json').read_text())['yafs_sha256']
    return {
        'version': VERSION,
        'scenario': {
            'manifest': {'file': MANIFEST.relative_to(ROOT).as_posix(), 'sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                         'cameras': len(cams), 'intersections': len({c['intersection_id'] for c in cams}),
                         'zones': len({c['zone_id'] for c in cams}), 'note': 'locations and grouping estimated from CityFlow Fig. 2; zones are synthetic'},
            'workload': {'applications': len(apps), 'modules_per_application': 1, 'fps_per_camera': apps[0]['fps'],
                         'requests_per_second': sum(a['fps'] for a in apps), 'arrival': 'periodic, random initial phase per camera',
                         'deadline_ms': apps[0]['deadline'], 'deadline_measured': 'from frame emission until the response returns',
                         'request_bytes': module['bytes'], 'response_bytes': module['output_bytes'],
                         'det_load_units': module['instructions'], 'ram_per_det_mb': module['RAM']},
            'topology': {'shape': 'camera -> L1 -> L2 -> L3 -> cloud (tree; no lateral links)', 'nodes': dict(count),
                         'max_cameras_per_l1': tp.C_ATTACH, 'sizing_rho_max': tp.RHO_MAX,
                         'sizing_rule': 'L1 per intersection group; L2 per zone from residual streams; L3 not counted in sizing',
                         'links': links},
            'devices': {**{t: dict(hw=tp.NODE_CLASSES[t]['hw'], ipt_inst_per_ms=tp.NODE_CLASSES[t]['IPT'], ram_mb=tp.NODE_CLASSES[t]['RAM'])
                           for t in ('L1', 'L2', 'L3')},
                        'CLOUD': dict(hw=tp.CLOUD_ATTRS['hw'], ipt_inst_per_ms=tp.CLOUD_ATTRS['IPT'], ram_mb=tp.CLOUD_ATTRS['RAM'])},
            'latency_assumption': 'measured ICMP latency midpoint treated as RTT; one-way propagation = RTT / 2',
            'admission': {'cpu': 'static reservation cpu_rate = load x fps / 1000 must not exceed node IPT (100%)',
                          'ram': 'sum of service RAM must not exceed node RAM', 'cloud': 'not limited (compute and RAM assumed sufficient)'},
            'simulation': {'emission_ms': protocol.EMISSION_MS, 'drain_ms': protocol.DRAIN_MS, 'placement': 'static during simulation',
                           'routing': 'shortest path (YAFS hop_aware)', 'link_model': 'a link is held for transmission + propagation per message',
                           'cpu_model': 'no CPU sharing between modules; each module processes one frame at a time'},
            'engine_sha256_of_yafs_files': hashlib.sha256(json.dumps(engine, sort_keys=True).encode()).hexdigest(),
        },
        'evaluation': {
            'objective': 'lexicographic: predicted deadline misses > cloud request-rate share > mean normalised latency > fog CPU imbalance',
            'objective_scale_weights': dict(miss=common.W_MISS, cloud=common.W_CLOUD, latency=common.W_LATENCY, balance=common.W_BALANCE),
            'algorithms': list(protocol.CONFIRMATION_ALGORITHMS), 'evaluation_budget': protocol.BUDGET,
            'exploration': {'seed': protocol.EXPLORATION_SEED, 'runs': protocol.NORMAL_RUNS},
            'confirmation': {'seed': protocol.CONFIRMATION_SEED, 'runs': protocol.CONFIRMATION_RUNS},
            'targets': {'ontime_target': protocol.ONTIME_TARGET, 'severe_below': protocol.ONTIME_SEVERE},
            'metrics': ['ontime_delivery_ratio', 'completion_ratio', 'requested_cloud_ratio', 'mean_completed_response_ms',
                        'p95_completed_response_ms (+ per tier)', 'unfinished = 1 - completion_ratio'],
        },
    }


def diff(a, b, path=''):
    """Daftar jalur nilai yang berbeda antara dua struktur bersarang."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff(a.get(k, '<tidak ada>'), b.get(k, '<tidak ada>'), f'{path}/{k}')
        return out
    return [] if a == b else [f'{path}: kunci={b!r} sekarang={a!r}']


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    current = current_baseline()
    if '--write' in args:
        LOCK.write_text(json.dumps(current, indent=2, ensure_ascii=False) + '\n')
        print('Kunci ditulis:', LOCK)
        return 0
    locked = json.loads(LOCK.read_text()) if LOCK.exists() else None
    if locked is None:
        print('Berkas kunci belum ada; jalankan --write')
        return 1
    problems = diff(current, locked)
    print('Konfigurasi sesuai kunci' if not problems else '\n'.join(problems))
    return 0 if not problems else 1


if __name__ == '__main__':
    sys.exit(main())
