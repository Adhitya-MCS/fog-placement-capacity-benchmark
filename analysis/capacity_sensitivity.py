"""Sensitivitas kapasitas (analitis, tanpa simulasi): penskalaan BERSAMA IPT L2 dan L3 pada topologi tetap 23/17/1.

Pemakaian: python -m analysis.capacity_sensitivity OUT_DIR
Untuk tiap kondisi beban (config/load_profiles.py) dan faktor skala, hitung batas bawah analitis (hotspot homogen) dan optimum
eksak dua tahap (analysis.exact_placement). IPT L1 (Raspberry Pi 5, dari waktu DET CPU terukur di literatur) tidak diskalakan; IPT cloud tidak
memengaruhi optimum placement karena cloud tidak dibatasi admission, sehingga tidak diubah di sini (penskalaan cloud hanya untuk simulasi
dampak). Ini penskalaan bersama, bukan seluruh kemungkinan ketidakpastian +-40% (L2 dan L3 bisa menyimpang ke arah berbeda).

Titik simulasi dipilih deterministik SEBELUM simulasi: untuk tiap faktor konsentrasi k, setiap pasangan faktor skala bertetangga yang
optimum jumlah hotspot ke cloud-nya berbeda menyumbang kedua sisinya; faktor 1,0 selalu ikut. Kondisi merata tidak punya hotspot;
optimum total FPS ke cloud-nya dilaporkan sebagai informasi kelayakan baseline, tidak dipakai memilih titik.
"""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path

from analysis.capacity_bound import hotspot_slot_bound
from analysis.exact_placement import optimal_cloud_use
from config import load_profiles as lp
from generator.hierarchical_topology import scale_ipt

SCALE_FACTORS = (0.6, 0.8, 1.0, 1.2, 1.4)   # Desain: rentang ketidakpastian +-40% IPT turunan MIPS
SCALED_TIERS = ('L2', 'L3')
MANIFEST = 'data/cameras_CITYFLOW_EST.csv'


def sweep(conditions=None, factors=SCALE_FACTORS):
    from generator.generate_scenario import generate_applications
    from generator.hierarchical_topology import generate_hierarchical_topology, load_cameras
    cams = load_cameras(MANIFEST)
    topo, _ = generate_hierarchical_topology(cams)
    rows = []
    for condition in conditions or lp.conditions():
        profile = lp.per_camera_load(condition, cams)
        with contextlib.redirect_stdout(io.StringIO()):
            apps = generate_applications(cams, 1, 1.0, 0, True, 0.0, None, None if condition == lp.UNIFORM else profile)
        parsed = lp.parse_condition(condition)
        for f in factors:
            t = scale_ipt(topo, f, SCALED_TIERS)
            opt = optimal_cloud_use(t, apps)
            try:
                bound = hotspot_slot_bound(t, apps)
            except ValueError:
                bound = None
            rows.append(dict(condition=condition, location=parsed[0] if parsed else 'uniform', factor_k=parsed[1] if parsed else 1.0,
                             ipt_scale=f, ipt_L2=next(e['IPT'] for e in t['entity'] if e['type'] == 'L2'),
                             ipt_L3=next(e['IPT'] for e in t['entity'] if e['type'] == 'L3'),
                             lower_bound=None if bound is None else bound['lower_bound_cloud'],
                             slots_L1=None if bound is None else bound['slots_by_tier']['L1'],
                             slots_L2=None if bound is None else bound['slots_by_tier']['L2'],
                             slots_L3=None if bound is None else bound['slots_by_tier']['L3'],
                             opt_hotspot_cloud=opt['hotspot_cloud_optimum'], opt_cloud_fps=opt['cloud_fps_optimum'],
                             optimal=opt['stage1']['optimal'] and opt['stage2']['optimal'], verified=opt['verified'] and opt.get('stage2_verified', False)))
    return rows


def select_points(rows, factors=SCALE_FACTORS):
    """Aturan deterministik: per k, kedua sisi setiap perubahan optimum hotspot antar-faktor bertetangga; 1,0 selalu ikut."""
    chosen = {}
    for k in sorted({r['factor_k'] for r in rows if r['location'] != 'uniform'}):
        opt = {}
        for f in factors:
            values = {r['opt_hotspot_cloud'] for r in rows if r['factor_k'] == k and r['ipt_scale'] == f and r['location'] != 'uniform'}
            if len(values) != 1:
                raise ValueError(f'Optimum berbeda antar-lokasi pada k={k}, skala={f}: {values}')
            opt[f] = values.pop()
        points = {1.0}
        for a, b in zip(factors, factors[1:]):
            if opt[a] != opt[b]:
                points.update((a, b))
        chosen[k] = sorted(points)
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = sweep()
    with (args.out / 'capacity_sensitivity.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    points = select_points(rows)
    (args.out / 'simulation_points.json').write_text(json.dumps(dict(rule=select_points.__doc__, scaled_tiers_analysis=list(SCALED_TIERS),
        scaled_tiers_simulation=['L2', 'L3', 'CLOUD'], factors=list(SCALE_FACTORS), points={str(k): v for k, v in points.items()}), indent=2))
    print('k  ' + ''.join(f'x{f:<5}' for f in SCALE_FACTORS) + '  (optimum hotspot ke cloud; uniform: optimum FPS ke cloud)')
    for k in sorted({r['factor_k'] for r in rows}):
        sel = [r for r in rows if r['factor_k'] == k and r['location'] in ('H1', 'uniform')]
        cells = [(r['opt_cloud_fps'] if r['location'] == 'uniform' else r['opt_hotspot_cloud']) for r in sorted(sel, key=lambda r: r['ipt_scale'])]
        print(f'{k:<4}' + ''.join(f'{c!s:<6}' for c in cells))
    print('titik simulasi:', points)
    print('semua optimal dan terverifikasi:', all(r['optimal'] and r['verified'] for r in rows))


if __name__ == '__main__':
    main()
