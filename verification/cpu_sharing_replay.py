"""Diagnostik dampak antrean per modul YAFS (revisi INASS, butir 1, pemeriksaan CPU).

YAFS memberi setiap modul proses dan antrean sendiri dengan IPT penuh node (lihat verification/check_engine.py, kasus C).
Skrip ini memutar ulang tahap pemrosesan DET dari trace yang SUDAH ADA dengan model referensi CPU bersama:
satu server FIFO per node, kapasitas = IPT node, urutan = waktu tiba di modul (time_reception), waktu layanan sama.
Tambahan tunggu per request = selesai_FIFO_bersama - time_out_YAFS; latensi referensi = latensi YAFS + tambahan itu.
Jaringan setelah pemrosesan tidak dimodelkan ulang (diagnostik orde pertama, bukan pengganti baseline).
Request yang tidak selesai di YAFS tetap tidak selesai; request yang selesai bisa menjadi tidak selesai bila
melewati observation_end setelah tambahan.

Pemakaian: python -m verification.cpu_sharing_replay RESULTS_PKG [RESULTS_PKG ...] --out results/diagnostics/cpu_replay.csv
"""
import argparse, csv, json, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def replay(trace):
    d = trace.parent
    meta = json.loads((d / 'simulation_metadata.json').read_text()); end = meta['observation_end_ms']
    ledger = json.loads((d / 'emissions.json').read_text())
    apps = {str(a['id']): a for a in json.loads((d / 'appDefinition.json').read_text())}
    nodes = {n['id']: n for n in json.loads((d / 'networkDefinition.json').read_text())['entity']}
    df = pd.read_csv(trace); df['app'] = df['app'].astype(str)
    comp = df[df['type'] == 'COMP_M']
    task = comp[~comp['module'].str.endswith('_ACT')].copy()
    act = comp[comp['module'].str.endswith('_ACT')][['id', 'app', 'time_out']].rename(columns={'time_out': 'done'})
    # FIFO bersama per node
    task = task.sort_values(['TOPO.dst', 'time_reception', 'time_in', 'id'])
    extra = []
    for node, g in task.groupby('TOPO.dst', sort=False):
        t = -1e18
        for arr, svc, out in zip(g['time_reception'], g['service'], g['time_out']):
            t = max(t, arr) + svc
            extra.append(max(0.0, t - out))
    task['extra'] = extra
    rt = task.merge(act, on=['id', 'app'], how='left')
    rt['deadline'] = rt['app'].map(lambda a: float(apps[a]['deadline']))
    done_y = rt['done'].notna() & (rt['done'] < end)
    lat_y = rt['done'] - rt['time_emit']
    done_s = done_y & (rt['done'] + rt['extra'] < end)
    lat_s = lat_y + rt['extra']
    n = len(ledger)
    multi = task.groupby('TOPO.dst')['module'].nunique()
    shared_nodes = [int(k) for k, v in multi.items() if v > 1]
    tiers = {k: nodes[k].get('type') for k in shared_nodes}
    hot = rt['app'].map(lambda a: bool(apps[a].get('hotspot')))
    q = lambda s: float(s.quantile(0.95)) if len(s) else None
    return dict(emitted=n, completed_yafs=int(done_y.sum()), completed_shared=int(done_s.sum()),
                ontime_yafs=float(((lat_y <= rt['deadline']) & done_y).sum() / n),
                ontime_shared=float(((lat_s <= rt['deadline']) & done_s).sum() / n),
                p95_yafs=q(lat_y[done_y]), p95_shared=q(lat_s[done_s]),
                p95_hot_yafs=q(lat_y[done_y & hot]), p95_hot_shared=q(lat_s[done_s & hot]),
                mean_extra_ms=float(rt['extra'].mean()), max_extra_ms=float(rt['extra'].max()),
                requests_delayed=int((rt['extra'] > 1e-6).sum()),
                shared_nodes=len(shared_nodes), shared_tiers=','.join(sorted(f'{tiers[k]}' for k in shared_nodes)))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('pkgs', nargs='+'); ap.add_argument('--out', required=True)
    ap.add_argument('--start', type=int, default=0); ap.add_argument('--count', type=int, default=10**9)
    a = ap.parse_args()
    traces = sorted(t for p in a.pkgs for t in Path(p).rglob('sim_trace.csv'))[a.start:a.start + a.count]
    out = Path(a.out); new = not out.exists()
    with open(out, 'a', newline='') as f:
        w = None
        for t in traces:
            r = replay(t)
            parts = t.parent.parts
            i = parts.index('results') if 'results' in parts else -1
            row = dict(path='/'.join(parts[i + 1:]), pkg=parts[i + 1], algorithm=parts[-1], run=parts[-2], **r)
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row)); 
                if new: w.writeheader()
            w.writerow(row)
    print(len(traces), 'traces')

if __name__ == '__main__':
    main()


def summarize(csv_path, out_path):
    d = pd.read_csv(csv_path)
    d['sub'] = d['pkg'] + d['path'].str.split('/').str[1].where(d.pkg == 'validation_v2', '').radd('/').where(d.pkg == 'validation_v2', '')
    d['d_ontime'] = d['ontime_shared'] - d['ontime_yafs']; d['d_p95'] = d['p95_shared'] - d['p95_yafs']
    d['d_comp'] = d['completed_shared'] - d['completed_yafs']
    g = d.groupby('sub').agg(simulations=('path', 'size'), runs_ontime_changed=('d_ontime', lambda x: int((x.abs() > 1e-9).sum())),
                             min_delta_ontime=('d_ontime', 'min'), runs_p95_changed=('d_p95', lambda x: int((x.abs() > 1e-6).sum())),
                             max_delta_p95_ms=('d_p95', 'max'), runs_completion_changed=('d_comp', lambda x: int((x != 0).sum())),
                             delayed_requests=('requests_delayed', 'sum'), emitted=('emitted', 'sum'),
                             mean_extra_ms=('mean_extra_ms', 'mean'), max_extra_ms=('max_extra_ms', 'max'))
    g['delayed_share'] = g['delayed_requests'] / g['emitted']
    g.round(4).to_csv(out_path)
    return g
