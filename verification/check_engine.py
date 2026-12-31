"""Pemeriksaan kecil implementasi YAFS (revisi INASS, butir 1).

Menjalankan tiga skenario mini dengan runner.run_simulation (jalur yang sama dengan eksperimen):
  A. Serialisasi: 1 pesan 150.000 byte, link 405 Mbit/s (50.625 bytes/ms), PR 0 dan 28,75 ms.
  B. Okupansi link: 3 pesan dipancarkan bersamaan pada link yang sama; pisahkan serialisasi, propagasi, tunggu.
  C. Eksekusi CPU: dua layanan pada satu node (IPT 1000, 40.000 instruksi = 40 ms; reservasi 10 FPS = 400+400 <= 1000),
     kedatangan serentak vs berselang 50 ms; dibandingkan dengan model referensi CPU bersama (FIFO satu server dan
     processor sharing). Model referensi adalah pembanding diagnostik, bukan pengganti baseline.
Keluaran: results/diagnostics/engine_checks.json (nilai harapan, nilai aktual, selisih).
Pemakaian: python -m verification.check_engine
"""
import csv, json, shutil, sys, hashlib, platform
from pathlib import Path
import contextlib, io
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runner.run_simulation import run_simulation
from config.topology_params import mbps

OUT = ROOT / 'results' / 'diagnostics'
import tempfile
TMP = None

def app_def(i, instr, nbytes, out_bytes=2000):
    m = f'{i}_0'
    return {"id": i, "name": str(i), "deadline": 1e9, "transmission": [
                {"module": m, "message_in": f"M.USER.APP.{m}", "message_out": f"R.APP.{m}"},
                {"module": f"{m}_ACT", "message_in": f"R.APP.{m}"}],
            "module": [{"id": 0, "name": m, "RAM": 1, "instructions": instr, "type": "MODULE"},
                       {"id": 1000000 + i, "name": f"{m}_ACT", "RAM": 1, "IPT": 1, "instructions": 0, "type": "ACTUATOR", "source_message": f"M.USER.APP.{m}"}],
            "message": [{"id": 0, "name": f"M.USER.APP.{m}", "s": "None", "d": m, "instructions": instr, "bytes": nbytes},
                        {"id": 1, "name": f"R.APP.{m}", "s": m, "d": f"{m}_ACT", "instructions": 0, "bytes": out_bytes}]}

def run_case(name, entities, links, apps, sources, alloc, horizon=1000, drain=2000):
    d = TMP / name

    sc = d / 'scenario'; sc.mkdir(parents=True)
    (sc / 'networkDefinition.json').write_text(json.dumps({"entity": entities, "link": links}))
    (sc / 'appDefinition.json').write_text(json.dumps(apps))
    (sc / 'usersDefinition.json').write_text(json.dumps({"sources": sources}))
    (sc / 'allocDefinitionCheck.json').write_text(json.dumps({"initialAllocation": alloc}))
    with contextlib.redirect_stdout(io.StringIO()):
        run_simulation('CheckPlacement', stop_time=horizon, results_dir=d / 'res', scenarios_dir=sc, drain_time=drain, run_seed=1)
    comp = list(csv.DictReader(open(d / 'res' / 'sim_trace.csv')))
    link = list(csv.DictReader(open(d / 'res' / 'sim_trace_link.csv')))
    return comp, link

def src(app, node, start, period=1000.0):
    return {"id_resource": node, "app": str(app), "message": f"M.USER.APP.{app}_0", "period_ms": period, "start_ms": start}

def det_rows(comp):
    return sorted([r for r in comp if r['type'] == 'COMP_M' and not r['module'].endswith('_ACT')], key=lambda r: (float(r['time_in']), r['app']))

def check_A():
    res = []
    bw = mbps(405)
    for pr in (0.0, 28.75):
        ents = [{"id": 0, "IPT": 1e9, "RAM": 1e6}, {"id": 1, "IPT": 1e9, "RAM": 1e6}]
        comp, link = run_case(f'A_pr{pr}', ents, [{"s": 0, "d": 1, "PR": pr, "BW": bw}], [app_def(0, 1, 150000)],
                              [src(0, 0, 10)], [{"module_name": "0_0", "app": "0", "id_resource": 1}])
        lr = [r for r in link if r['message'].startswith('M.USER')][0]
        expected_ser = 150000 / bw
        res.append(dict(case=f'A: 150000 B, 405 Mbit/s, PR={pr} ms', expected_serialization_ms=round(expected_ser, 4),
                        expected_link_latency_ms=round(expected_ser + pr, 4), actual_link_latency_ms=round(float(lr['latency']), 4),
                        actual_serialization_ms=round(float(lr['latency']) - pr, 4),
                        match=abs(float(lr['latency']) - (expected_ser + pr)) < 1e-6))
    return res

def check_B():
    bw, pr = mbps(405), 28.75
    ser = 150000 / bw
    ents = [{"id": 0, "IPT": 1e9, "RAM": 1e6}, {"id": 1, "IPT": 1e9, "RAM": 1e6}]
    apps = [app_def(i, 1, 150000) for i in range(3)]
    comp, link = run_case('B_occupancy', ents, [{"s": 0, "d": 1, "PR": pr, "BW": bw}], apps,
                          [src(i, 0, 10) for i in range(3)], [{"module_name": f"{i}_0", "app": str(i), "id_resource": 1} for i in range(3)])
    rows = det_rows(comp)
    out = []
    for k, r in enumerate(sorted(rows, key=lambda r: float(r['time_reception']))):
        arrive = float(r['time_reception']); emit = float(r['time_emit'])
        yafs_expect = emit + (k + 1) * (ser + pr)          # propagasi ikut menahan link
        pipe_expect = emit + (k + 1) * ser + pr            # referensi fisik: hanya serialisasi menahan link
        out.append(dict(message=k + 1, emit_ms=emit, arrival_ms=arrive, serialization_ms=round(ser, 4), propagation_ms=pr,
                        waiting_ms=round(arrive - emit - ser - pr, 4), expected_yafs_convention_ms=round(yafs_expect, 4),
                        expected_pipelined_reference_ms=round(pipe_expect, 4),
                        matches_yafs_convention=abs(arrive - yafs_expect) < 1e-6))
    return out

def ref_shared(arrivals, service):
    """Model referensi CPU bersama. FIFO: satu server non-preemptive. PS: processor sharing kapasitas sama."""
    fifo, t = [], 0.0
    for a in sorted(arrivals):
        t = max(t, a) + service; fifo.append(t)
    # processor sharing untuk pekerjaan berukuran sama
    import itertools
    rem = {i: service for i in range(len(arrivals))}; arr = dict(enumerate(arrivals)); done = {}; now = 0.0
    while rem:
        active = [i for i in rem if arr[i] <= now + 1e-12]
        future = [arr[i] for i in rem if arr[i] > now + 1e-12]
        if not active: now = min(future); continue
        n = len(active); tfin = min(rem[i] for i in active) * n
        tnext = min(future) - now if future else float('inf')
        dt = min(tfin, tnext)
        for i in active: rem[i] -= dt / n
        now += dt
        for i in [i for i in active if rem[i] <= 1e-9]: done[i] = now; del rem[i]
    return fifo, [done[i] for i in range(len(arrivals))]

def check_C():
    out = []
    w, ipt = 40000, 1000.0
    for label, starts in (('serentak', (10, 10)), ('berselang 50 ms', (10, 60))):
        # sumber di node 0, kedua layanan di node 1; link sangat cepat (PR 0) agar kedatangan = waktu emisi
        ents = [{"id": 0, "IPT": 1e9, "RAM": 1e6}, {"id": 1, "IPT": ipt, "RAM": 1e6}]
        comp, link = run_case('C_' + label.split()[0], ents, [{"s": 0, "d": 1, "PR": 0.0, "BW": 1e12}],
                              [app_def(i, w, 150000) for i in range(2)],
                              [src(i, 0, s) for i, s in enumerate(starts)], [{"module_name": f"{i}_0", "app": str(i), "id_resource": 1} for i in range(2)])
        rows = sorted(det_rows(comp), key=lambda r: r['app'])
        fin_yafs = [float(r['time_out']) for r in rows]
        arr = [float(r['time_reception']) for r in rows]
        fifo, ps = ref_shared(arr, w / ipt)
        out.append(dict(case=f'C: dua layanan, {label}', arrivals_ms=arr, service_ms=w / ipt,
                        yafs_finish_ms=fin_yafs, ref_fifo_finish_ms=fifo, ref_ps_finish_ms=ps,
                        yafs_response_ms=[f - a for f, a in zip(fin_yafs, arr)],
                        ref_fifo_response_ms=[f - a for f, a in zip(fifo, arr)],
                        ref_ps_response_ms=[round(f - a, 4) for f, a in zip(ps, arr)],
                        differs_from_shared=any(abs(a - b) > 1e-6 for a, b in zip(sorted(fin_yafs), sorted(fifo)))))
    return out

def env():
    import simpy, networkx, numpy, scipy, pandas
    return dict(python=platform.python_version(), platform=platform.platform(), simpy=simpy.__version__,
                networkx=networkx.__version__, numpy=numpy.__version__, scipy=scipy.__version__, pandas=pandas.__version__,
                yafs='vendored YAFS with local loader change; sha256 per file in SOURCE_MANIFEST.json',
                yafs_core_sha256=hashlib.sha256((ROOT / 'yafs/core.py').read_bytes()).hexdigest(),
                unit_mapping='config: BW bytes/ms (1 Mbit/s = 125 bytes/ms), PR ms, IPT instructions/ms, RAM MB; '
                             'config.units.engine_topology divides BW by 1e6 because YAFS computes transmit = bytes/(BW*1e6); '
                             'resulting transmit time is bytes/(BW bytes/ms) in ms; YAFS service time = instructions/IPT ms')

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    r = dict(environment=env(), A_serialization=check_A(), B_link_occupancy=check_B(), C_cpu_execution=check_C())
    (OUT / 'engine_checks.json').write_text(json.dumps(r, indent=2, ensure_ascii=False))
    print(json.dumps(r, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='yafs-engine-') as scratch:
        TMP = Path(scratch)
        main()
