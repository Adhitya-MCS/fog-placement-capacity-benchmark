"""Generator instans independen (protocol.json). Format keluaran sama dengan skenario utama (topology, applications, users),
sehingga runner.search.optimize dan analysis.exact_placement dipakai tanpa perubahan."""
import hashlib, json, math, random
from pathlib import Path
HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / 'protocol.json').read_text())

def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256('|'.join(map(str, parts)).encode()).digest()[:4], 'big')

def mbps(x): return x * 125.0

def generate(index, P=PROTOCOL):
    rng = random.Random(stable_seed(P['master_seed'], P['version'], index, 'instance'))
    T, S, H = P['topology'], P['services'], P['hotspots']
    regime = ['loose', 'near', 'shortage'][index % 3]
    lo, hi = P['regimes']['load_ratio_ranges'][regime]; rho = rng.uniform(lo, hi)
    n = {t: rng.randint(*T['counts'][t]) for t in ('L1', 'L2', 'L3')}
    ents, nid = [], 0; ids = {}
    for t in ('L1', 'L2', 'L3'):
        ids[t] = []
        for _ in range(n[t]):
            ents.append(dict(id=nid, type=t, IPT=round(rng.uniform(*T['ipt_ranges_per_node'][t]), 3), RAM=rng.choice(T['ram_choices_mb'][t])))
            ids[t].append(nid); nid += 1
    cloud = nid; ents.append(dict(id=cloud, type='CLOUD', IPT=T['cloud']['IPT'], RAM=T['cloud']['RAM']))
    fog_bw, fog_pr = mbps(T['links']['fog']['BW_mbps']), T['links']['fog']['PR_ms']
    parent = {v: rng.choice(ids['L2']) for v in ids['L1']}; parent.update({v: rng.choice(ids['L3']) for v in ids['L2']})
    links = [dict(s=v, d=parent[v], BW=fog_bw, PR=fog_pr) for v in ids['L1'] + ids['L2']]
    links += [dict(s=v, d=cloud, BW=mbps(T['links']['L3_cloud']['BW_mbps']), PR=T['links']['L3_cloud']['PR_ms']) for v in ids['L3']]
    ns = rng.randint(*S['count'])
    dist = rng.choice(['uniform', 'lognormal'])
    svc = []
    for i in range(ns):
        base = rng.uniform(2, 12) if dist == 'uniform' else min(30.0, max(1.0, math.exp(rng.gauss(math.log(6), 0.5))))
        svc.append(dict(src=rng.choice(ids['L1']), inst=rng.randint(*S['instructions_per_request']), ram=rng.choice(S['ram_choices_mb']), rate=base))
    frac = rng.choice(H['fraction_choices']); nh = max(1, round(frac * ns))
    selection = rng.choice(['random', 'clustered']); mult = rng.uniform(*H['rate_multiplier'])
    if selection == 'random':
        hot = set(rng.sample(range(ns), nh))
    else:
        order = ids['L2'][:]; rng.shuffle(order); hot = []
        for l2 in order:
            for i, s in enumerate(svc):
                if parent[s['src']] == l2 and len(hot) < nh: hot.append(i)
        rest = [i for i in range(ns) if i not in hot]; rng.shuffle(rest); hot = set(hot + rest[:nh - len(hot)])
    for i in hot: svc[i]['rate'] *= mult
    fog_ipt = sum(e['IPT'] for e in ents if e['type'] != 'CLOUD')
    demand = sum(s['inst'] * s['rate'] / 1000 for s in svc)
    scale = rho * fog_ipt / demand
    apps, sources = [], []
    for i, s in enumerate(svc):
        rate = s['rate'] * scale; m = f'{i}_0'
        apps.append({"id": i, "name": str(i), "deadline": S['deadline_ms'], "fps": rate, "hotspot": i in hot,
                     "module": [{"id": 0, "name": m, "type": "MODULE", "RAM": s['ram'], "instructions": s['inst'],
                                 "cpu_rate": s['inst'] * rate / 1000.0, "bytes": S['message_bytes']['request'],
                                 "output_bytes": S['message_bytes']['response'], "deadline": S['deadline_ms']},
                                {"id": 1000000 + i, "name": f"{m}_ACT", "type": "ACTUATOR", "RAM": 1, "IPT": 1, "instructions": 0,
                                 "bytes": 0, "output_bytes": 0, "deadline": S['deadline_ms'], "source_message": f"M.USER.APP.{m}"}],
                     "message": [{"id": 0, "name": f"M.USER.APP.{m}", "s": "None", "d": m, "instructions": s['inst'], "bytes": S['message_bytes']['request']},
                                 {"id": 1, "name": f"R.APP.{m}", "s": m, "d": f"{m}_ACT", "instructions": 0, "bytes": S['message_bytes']['response']}],
                     "transmission": [{"module": m, "message_in": f"M.USER.APP.{m}", "message_out": f"R.APP.{m}"}, {"module": f"{m}_ACT", "message_in": f"R.APP.{m}"}]})
        sources.append({"id_resource": s['src'], "app": str(i), "message": f"M.USER.APP.{m}", "period_ms": 1000.0 / rate, "start_ms": 0.0, "fps": rate})
    meta = dict(index=index, regime=regime, load_ratio=rho, counts=n, services=ns, hotspots=len(hot), hotspot_fraction=frac,
                hotspot_selection=selection, hotspot_multiplier=mult, base_rate_distribution=dist,
                fog_ipt_total=fog_ipt, fog_ram_total=sum(e['RAM'] for e in ents if e['type'] != 'CLOUD'),
                ram_demand_total=sum(s['ram'] for s in svc))
    return dict(topology={"entity": ents, "link": links}, applications=apps, users={"sources": sources}, meta=meta)
