"""
Topologi hierarkis smart city dari manifest kamera (OpenFog RA Sec. 7.1).

  kamera (source di L1) -> L1 -> L2 -> L3 -> CLOUD. Pohon murni: tidak ada link L1-L1 maupun L2-L2.

Ukuran topologi (sizing="rule", bawaan; parameter di config/topology_params.py):
  - L1: kamera satu persimpangan dikelompokkan, paling banyak C_ATTACH kamera per L1 (urut cam_id).
    C_ATTACH adalah batas pengelompokan desain (keputusan deployment), bukan batas port atau kapasitas detektor:
    detektor sebuah kamera boleh ditempatkan di tier lain.
  - q_t = lantai(RHO_MAX x IPT_t / cpu_rate nominal): jumlah aliran DET yang boleh dipesan pada satu node tier t.
    RHO_MAX adalah target pemanfaatan saat perencanaan (sizing); admission penempatan tetap sampai 100% IPT.
  - L2 per zona: N = max(1, ceil(sisa_aliran / q2)), sisa_aliran = jumlah kamera zona yang tidak muat di L1-nya
    (kamera - q1 per L1). Setiap L1 punya satu L2 induk di zonanya; L1 dibagi ke L2 secara seimbang menurut sisa
    alirannya, dan jumlah anak yang paling sedikit bila sama. Kapasitas L3 TIDAK dihitung dalam sizing (L3 tetap boleh
    dipakai penempatan).
  - L3: satu. CLOUD: satu. Zona di manifest dipakai apa adanya (kelompok administratif/sintetis, bukan klaster lokasi).
  - Beban nominal untuk sizing = FPS_BASE (x1); topologi dibekukan untuk semua level beban.

sizing="manifest": cara lama (L1 dari kolom l1_group atau per persimpangan, satu L2 per zona).
PR L3-cloud dapat diganti lewat cloud_pr_ms (skenario sensitivitas). BW dalam bytes/ms; loader runner membaginya
dengan 1e6 untuk YAFS.
"""
import csv
import math
from collections import OrderedDict
from pathlib import Path

from config import app_params, topology_params as topo_cfg, users_params

REQUIRED_COLUMNS = ["cam_id", "intersection_id", "zone_id", "lat", "lon"]


def load_cameras(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in REQUIRED_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing column(s) {missing}")
        cams = [dict(row, lat=float(row["lat"]), lon=float(row["lon"])) for row in reader]
    if len({c["cam_id"] for c in cams}) != len(cams):
        raise ValueError(f"{path}: duplicate cam_id")
    return sorted(cams, key=lambda c: c["cam_id"])


def nominal_stream_rate():
    """Reservasi CPU satu aliran DET pada beban nominal (inst/ms) = instruksi x fps / 1000, sama dengan cpu_rate aplikasi."""
    return app_params.layer_modules(1)[0]["instructions"] * users_params.FPS_BASE / 1000.0


def stream_slots(tier, rho_max=None):
    """Jumlah aliran DET nominal yang muat pada satu node `tier`: lantai(rho_max x IPT / cpu_rate)."""
    rho = topo_cfg.RHO_MAX if rho_max is None else rho_max
    return math.floor(rho * topo_cfg.NODE_CLASSES[tier]["IPT"] / nominal_stream_rate() + 1e-9)


def _node(node_id, tier):
    cls = topo_cfg.NODE_CLASSES[tier]
    return {"id": node_id, "IPT": cls["IPT"], "RAM": cls["RAM"], "type": tier, "hw": cls["hw"]}


def _link(s, d, cls_key, pr=None):
    lc = topo_cfg.LINK_CLASSES[cls_key]
    return {"s": s, "d": d, "PR": lc["PR"] if pr is None else pr, "BW": lc["BW"], "class": cls_key}


def _rule_groups(cameras, c_attach):
    """Kelompok L1: (zona, kunci, kamera), kamera satu persimpangan dipecah per c_attach; urut zona, persimpangan."""
    by_inter = OrderedDict()
    for cam in sorted(cameras, key=lambda c: (c["zone_id"], c["intersection_id"], c["cam_id"])):
        by_inter.setdefault((cam["zone_id"], cam["intersection_id"]), []).append(cam)
    groups = []
    for (zone, inter), cams in by_inter.items():
        for k in range(0, len(cams), c_attach):
            groups.append((zone, f"{inter}-{k // c_attach}", cams[k:k + c_attach]))
    return groups


def _manifest_groups(cameras, max_cameras_per_l1):
    """Cara lama: kolom l1_group bila ada, jika tidak per persimpangan; dipecah hanya bila max_cameras_per_l1 diberikan."""
    group_key = "l1_group" if all("l1_group" in c for c in cameras) else "intersection_id"
    by_key = OrderedDict()
    for cam in sorted(cameras, key=lambda c: (c["zone_id"], c[group_key], c["cam_id"])):
        by_key.setdefault(cam[group_key], []).append(cam)
    groups = []
    for key, cams in by_key.items():
        step = max_cameras_per_l1 or len(cams)
        for k in range(0, len(cams), step):
            groups.append((cams[k]["zone_id"], f"{key}-{k // step}", cams[k:k + step]))
    return groups


def _rule_l2_assignment(groups, rho_max):
    """Per zona: jumlah L2 dan induk tiap L1 (L1 dibagi seimbang menurut sisa aliran). Kembalian: (induk, jumlah_L2)."""
    q1, q2 = stream_slots("L1", rho_max), stream_slots("L2", rho_max)
    if q2 < 1:
        raise ValueError(f"L2 tidak sanggup menampung satu aliran DET pada rho_max={rho_max}; sizing tidak dapat dihitung")
    by_zone = OrderedDict()
    for idx, (zone, _, _) in enumerate(groups):
        by_zone.setdefault(zone, []).append(idx)
    parent, n_l2 = {}, OrderedDict()
    for zone, idxs in by_zone.items():
        overflow = {i: max(0, len(groups[i][2]) - q1) for i in idxs}
        n = max(1, math.ceil(sum(overflow.values()) / q2))   # minimal satu L2 agar setiap L1 punya induk
        load, kids = [0] * n, [0] * n
        for i in sorted(idxs, key=lambda i: (-overflow[i], i)):
            b = min(range(n), key=lambda j: (load[j], kids[j], j))   # sisa aliran seimbang; seri: jumlah anak paling sedikit
            parent[i] = (zone, b)
            load[b] += overflow[i]
            kids[b] += 1
        n_l2[zone] = n
    return parent, n_l2


def generate_hierarchical_topology(cameras, cloud_pr_ms=None, max_cameras_per_l1=None, sizing="rule",
                                   rho_max=None, c_attach=None):
    """Return (topology_json, camera_id -> L1 node id). Lihat docstring modul untuk aturan sizing."""
    if sizing not in ("rule", "manifest"):
        raise ValueError("sizing must be 'rule' or 'manifest'")
    rho = topo_cfg.RHO_MAX if rho_max is None else rho_max
    if not rho > 0:
        raise ValueError("rho_max must be positive")

    if sizing == "rule":
        attach = next(v for v in (c_attach, max_cameras_per_l1, topo_cfg.C_ATTACH) if v is not None)
        if type(attach) is not int or attach < 1:
            raise ValueError("c_attach must be a positive integer")
        groups = _rule_groups(cameras, attach)
        parent, n_l2 = _rule_l2_assignment(groups, rho)
    else:
        groups = _manifest_groups(cameras, max_cameras_per_l1)
        zones = sorted({zone for zone, _, _ in groups})
        n_l2 = OrderedDict((z, 1) for z in zones)
        parent = {i: (zone, 0) for i, (zone, _, _) in enumerate(groups)}

    topology = {"entity": [], "link": []}
    camera_to_l1 = {}
    slots = {t: stream_slots(t, rho) for t in ("L1", "L2", "L3")}

    for node_id, (zone, key, cams) in enumerate(groups):
        node = _node(node_id, "L1")
        node.update(zone=zone, cameras=[c["cam_id"] for c in cams], group=key, slots=slots["L1"])
        topology["entity"].append(node)
        camera_to_l1.update({c["cam_id"]: node_id for c in cams})

    next_id = len(groups)
    l2_id = {}
    for zone, n in n_l2.items():
        for b in range(n):
            node = _node(next_id, "L2")
            node.update(zone=zone, cluster=b, slots=slots["L2"])
            topology["entity"].append(node)
            l2_id[(zone, b)] = next_id
            next_id += 1

    l3_id, cloud_id = next_id, next_id + 1
    l3 = _node(l3_id, "L3")
    l3["slots"] = slots["L3"]
    topology["entity"].append(l3)
    topology["entity"].append(dict(topo_cfg.CLOUD_ATTRS, id=cloud_id))

    for i in range(len(groups)):
        topology["link"].append(_link(i, l2_id[parent[i]], "L1-L2"))
    topology["link"].extend(_link(l2, l3_id, "L2-L3") for l2 in l2_id.values())
    topology["link"].append(_link(l3_id, cloud_id, "L3-CLOUD", cloud_pr_ms))

    return topology, camera_to_l1


if __name__ == "__main__":
    import json
    import sys
    topo, mapping = generate_hierarchical_topology(load_cameras(Path(sys.argv[1])))
    counts = {}
    for e in topo["entity"]:
        counts[e["type"]] = counts.get(e["type"], 0) + 1
    print("nodes:", counts, "| links:", len(topo["link"]), "| cameras:", len(mapping))
    per_zone = {}
    for e in topo["entity"]:
        if e["type"] == "L2":
            per_zone[e["zone"]] = per_zone.get(e["zone"], 0) + 1
    print("L2 per zona:", per_zone)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(topo, indent=2))


def scale_ipt(topology, factor, tiers=('L2', 'L3', 'CLOUD')):
    """Salinan topologi dengan IPT tier terpilih dikali `factor` (dibulatkan ke bilangan bulat). Jumlah node, link, dan RAM tetap.
    Untuk sensitivitas kapasitas IPT turunan MIPS (L2, L3, cloud); IPT L1 (Raspberry Pi 5, waktu DET CPU terukur di literatur) tidak disentuh."""
    import copy
    if not factor > 0:
        raise ValueError('Faktor skala IPT harus positif')
    scaled = copy.deepcopy(topology)
    for e in scaled['entity']:
        if e['type'] in tiers:
            e['IPT'] = int(round(e['IPT'] * factor))
    return scaled
