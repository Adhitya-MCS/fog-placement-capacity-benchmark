"""Objective, constraint checks, baselines, and repair for the placement benchmark (YAFS unchanged).

CPU admission is a static reservation (cpu_rate, inst/ms), not a model of shared runtime CPU.
Model: bag of independent services; every service communicates with its requester (the camera's
L1 node) and returns a small response (request-response, Apat et al., 2024).
"""
from __future__ import annotations

import math
import random
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import networkx as nx
from config.units import physical_graph

# Weighted-sum tri-objective [Apat et al., 2024] Eq. 5 form: latency, hop count, headroom.
DEFAULT_ALPHA: float = 1.0 / 3.0   # latency
DEFAULT_BETA: float = 1.0 / 3.0    # hop count
DEFAULT_GAMMA: float = 1.0 / 3.0   # headroom (RAM/CPU margin)

CLOUD_PENALTY_BASE: float = 0.15   # adaptive cloud-fallback penalty scale (this work)


# Objective. 'lexicographic' (baseline): prioritas dipisahkan skala, sehingga tingkat yang lebih tinggi selalu menang:
#   1. jumlah layanan yang diperkirakan melewati deadline (estimasi tanpa antrean),
#   2. porsi laju request (request/detik) yang menuju cloud,
#   3. latensi ternormalisasi rata-rata,
#   4. ketimpangan pemakaian CPU antar-node fog (simpangan baku utilisasi; pemutus seri lemah).
# Cloud menjadi fallback ketika fog tidak dapat menyediakan lokasi yang memenuhi kapasitas dan deadline. Hard constraint
# kapasitas CPU/RAM fog ditegakkan oleh repair dan admission.
W_MISS, W_CLOUD, W_LATENCY, W_BALANCE = 1.0e6, 1.0e3, 1.0, 1.0e-3


@dataclass(frozen=True)
class PlacementProblem:
    services: List[str]
    service_to_app: Dict[int, str]
    service_source: Dict[int, int]          # requester node of each service
    service_ram: Dict[int, float]
    service_cpu: Dict[int, float]           # inst/ms reservation
    service_inst: Dict[int, float]
    service_input_bytes: Dict[int, float]
    service_output_bytes: Dict[int, float]
    service_deadline: Dict[int, float]      # seconds

    fog_nodes: List[int]
    candidate_nodes: List[int]
    cloud_id: int
    node_ram: Dict[int, float]
    node_ipt: Dict[int, float]              # inst/ms

    hop_dist: Dict[int, Dict[int, int]]
    path_bw_bytes_per_ms: Dict[int, Dict[int, float]]
    path_propagation_ms: Dict[int, Dict[int, float]]

    alpha: float = DEFAULT_ALPHA
    beta: float = DEFAULT_BETA
    gamma: float = DEFAULT_GAMMA

    # Actuators (module_name, app_id, source_node): response sinks fixed at the requester, not optimized.
    actuators: List[Tuple[str, str, int]] = field(default_factory=list)


@dataclass
class ServiceNormBounds:
    """Per-service min-max bounds over all candidate nodes."""
    lat_min: float; lat_max: float   # t_proc + t_comm, seconds
    hop_min: float; hop_max: float


def build_problem(
    topology, applications, users,
    alpha: float = DEFAULT_ALPHA, beta: float = DEFAULT_BETA, gamma: float = DEFAULT_GAMMA,
) -> PlacementProblem:
    if any(not math.isfinite(w) or w < 0 for w in (alpha, beta, gamma)) or alpha + beta + gamma <= 0:
        raise ValueError('Weights must be finite, nonnegative and sum to a positive value')
    total_weight = alpha + beta + gamma

    entities = {e["id"]: e for e in topology["entity"]}
    cloud_id = _find_cloud_id(entities)
    G = physical_graph(topology)

    fog_nodes = [n for n in G.nodes() if n != cloud_id]
    candidate_nodes = fog_nodes + [cloud_id]
    node_ram = {n: float(entities[n]["RAM"]) for n in candidate_nodes}
    node_ipt = {n: float(entities[n]["IPT"]) for n in candidate_nodes}

    services, service_to_app, service_source = [], {}, {}
    service_ram, service_cpu, service_inst = {}, {}, {}
    service_input_bytes, service_output_bytes, service_deadline = {}, {}, {}
    actuators: List[Tuple[str, str, int]] = []

    for app in applications:
        app_id = str(app["id"])
        request_message = {m["d"]: m["name"] for m in app["message"] if m["s"] == "None"}
        for mod in app["module"]:
            if mod["type"] == "ACTUATOR":
                actuators.append((mod["name"], app_id, _source_node(app_id, mod["source_message"], users)))
                continue
            idx = len(services)
            services.append(mod["name"])
            service_to_app[idx] = app_id
            service_source[idx] = _source_node(app_id, request_message[mod["name"]], users)
            service_ram[idx] = float(mod["RAM"])
            service_inst[idx] = float(mod["instructions"])
            # CPU reservation rate (inst/ms): cpu_rate if given, else instructions / deadline.
            service_cpu[idx] = float(mod["cpu_rate"]) if "cpu_rate" in mod else service_inst[idx] / float(mod["deadline"])
            service_input_bytes[idx] = float(mod["bytes"])
            service_output_bytes[idx] = float(mod["output_bytes"])
            service_deadline[idx] = float(mod["deadline"]) / 1000.0

    hop_dist = dict(nx.all_pairs_shortest_path_length(G))
    path_bw, path_pr = {}, {}
    for u in G:
        path_bw[u], path_pr[u] = {}, {}
        for v in G:
            path = nx.shortest_path(G, source=u, target=v)
            links = [G[a][b] for a, b in zip(path, path[1:])]
            inverse_bw = sum(1.0 / e['BW'] for e in links)
            path_bw[u][v] = 1.0 / inverse_bw if inverse_bw else float('inf')
            path_pr[u][v] = sum(e['PR'] for e in links)

    return PlacementProblem(
        services=services, service_to_app=service_to_app, service_source=service_source,
        service_ram=service_ram, service_cpu=service_cpu, service_inst=service_inst,
        service_input_bytes=service_input_bytes, service_output_bytes=service_output_bytes,
        service_deadline=service_deadline, fog_nodes=fog_nodes, candidate_nodes=candidate_nodes,
        cloud_id=cloud_id, node_ram=node_ram, node_ipt=node_ipt, hop_dist=hop_dist,
        path_bw_bytes_per_ms=path_bw, path_propagation_ms=path_pr,
        alpha=alpha / total_weight, beta=beta / total_weight, gamma=gamma / total_weight,
        actuators=actuators,
    )


def precompute_normalization_bounds(prob: PlacementProblem) -> List[ServiceNormBounds]:
    bounds = []
    for i in range(len(prob.services)):
        lat_vals, hop_vals = [], []
        for j in prob.candidate_nodes:
            t_proc, t_comm = _calc_times(i, j, prob)
            lat_vals.append(t_proc + t_comm)
            hop_vals.append(float(_get_hops(i, j, prob)))
        bounds.append(ServiceNormBounds(lat_min=min(lat_vals), lat_max=max(lat_vals),
                                        hop_min=min(hop_vals), hop_max=max(hop_vals)))
    return bounds


def _calc_times(i: int, node: int, prob: PlacementProblem) -> Tuple[float, float]:
    """Processing and communication time (seconds): per-hop store-and-forward transmission
    of request and response, plus round-trip propagation, between the requester and `node`."""
    t_proc_ms = prob.service_inst[i] / max(prob.node_ipt[node], 1e-9)
    src = prob.service_source[i]
    t_comm_ms = (prob.service_input_bytes[i] / prob.path_bw_bytes_per_ms[src][node]
                 + prob.service_output_bytes[i] / prob.path_bw_bytes_per_ms[node][src])
    t_comm_ms += prob.path_propagation_ms[src][node] + prob.path_propagation_ms[node][src]
    return t_proc_ms / 1000.0, t_comm_ms / 1000.0


def _get_hops(i: int, node: int, prob: PlacementProblem) -> int:
    return prob.hop_dist[prob.service_source[i]][node]




def _minmax(val: float, lo: float, hi: float) -> float:
    if hi - lo < 1e-12: return 0.0
    return min(1.0, max(0.0, (val - lo) / (hi - lo)))


def _request_rate(i: int, prob: PlacementProblem) -> float:
    """Request per detik layanan i (reservasi CPU inst/ms = instruksi x fps / 1000)."""
    return prob.service_cpu[i] * 1000.0 / prob.service_inst[i] if prob.service_inst[i] > 0 else 0.0


def objective_components(chrom: List[int], prob: PlacementProblem, bounds: List[ServiceNormBounds]) -> Dict[str, float]:
    """Komponen objective leksikografis (untuk objective dan log hasil)."""
    count = len(chrom)
    rates = [_request_rate(i, prob) for i in range(count)]
    total = sum(rates) or 1.0
    miss, cloud_rate, latency = 0, 0.0, 0.0
    cpu_load = {node: 0.0 for node in prob.fog_nodes}
    for i, node in enumerate(chrom):
        t = sum(_calc_times(i, node, prob))
        deadline = prob.service_deadline[i]
        miss += int(deadline > 0 and t > deadline)
        if node == prob.cloud_id:
            cloud_rate += rates[i]
        else:
            cpu_load[node] += prob.service_cpu[i]
        latency += _minmax(t, bounds[i].lat_min, bounds[i].lat_max)
    utils = [cpu_load[node] / prob.node_ipt[node] for node in prob.fog_nodes if prob.node_ipt[node] > 0]
    mean = sum(utils) / len(utils) if utils else 0.0
    imbalance = math.sqrt(sum((u - mean) ** 2 for u in utils) / len(utils)) if utils else 0.0
    return dict(predicted_deadline_misses=miss, cloud_rate_share=cloud_rate / total,
                mean_normalised_latency=latency / count if count else 0.0, fog_cpu_imbalance=imbalance)


def _lexicographic_cost(chrom: List[int], prob: PlacementProblem, bounds: List[ServiceNormBounds]) -> float:
    c = objective_components(chrom, prob, bounds)
    return (W_MISS * c['predicted_deadline_misses'] + W_CLOUD * c['cloud_rate_share']
            + W_LATENCY * c['mean_normalised_latency'] + W_BALANCE * c['fog_cpu_imbalance'])


def _compute_total_cost(chrom: List[int], prob: PlacementProblem, bounds: List[ServiceNormBounds],
                        *, penalise_invalid: bool = True) -> float:
    """Lexicographic cost (see the objective comment above)."""
    return _lexicographic_cost(chrom, prob, bounds)


def evaluate_ram_valid(chrom: List[int], prob: PlacementProblem) -> bool:
    node_load: Dict[int, float] = {}
    for i, node in enumerate(chrom):
        if node != prob.cloud_id:
            node_load[node] = node_load.get(node, 0.0) + prob.service_ram[i]
    return all(load <= prob.node_ram[n] for n, load in node_load.items())


def evaluate_cpu_valid(chrom: List[int], prob: PlacementProblem) -> bool:
    node_load: Dict[int, float] = {}
    for i, node in enumerate(chrom):
        if node != prob.cloud_id:
            node_load[node] = node_load.get(node, 0.0) + prob.service_cpu[i]
    return all(load <= prob.node_ipt[n] for n, load in node_load.items())


# ---------------------------------------------------------------------------
# Chromosome helpers
# ---------------------------------------------------------------------------
def service_order(prob: PlacementProblem, mode: str = 'manifest', seed=None) -> List[int]:
    """Urutan pemrosesan layanan oleh heuristik konstruktif. Hanya urutan yang berubah; identitas, koneksi, dan beban layanan tetap.
    manifest = indeks layanan (urutan kamera di manifest, bawaan baseline); desc_cpu = cpu_rate terbesar dahulu (pada DET identik
    setara FPS terbesar), nilai sama diurutkan menurut indeks manifest; random = permutasi acak dengan seed."""
    order = list(range(len(prob.services)))
    if mode == 'manifest':
        return order
    if mode == 'desc_cpu':
        return sorted(order, key=lambda i: (-prob.service_cpu[i], i))
    if mode == 'random':
        random.Random(seed).shuffle(order)
        return order
    raise ValueError(f'Urutan layanan tidak dikenal: {mode}')


def _feasible_first_chrom(prob: PlacementProblem, order, key, services=None) -> List[int]:
    """Service by service (in `services`, default manifest order): among fog nodes (in `order`) with enough residual RAM and CPU,
    the one with the smallest (key(i, node), node); the cloud when none fits."""
    if not prob.services or not prob.fog_nodes: return []
    left_ram = {n: prob.node_ram[n] for n in prob.fog_nodes}
    left_cpu = {n: prob.node_ipt[n] for n in prob.fog_nodes}
    chrom: List[int] = [prob.cloud_id] * len(prob.services)
    for i in (range(len(prob.services)) if services is None else services):
        fits = [n for n in order if left_ram[n] >= prob.service_ram[i] and left_cpu[n] >= prob.service_cpu[i]]
        chosen = min(fits, key=lambda n: (key(i, n), n)) if fits else prob.cloud_id
        if fits:
            left_ram[chosen] -= prob.service_ram[i]
            left_cpu[chosen] -= prob.service_cpu[i]
        chrom[i] = chosen
    return chrom


def greedy_seed_chrom(prob: PlacementProblem, services=None) -> List[int]:
    """Capacity baseline / seed: first fog node by descending IPT that fits [Pakpahan et al., 2025]."""
    ranked = sorted(prob.fog_nodes, key=lambda n: prob.node_ipt[n], reverse=True)
    rank = {n: r for r, n in enumerate(ranked)}
    return _feasible_first_chrom(prob, ranked, lambda i, n: rank[n], services)


def nearest_feasible_chrom(prob: PlacementProblem) -> List[int]:
    """Baseline: fewest hops from the service's source, ties by estimated latency."""
    return _feasible_first_chrom(prob, prob.fog_nodes, lambda i, n: (_get_hops(i, n, prob), sum(_calc_times(i, n, prob))))


def min_latency_chrom(prob: PlacementProblem, services=None) -> List[int]:
    """Baseline: lowest estimated latency (t_proc + t_comm), ties by hops."""
    return _feasible_first_chrom(prob, prob.fog_nodes, lambda i, n: (sum(_calc_times(i, n, prob)), _get_hops(i, n, prob)), services)


def random_chrom(prob: PlacementProblem) -> List[int]:
    if not prob.services or not prob.candidate_nodes: return []
    return [random.choice(prob.candidate_nodes) for _ in range(len(prob.services))]

def repair_chromosome(
    chrom: List[int],
    prob: PlacementProblem,
    bounds: Optional[List[ServiceNormBounds]] = None,
) -> List[int]:
    """Sequential capacity repair with a marginal cost estimate.

    Feasible existing genes stay in place. Overflow candidates are ranked using
    the lexicographic terms (predicted deadline miss, cloud request-rate share,
    normalized latency). This remains a local repair, not a global solve.
    """
    if not chrom:
        return chrom
    loads_ram = {n: 0.0 for n in prob.candidate_nodes}
    loads_cpu = {n: 0.0 for n in prob.candidate_nodes}
    repaired = []

    total_rate = sum(_request_rate(j, prob) for j in range(len(chrom))) or 1.0

    def score(i, node):
        latency = sum(_calc_times(i, node, prob))
        dl = prob.service_deadline[i]
        lat_cost = _minmax(latency, bounds[i].lat_min, bounds[i].lat_max) / len(chrom) if bounds else latency
        return (W_MISS * int(dl > 0 and latency > dl)
                + (W_CLOUD * _request_rate(i, prob) / total_rate if node == prob.cloud_id else 0.0)
                + W_LATENCY * lat_cost)

    for i, original in enumerate(chrom):
        def fits(n):
            return n==prob.cloud_id or (loads_ram[n]+prob.service_ram[i]<=prob.node_ram[n] and loads_cpu[n]+prob.service_cpu[i]<=prob.node_ipt[n])
        if original in prob.candidate_nodes and fits(original):
            chosen=original
        else:
            feasible=[n for n in prob.candidate_nodes if fits(n)]
            chosen=min(feasible,key=lambda n:(score(i,n),n))
        repaired.append(chosen)
        loads_ram[chosen]+=prob.service_ram[i]
        loads_cpu[chosen]+=prob.service_cpu[i]
    tracker = _active_budget.get()
    if tracker is not None:
        tracker.repair_calls += 1
        tracker.repaired_genes += sum(a!=b for a,b in zip(chrom,repaired))
    return repaired


def to_allocation(chrom: List[int], prob: PlacementProblem):
    alloc = [{"module_name": prob.services[i], "app": str(prob.service_to_app[i]),
              "id_resource": chrom[i]} for i in range(len(prob.services))]
    # Actuators (B-full): fixed at the requester (source gateway), not optimized.
    for act_name, app_id, src_node in prob.actuators:
        alloc.append({"module_name": act_name, "app": str(app_id), "id_resource": src_node})
    return alloc


def _find_cloud_id(entities) -> int:
    clouds = [eid for eid, e in entities.items() if e["type"] == "CLOUD"]
    if len(clouds) != 1:
        raise ValueError(f'Topology must have exactly one CLOUD node, found {len(clouds)}')
    return clouds[0]


def _source_node(app_id: str, message_name: str, users) -> int:
    for src in users["sources"]:
        if src["app"] == app_id and src["message"] == message_name:
            return src["id_resource"]
    raise ValueError(f'No user source for app {app_id}, message {message_name}')


def cloud_coefficient(prob, fog_ram_demand, fog_cpu_demand):
    ram_cap=sum(prob.node_ram[n] for n in prob.fog_nodes)
    cpu_cap=sum(prob.node_ipt[n] for n in prob.fog_nodes)
    if not ram_cap and not cpu_cap: return CLOUD_PENALTY_BASE
    pressure=max(fog_ram_demand/ram_cap if ram_cap else 0.0, fog_cpu_demand/cpu_cap if cpu_cap else 0.0)
    return CLOUD_PENALTY_BASE*max(0.1,1.0-pressure)

def cloud_pressure_report(chrom, prob):
    """Fog pressure and cloud coefficient of a final placement (for result logs)."""
    fog = [i for i, n in enumerate(chrom) if n != prob.cloud_id]
    ram = sum(prob.service_ram[i] for i in fog)
    cpu = sum(prob.service_cpu[i] for i in fog)
    ram_cap = sum(prob.node_ram[n] for n in prob.fog_nodes)
    cpu_cap = sum(prob.node_ipt[n] for n in prob.fog_nodes)
    return dict(cloud_mode='adaptive', cloud_coefficient=cloud_coefficient(prob, ram, cpu),
                ram_pressure=ram / ram_cap if ram_cap else None, cpu_pressure=cpu / cpu_cap if cpu_cap else None,
                fog_ram_reserved=ram, fog_ram_capacity=ram_cap, fog_cpu_reserved=cpu, fog_cpu_capacity=cpu_cap,
                services=len(chrom), cloud_services=len(chrom) - len(fog))


_active_budget = ContextVar('fitness_budget', default=None)


class BudgetExhausted(Exception):
    pass


class EvaluationBudget:
    """Counts actual objective calls; preserves the best completed evaluation."""
    def __init__(self, limit):
        if limit <= 0:
            raise ValueError('Budget must be positive')
        self.limit=limit
        self.evaluations=0
        self.best_cost=float('inf')
        self.best_chrom=None
        self.problem=None
        self.history=[]
        self.repair_calls=0
        self.repaired_genes=0

    def __enter__(self):
        self.token=_active_budget.set(self)
        return self

    def __exit__(self,*args):
        _active_budget.reset(self.token)


def compute_total_cost(chrom, prob, bounds, *, penalise_invalid=True):
    tracker=_active_budget.get()
    if tracker is not None and tracker.evaluations>=tracker.limit:
        raise BudgetExhausted()
    value=_compute_total_cost(chrom,prob,bounds,penalise_invalid=penalise_invalid)
    if tracker is not None:
        tracker.evaluations+=1
        if value<tracker.best_cost:
            tracker.best_cost=value
            tracker.best_chrom=list(chrom)
            tracker.problem=prob
        tracker.history.append((tracker.evaluations,tracker.best_cost))
    return value
