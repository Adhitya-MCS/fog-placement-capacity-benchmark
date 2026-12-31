"""Placement evaluation budgets and reproducible diagnostics; no YAFS changes."""
import math
import time
from placements.metaheuristic import GAPlacement,PSOPlacement,RandomPlacement
from placements.metaheuristic import _common as common

STRATEGIES=dict(GA=GAPlacement,PSO=PSOPlacement,Random=RandomPlacement)


BASELINES=dict(Greedy=common.greedy_seed_chrom,Nearest=common.nearest_feasible_chrom,MinLatency=common.min_latency_chrom)
# Diagnostik urutan layanan (di luar baseline): heuristik yang sama, hanya urutan pemrosesan layanan yang berbeda.
ORDERED=dict(GreedyDesc=('Greedy','desc_cpu'),GreedyRand=('Greedy','random'),MinLatencyDesc=('MinLatency','desc_cpu'),MinLatencyRand=('MinLatency','random'))
_ORDERED_BUILDERS=dict(Greedy=common.greedy_seed_chrom,MinLatency=common.min_latency_chrom)
CONSTRUCTIVE={*BASELINES,*ORDERED}


def optimize(name,topology,apps,users,seed,budget=3000):
    """Lexicographic objective (config/protocol.py); constructive methods use one evaluation, search methods the budget."""
    if budget<1:raise ValueError('Invalid search configuration')
    weights=(1/3,1/3,1/3)   # build_problem signature; not used by the lexicographic objective
    started=time.perf_counter()
    with common.EvaluationBudget(1 if name in CONSTRUCTIVE else budget) as tracker:
        if name in CONSTRUCTIVE:
            prob=common.build_problem(topology,apps,users,*weights)
            bounds=common.precompute_normalization_bounds(prob)
            if name in ORDERED:
                base,mode=ORDERED[name]
                chrom=_ORDERED_BUILDERS[base](prob,common.service_order(prob,mode,seed))
            else:chrom=BASELINES[name](prob)
            common.compute_total_cost(chrom,prob,bounds)
        else:
            kwargs=dict(seed=seed,alpha=weights[0],beta=weights[1],gamma=weights[2])
            if name=='Random':kwargs.update(iterations=budget)
            else:
                kwargs['pop_size']=min(30,budget)
                kwargs['generations' if name=='GA' else 'iterations']=max(1,math.ceil((budget-kwargs['pop_size'])/kwargs['pop_size']))
            try:STRATEGIES[name](**kwargs).generate_allocation(topology,apps,users)
            except common.BudgetExhausted:pass
    if tracker.best_chrom is None:raise RuntimeError('No evaluated solution')
    if not (common.evaluate_ram_valid(tracker.best_chrom,tracker.problem) and common.evaluate_cpu_valid(tracker.best_chrom,tracker.problem)):
        raise RuntimeError('Placement violates static admission constraints')
    cloud_report=common.cloud_pressure_report(tracker.best_chrom,tracker.problem)
    components=common.objective_components(tracker.best_chrom,tracker.problem,common.precompute_normalization_bounds(tracker.problem))
    return common.to_allocation(tracker.best_chrom,tracker.problem),dict(
        execution_time_sec=time.perf_counter()-started,fitness_evaluations=tracker.evaluations,
        evaluation_limit=tracker.limit,best_fitness=tracker.best_cost,history=tracker.history,
        repair_calls=tracker.repair_calls,repaired_genes=tracker.repaired_genes,
        initialization='mixed',objective='lexicographic',objective_components=components,
        cloud_pressure=cloud_report,
        capacity_model='static cpu_rate reservation (instructions/deadline if absent); no shared CPU claim',
        variant='project-specific discrete adaptation' if name=='PSO' else name)
