# Fog placement experiments

Executable scenarios and plotting code for *Evaluating Fog Service Placement against Capacity Bounds for Vehicle Detection under Concentrated Demand*.

This repository contains the simulation inputs, YAFS implementation, placement algorithms, reference solver and analysis code. All placements, traces, tables and plots are generated locally. No previous run, video dataset or pretrained weights are required.

## Quick start

Use Python 3.10–3.13 and run the following in the repository root. On Windows, activate the virtual environment with `.venv\Scripts\activate`.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 run.py smoke
```

The smoke test uses one H1 schedule at concentration factor 1.5 and the six main algorithms. Check `smoke/apps_1.0/run_1/` for its generated scenario and per-method placements and metrics. This check is separate from the study runs.

## Generate Figures 1 and 2

```sh
python3 run.py figures
```

This runs the concentration and ordering series with ten schedules per condition. Allow time and storage for 1,560 YAFS simulations. To redraw both figures from completed local placements without rerunning the simulations, use `python3 run.py plot`.

| Output under `results/figures/` | Interpretation |
| --- | --- |
| `figure1.png` and `fig1_data.csv` | Mean number of cloud-hosted hotspots at each location and concentration, alongside the minimum computed from the scenario |
| `figure2.png` and `fig2_data.csv` | Mean excess above that minimum for each service order, with equal weight for H1, H2 and H3 |

The [plotting code](analysis/figures.py) reads the generated scenario and placement JSON files. It checks the expected schedules, placement admission and hotspot counts before drawing the curves. The four tested concentrations are displayed as equally spaced categories, as in the article. Each marker represents a tested condition. Identical values can overlap. The uniform control has no designated hotspots and is omitted from both plots.

## Other experiments

| Command | Scope | Output under `results/` |
| --- | --- | --- |
| `python3 run.py baseline` | Nominal 40-camera reference, six methods and ten schedules | `baseline_v2/` |
| `python3 run.py figures` | Uniform control and 12 concentration–location combinations, followed by the service-order comparison | `concentration_location_v2/`, `ordering_diagnostic_v2/`, `figures/` |
| `python3 run.py validation` | Unequal hotspot rates, joint capacity sensitivity and separate analytical threshold sweeps | `validation_v2/` |
| `python3 run.py independent` | 300 generated placement instances, 12 method or budget settings and a two-stage MILP, without YAFS | `independent_validation_iv1/`, including Tables 5–7 and S14c |
| `python3 run.py diagnostics` | Supplementary engine checks, CPU replay, repair ablation, candidate selection and paired bootstrap. Requires the four preceding series. | `diagnostics/` |
| `python3 run.py all` | Complete workflow, including diagnostics | All of the above |

The full workflow produces 6,060 primary and validation simulations plus 60 separate baseline runs. Reserve at least 25 GB of free space. The original camera study used Python 3.10.12 and the independent study used Python 3.13. Computation time, floating-point ties and solver timeouts can vary by machine. Check the certification fields before interpreting any conditional optimum.

The runner skips completed simulation conditions with matching arguments. It stops at an incomplete condition to protect partial runs. Move the affected output directory before retrying. Use a fresh workspace when changing the code or study parameters. Move an existing `results/diagnostics/` directory before repeating the supplementary checks. Local outputs and caches are ignored by Git.

## Experimental design

- [Camera input](data/cameras_CITYFLOW_EST.csv) represents 40 cameras at ten estimated intersections in four synthetic zones. The camera count follows CityFlow. The topology and assignments form a designed scenario. No detection accuracy is evaluated.
- [Baseline](config/baseline_lock.json) uses 23 L1 devices, 17 L2 devices, one L3 device and one cloud destination. The [device profile](config/topology_params.py) uses CPU-only estimates informed by 7-Zip ratings. The [DET profile](config/app_params.py) specifies one service per camera. A frame represents one request.
- [Workload profiles](config/load_profiles.py) keep demand at 400 requests/s and the deadline at 200 ms. Each of 12 hotspot cameras sends 10k requests/s. Each of the remaining 28 sends (400 − 120k)/28. The [runner](run.py) uses seed 101 and ten runs per camera condition. The confirmation settings in the historical lock are unused.
- [Placement algorithms](runner/search.py) include Greedy, Nearest, MinLatency, GA, PSO and repaired random search. Descending and seeded random orders change service order while preserving node selection. Search uses a [finite weighted score](placements/metaheuristic/_common.py).
- The [homogeneous reference](analysis/capacity_bound.py) counts identical hotspots that fit under fog CPU and RAM limits. The [exact solver](analysis/exact_placement.py) first minimizes the number of hotspots in the cloud and then fixes this count while minimizing the total cloud request rate. A rate gap is comparable only for a verified second stage and a placement attaining the first-stage minimum.
- The [independent protocol](validation_independent/protocol.json) defines the generated topologies, service requirements, seeds, budgets and time limits. Its input lock and the baseline lock remain part of the experiment.

## Attribution

See [citation metadata](CITATION.cff). AI tools assisted with development and preparation of these materials. The bundled [YAFS revision](https://github.com/acsicuib/YAFS/tree/09777042bf50c38a1c3edaa2cbf32ab63c4d6824) retains its [MIT notice](licenses/YAFS_LICENSE.txt). The local application loader registers terminal services. The simulation core is unchanged. The YAFS license applies to the bundled simulator. No additional license has been assigned to the research code and data.
