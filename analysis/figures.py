"""Draw the two manuscript figures using the local placements and scenario files."""
import argparse
import json
from analysis.capacity_bound import hotspot_slot_bound
from config import load_profiles as profiles, protocol
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

K = list(profiles.CONCENTRATION_FACTORS)
X = np.arange(len(K))  # Equally spaced tested conditions, as printed in the paper.
STYLE = {
    "Greedy": ("#D55E00", "o"), "Nearest": ("#0072B2", "s"),
    "MinLatency": ("#CC79A7", "^"), "GA": ("#009E73", "D"),
    "PSO": ("#E69F00", "v"), "Random": ("#555555", "x"),
}
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11,
                     "legend.fontsize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "DejaVu Sans"})


def format_axis(axis, title):
    axis.set_title(title)
    axis.set_xticks(X, [str(k) for k in K])
    axis.tick_params(axis="both", labelsize=10.5)
    axis.set_xlabel("Concentration factor k", labelpad=6)
    axis.grid(axis="y", alpha=0.3)
    axis.set_axisbelow(True)


def fig1(data, out):
    subset = data[data.pkg == "concentration_location_v2"]
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(8.89, 3.58), sharey=True)
    fig.subplots_adjust(left=.075, right=.974, top=.88, bottom=.352, wspace=.115)
    for axis, location in zip(axes, profiles.HOTSPOT_LOCATIONS):
        local = subset[subset.cond.str.startswith(location)]
        minimum = local.groupby("k").opt.first().reindex(K)
        for method, (color, marker) in STYLE.items():
            values = local[local.alg == method].groupby("k").hot_cloud.mean().reindex(K)
            axis.plot(X, values, marker=marker, color=color, label=method, lw=1.4)
            rows.extend(dict(location=location, k=k, algorithm=method, mean_hot_cloud=value,
                             minimum=minimum[k]) for k, value in values.items())
        axis.plot(X, minimum, "k--", lw=2, label="Capacity minimum")
        format_axis(axis, location)
    axes[0].set_ylabel("Hotspots placed in cloud (mean)")
    axes[0].set_ylim(-.35, profiles.HOTSPOT_CAMERAS + .5)
    axes[0].set_yticks(np.arange(0, profiles.HOTSPOT_CAMERAS + 1, 2.5))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, borderaxespad=.12, handlelength=2.1, columnspacing=1.8)
    fig.savefig(out / "figure1.png", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "fig1_data.csv", index=False)


def fig2(data, out):
    subset = data[data.pkg == "ordering_diagnostic_v2"].copy()
    subset["gap"] = subset.hot_cloud - subset.opt
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.9, 3.3), sharey=True)
    fig.subplots_adjust(left=.10, right=.975, top=.87, bottom=.21, wspace=.075)
    orders = [("", "Manifest", "#D55E00", "o"), ("Desc", "Descending demand", "#0072B2", "s"),
              ("Rand", "Seeded random", "#CC79A7", "^")]
    for axis, base in zip(axes, ["Greedy", "MinLatency"]):
        for suffix, label, color, marker in orders:
            sample = subset[subset.alg == base + suffix]
            # Give each location the same weight after averaging its matched runs.
            values = sample.groupby(["k", "cond"]).gap.mean().groupby("k").mean().reindex(K)
            axis.plot(X, values, marker=marker, color=color, label=label, lw=2, ms=7)
            key = label if suffix == "Desc" else label + " order"
            rows.extend(dict(base=base, order=key, k=k, mean_gap_H1_H3=value)
                        for k, value in values.items())
        format_axis(axis, base)
    axes[0].set_ylabel("Excess cloud hotspots\n(mean across H1–H3)")
    axes[1].legend(loc="upper right", fontsize=10.5)
    fig.savefig(out / "figure2.png", dpi=300)
    plt.close(fig)
    pd.DataFrame(rows).to_csv(out / "fig2_data.csv", index=False)


def collect(root):
    """Require a full matched design and recompute each minimum independently."""
    orders = ("Greedy", "GreedyDesc", "GreedyRand", "MinLatency", "MinLatencyDesc", "MinLatencyRand")
    families = [("concentration_location_v2", protocol.CONFIRMATION_ALGORITHMS),
                ("ordering_diagnostic_v2", orders)]
    rows = []
    for package, methods in families:
        for condition in profiles.conditions():
            if condition == profiles.UNIFORM:
                continue
            for run in range(1, protocol.NORMAL_RUNS + 1):
                directory = root / package / condition / "apps_1.0" / f"run_{run}"
                scenario = directory / "scenario"
                def read(file):
                    if not file.is_file():
                        raise SystemExit(f"Missing {file}. Complete the simulation series with python3 run.py figures.")
                    return json.loads(file.read_text())
                topology = read(scenario / "networkDefinition.json")
                apps = read(scenario / "appDefinition.json")
                minimum = hotspot_slot_bound(topology, apps)["lower_bound_cloud"]
                for method in methods:
                    placement = read(directory / method / "placement.json")
                    services = placement["services"]
                    hotspots = [s for s in services if s["hotspot"]]
                    count = sum(s["tier"] == "CLOUD" for s in hotspots)
                    if (not placement["admission_ok"] or len(services) != len(apps)
                            or len(hotspots) != profiles.HOTSPOT_CAMERAS or count < minimum):
                        raise ValueError(f"Inconsistent placement in {directory / method}")
                    rows.append(dict(pkg=package, cond=condition, run=run, alg=method,
                                     hot_cloud=count, opt=minimum))
    data = pd.DataFrame(rows)
    data["k"] = data.cond.map(lambda name: profiles.parse_condition(name)[1])
    if (data.groupby("cond").opt.nunique() != 1).any():
        raise ValueError("Minimum changed between runs of the same condition")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local simulation output root")
    parser.add_argument("--out", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    frame = collect(args.root)
    args.out.mkdir(parents=True, exist_ok=True)
    fig1(frame, args.out)
    fig2(frame, args.out)
    print("Figures and plotting data written to", args.out)
