"""Build Tables 5–7 and S14c from locally computed independent placements."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from validation_independent.generate import PROTOCOL
from validation_independent.summarize import ORDER


def compare(source, out):
    data = pd.read_csv(source)
    regimes = ["loose", "near", "shortage"]
    pairs = pd.MultiIndex.from_product([range(PROTOCOL["instances"]), ORDER], names=["index", "algorithm"])
    observed = data.set_index(["index", "algorithm"]).index
    if not observed.is_unique or not pairs.sort_values().equals(observed.sort_values()):
        raise ValueError("Incomplete independent design. Finish all instance and algorithm combinations.")
    if not data.feasible.all() or not data.certified.all() or data.gap.isna().any():
        raise ValueError("Check feasibility and stage-one solver status before comparing methods.")
    out.mkdir(exist_ok=True, parents=True)
    hits = data.assign(hit=(data.gap == 0)).groupby(["algorithm", "regime"]).hit.sum()
    t5 = hits.unstack().loc[ORDER, regimes]
    t5.to_csv(out / "table5.csv")
    t6 = data.groupby("algorithm")[["services_cloud", "cloud_rps", "objective"]].mean()
    t6.insert(0, "attained", t5.sum(axis=1))
    t6.loc[["Greedy", "GreedyDesc", "PSO"]].round(2).to_csv(out / "table6.csv")
    base = data[data.algorithm == "GreedyDesc"].set_index("index").sort_index()
    summary = {}
    for algo in ["PSO", "GA", "Random"]:
        peer = data[data.algorithm == algo].set_index("index").sort_index()
        count = base.hotspot_cloud - peer.hotspot_cloud
        rate = base.cloud_rps - peer.cloud_rps
        if algo == "PSO":
            mat = pd.crosstab(np.sign(count), np.sign(rate)).reindex(
                index=[-1, 0, 1], columns=[-1, 0, 1], fill_value=0)
            mat.index = ["Fewer", "Equal", "More"]
            mat.columns = ["Lower", "Equal", "Higher"]
            mat["Total"] = mat.sum(axis=1)
            mat.loc["Total"] = mat.sum()
            mat.to_csv(out / "table7.csv", index_label="hotspots")
        summary[algo] = (count * rate < 0).groupby(base.regime).sum()
    reversals = pd.DataFrame(summary).T[regimes]
    reversals["total"] = reversals.sum(axis=1)
    reversals.to_csv(out / "tableS14c.csv", index_label="comparator")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    compare(folder / "results.csv", folder)
