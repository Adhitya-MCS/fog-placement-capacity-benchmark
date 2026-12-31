"""Run the experiments and generate the paper figures from local simulation outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from config import load_profiles as profiles, protocol

ROOT = Path(__file__).resolve().parent
OUT = Path("results")
MAIN = OUT / "concentration_location_v2"
ORDER = OUT / "ordering_diagnostic_v2"
VAL = OUT / "validation_v2"
IV = OUT / "independent_validation_iv1"
BASE = OUT / "baseline_v2"
METHODS = tuple(protocol.CONFIRMATION_ALGORITHMS)
ORDERED = ("Greedy", "GreedyDesc", "GreedyRand", "MinLatency", "MinLatencyDesc", "MinLatencyRand")
ALL = tuple(dict.fromkeys(METHODS + ORDERED))
REPEATS = protocol.NORMAL_RUNS


def call(module, *args):
    subprocess.run([sys.executable, "-B", "-m", module, *map(str, args)], check=True)


def simulate(folder, methods, condition="uniform", scale=1.0, runs=REPEATS):
    args = ["--output", str(folder), "--manifest", "data/cameras_CITYFLOW_EST.csv",
            "--seed", str(protocol.EXPLORATION_SEED), "--runs", str(runs),
            "--budget", str(protocol.BUDGET), "--algorithms", ",".join(methods),
            "--load-condition", condition, "--ipt-scale", str(scale)]
    marker = folder / ".complete.json"
    if marker.is_file() and json.loads(marker.read_text()) == args:
        print("Completed earlier:", folder)
        return
    if folder.exists():
        raise SystemExit(f"Unfinished or different run in {folder}. Move that directory before restarting.")
    call("runner.run_experiment", *args)
    marker.write_text(json.dumps(args))


def series():
    for folder, methods in [(MAIN, METHODS), (ORDER, ORDERED)]:
        for condition in profiles.conditions():
            simulate(folder / condition, methods, condition)


def validation():
    for condition in profiles.heterogeneous_conditions():
        simulate(VAL / "heterogeneous" / condition, ALL, condition)
    capacity = VAL / "capacity"
    call("analysis.capacity_sensitivity", capacity)
    points = json.loads((capacity / "simulation_points.json").read_text())["points"]
    for factor, scales in points.items():
        for scale in scales:
            if scale == 1.0:
                continue
            for location in profiles.HOTSPOT_LOCATIONS:
                cond = profiles.condition_name(location, float(factor))
                name = cond + "_ipt" + str(scale).replace(".", "p")
                simulate(VAL / "capacity_sim" / name, ALL, cond, scale)
    call("analysis.exact_placement", VAL)
    call("analysis.thresholds")


def independent():
    spec = Path("validation_independent/protocol.json")
    lock = json.loads(spec.with_name("protocol_lock.json").read_text())
    if hashlib.sha256(spec.read_bytes()).hexdigest() != lock["protocol_sha256"]:
        raise SystemExit("Independent protocol changed. Restore the study version for this command.")
    count = json.loads(spec.read_text())["instances"]
    call("validation_independent.run", "--out", IV, "--indices", f"0-{count-1}")
    call("validation_independent.summarize", IV)
    call("analysis.comparisons", IV)


def diagnostics():
    """Additional analyses for the supplement. Each diagnostic reads this checkout's outputs."""
    targets = [MAIN, VAL / "heterogeneous", VAL / "capacity_sim"]
    iv_csv = IV / "results.csv"
    if not iv_csv.exists() or any(not d.is_dir() for d in [BASE, ORDER] + targets):
        raise SystemExit("Run baseline, figures, validation and independent before diagnostics.")
    directory = OUT / "diagnostics"
    if directory.exists():
        raise SystemExit(f"Move {directory} before rerunning diagnostics to prevent duplicate rows.")
    directory.mkdir()
    call("analysis.exact_placement", MAIN)
    call("verification.check_engine")
    call("verification.extract_reporting")
    for folder in targets:
        call("verification.repair_ablation", folder, "--out", directory / "repair_ablation.csv")
    call("verification.summarize_ablation")
    call("verification.cpu_sharing_replay", BASE, MAIN, ORDER, VAL, "--out", directory / "cpu_replay.csv")
    selection = directory / "selection_diagnostic.csv"
    call("verification.selection_diagnostic", "main", OUT, "--out", selection)
    call("verification.selection_diagnostic", "iv1", iv_csv, "--out", selection)
    components = directory / "iv1_components_constructive.csv"
    call("verification.objective_components_iv1", iv_csv, "--out", components)
    call("verification.round2_analysis", iv_csv, components, selection, directory / "run_level_reporting.csv",
         directory / "repair_ablation.csv", directory / "cpu_replay.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["smoke", "baseline", "figures", "plot", "validation",
                                         "independent", "diagnostics", "all"])
    task = parser.parse_args().task
    os.chdir(ROOT)
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / OUT / ".matplotlib"))
    call("config.baseline", "--check")
    if task == "smoke":
        simulate(Path("smoke"), METHODS, profiles.condition_name("H1", 1.5), runs=1)
    if task in ("all", "baseline"):
        simulate(BASE, METHODS)
    if task in ("all", "figures"):
        series()
    if task in ("all", "figures", "plot"):
        call("analysis.figures", OUT)
    if task in ("all", "validation"):
        validation()
    if task in ("all", "independent"):
        independent()
    if task in ("all", "diagnostics"):
        diagnostics()


if __name__ == "__main__":
    main()
