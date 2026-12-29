"""Execute the 20 reviewer configurations with matched stochastic seeds.

From abm_testing:
    python -m revision_experiments.run_matrix                 # list only
    python -m revision_experiments.run_matrix --execute       # 600 policy runs
    python -m revision_experiments.run_matrix --execute \
        --cases reference_BAU lag_1_BAU --seeds 42 43
"""

import argparse
import contextlib
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import platform
import sys

from .config import (INFLATION_RATE, OUTLET, Q_LEARNING, SEEDS, START_YEAR,
                     WARMUP_YEARS, build_cases)
from .metrics import summarize_run
from .prepare_network_inputs import input_path, validate_network_tuple


ABM_ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = ABM_ROOT / "exp7_abm"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_manifest():
    inputs = {
        "nitrogen": INPUT_ROOT / "his_nit_sim_data.pkl",
        "agents": INPUT_ROOT / "abm_agt_attr.pkl",
    }
    source = {
        "runner": ABM_ROOT / "abm_sim_integrated.py",
        "model": ABM_ROOT / "abm_integrated.py",
        "utilities": ABM_ROOT / "util.py",
        "timing": Path(__file__).with_name("timing.py"),
        "banking": Path(__file__).with_name("banking.py"),
        "networks": Path(__file__).with_name("networks.py"),
        "network_inputs": Path(__file__).with_name("prepare_network_inputs.py"),
        "config": Path(__file__).with_name("config.py"),
        "metrics": Path(__file__).with_name("metrics.py"),
        "experiment_runner": Path(__file__),
        "hydrocnhs_nitrogen": (ABM_ROOT.parent / "hydrocnhs" / "water_quality_model"
                               / "nitrogen.py"),
    }
    return {
        "input_files": {name: {"path": str(path), "sha256": file_sha256(path)}
                        for name, path in inputs.items()},
        "source_files": {name: {"path": str(path), "sha256": file_sha256(path)}
                         for name, path in source.items()},
        "python": platform.python_version(),
        # Normalize so relative and absolute launches of the same venv match;
        # resolve() would follow the venv symlink to the base interpreter.
        "python_executable": os.path.normpath(os.path.abspath(sys.executable)),
        "outlet": OUTLET,
        "start_year": START_YEAR,
        "warmup_years": WARMUP_YEARS,
    }


def save_pickle(path, value):
    temp = path.with_name(path.name + ".tmp")
    with gzip.open(temp, "wb") as target:
        pickle.dump(value, target, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp, path)


def load_pickle(path):
    with gzip.open(path, "rb") as source:
        return pickle.load(source)


def run_selected(cases, seeds, output_dir, force=False, q_learning=Q_LEARNING):
    # Import the local HydroCNHS-dependent runner only for an actual execution.
    from abm_sim_integrated import (run_baseline_scenario,
                                    run_integrated_abm_scenario)
    from util import load_pkl

    output_dir.mkdir(parents=True, exist_ok=True)
    provenance = input_manifest()
    model_dict, prec_nit, biomass_nit, q_frac = load_pkl(
        INPUT_ROOT / "his_nit_sim_data.pkl"
    )
    spatial_tuple = load_pkl(
        INPUT_ROOT / "abm_agt_attr.pkl"
    )
    n_adj, _n_sb, _n_sb_ordered, cropland, beta_ab, id2sb = spatial_tuple
    baseline_path = output_dir / "baseline.pkl.gz"
    baseline_manifest_path = output_dir / "baseline_manifest.json"
    # Refuse a stale resume before rewriting the saved baseline. In particular,
    # even a path-only runner edit changes the recorded source hash.
    if baseline_manifest_path.exists() and not force:
        saved = json.loads(baseline_manifest_path.read_text())
        if saved != provenance and any(output_dir.glob("*/seed_*/summary.json")):
            raise RuntimeError(
                f"Saved run provenance differs from the current code: {output_dir}. "
                "Use a new output directory; existing results were not changed."
            )
    baseline_valid = False
    if baseline_path.exists() and baseline_manifest_path.exists() and not force:
        saved = json.loads(baseline_manifest_path.read_text())
        baseline_valid = saved == provenance
    if baseline_valid:
        baseline = load_pickle(baseline_path)
    else:
        with open(output_dir / "baseline.log", "w") as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                baseline = run_baseline_scenario(
                    model_dict, prec_nit, biomass_nit, q_frac
                )
        save_pickle(baseline_path, baseline)
        baseline_manifest_path.write_text(json.dumps(provenance, indent=2))

    for case in cases:
        for seed in seeds:
            run_dir = output_dir / case.name / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            summary_path = run_dir / "summary.json"
            network_seed = seed + 100_000 if case.network == "random_six" else None
            network_input = None
            if network_seed is not None:
                path = input_path(seed)
                if not path.exists():
                    raise FileNotFoundError(
                        f"Missing {path}. Run python -m "
                        "revision_experiments.prepare_network_inputs first."
                    )
                network_input = {"path": str(path), "sha256": file_sha256(path)}
            if summary_path.exists() and not force:
                saved = json.loads(summary_path.read_text())
                if (saved.get("provenance") != provenance or
                        saved.get("case") != asdict(case) or
                        saved.get("seed") != seed or
                        saved.get("network_input") != network_input or
                        saved.get("q_learning") != q_learning or
                        saved.get("inflation_rate") != INFLATION_RATE or
                        not (run_dir / "collector.pkl.gz").exists() or
                        not (run_dir / "annual.csv").exists()):
                    raise RuntimeError(
                        f"Existing run is stale or incomplete: {run_dir}. "
                        "Use a new output directory or --force."
                    )
                print(f"SKIP {case.name} seed {seed}")
                continue
            if network_input is not None:
                candidate = load_pkl(path)
                validate_network_tuple(candidate, spatial_tuple)
                neighbors = candidate[0]
            else:
                neighbors = n_adj
            try:
                with open(run_dir / "run.log", "w") as log:
                    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                        collector, _agents = run_integrated_abm_scenario(
                            model_dict, prec_nit, biomass_nit, q_frac,
                            neighbors, cropland, beta_ab, id2sb, baseline,
                            policy_scenario=case.policy,
                            seed=seed, start_year=START_YEAR,
                            warmup_years=WARMUP_YEARS, console=False,
                            inflation_rate=INFLATION_RATE,
                            **q_learning,
                            **case.model_options(),
                        )
                metrics, annual = summarize_run(baseline, collector)
                annual.to_csv(run_dir / "annual.csv", index=False)
                save_pickle(run_dir / "collector.pkl.gz", collector)
                record = {
                    "status": "complete",
                    "completed_utc": datetime.now(timezone.utc).isoformat(),
                    "case": asdict(case),
                    "seed": seed,
                    "network_seed": network_seed,
                    "network_input": network_input,
                    "q_learning": q_learning,
                    "inflation_rate": INFLATION_RATE,
                    "provenance": provenance,
                    "metrics": metrics,
                }
                summary_path.write_text(json.dumps(record, indent=2,
                                                   allow_nan=False))
                print(f"DONE {case.name} seed {seed}")
            except Exception as exc:
                (run_dir / "failure.json").write_text(json.dumps({
                    "case": asdict(case), "seed": seed,
                    "error": repr(exc),
                    "failed_utc": datetime.now(timezone.utc).isoformat(),
                }, indent=2))
                print(f"FAIL {case.name} seed {seed}: {exc}", file=sys.stderr)
                raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true",
                        help="Run simulations; otherwise print the matrix only")
    parser.add_argument("--cases", nargs="+", help="Exact case names to run")
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="Seed IDs; defaults to the prespecified 30")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true",
                        help="Replace matching existing run outputs")
    args = parser.parse_args(argv)
    cases = build_cases()
    if args.cases:
        unknown = set(args.cases) - {case.name for case in cases}
        if unknown:
            parser.error(f"Unknown cases: {sorted(unknown)}")
        cases = tuple(case for case in cases if case.name in args.cases)
    seeds = tuple(args.seeds) if args.seeds else SEEDS
    if len(set(seeds)) != len(seeds):
        parser.error("Duplicate seed IDs")
    print(f"{len(cases)} cases x {len(seeds)} seeds = {len(cases) * len(seeds)} runs")
    for case in cases:
        print(case.name)
    if args.execute:
        run_selected(cases, seeds, args.output_dir, force=args.force)


if __name__ == "__main__":
    main()
