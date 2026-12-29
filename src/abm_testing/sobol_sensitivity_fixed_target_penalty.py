"""Fixed 26% target Sobol analysis including the penalty multiplier.

Runs C&T and HYB in a separate, resumable output directory. BAU's existing
fixed-target indices can be copied for the three-policy figure because BAU
has no market penalty. The market runs also record primary choices and
realized purchase/penalty agent-years; these are distinct measures.
"""

import argparse
import json
from pathlib import Path
import shutil

import pandas as pd
import sobol_sensitivity_analysis as base
from sobol_sensitivity_fixed_target import FIXED_TARGET_PARAMETER_DEFINITIONS


MARKET_OUTPUTS = [
    "resource_cost_per_mg_tn_reduced_usd",
    "credit_traded_mg",
    "unfulfilled_demand_mg",
    "adopt_primary_agent_years",
    "buy_primary_agent_years",
    "penalty_primary_agent_years",
    "purchased_credit_agent_years",
    "paid_penalty_agent_years",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n_samples", type=int, default=512)
    parser.add_argument("--n_jobs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=base.FIXED_PARAMS["seed"])
    parser.add_argument("--output_dir", type=Path, default=base.PROJ_PATH /
                        "sensitivity_results_fixed_target_penalty_total_cost")
    args = parser.parse_args()
    definitions = {}
    for policy in ("Cap_Trade", "Hybrid"):
        prior = FIXED_TARGET_PARAMETER_DEFINITIONS[policy]
        definitions[policy] = {
            "num_vars": prior["num_vars"] + 1,
            "names": [*prior["names"], "penalty_multiplier"],
            "bounds": [*prior["bounds"], [1.0, 5.0]],
        }
    base.PARAM_DEFINITIONS = definitions
    base.OUTPUTS = [*base.OUTPUTS, *MARKET_OUTPUTS]
    base.STRICT_SOBOL = True
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "target": 0.26,
        "penalty_multiplier_range": [1.0, 5.0],
        "seed_per_parameter_sample": args.seed,
        "base_samples": args.n_samples,
        "runs_per_policy": args.n_samples * (len(definitions["Hybrid"]["names"]) + 2),
        "parameters": definitions,
        "outcomes": base.OUTPUTS,
        "bau_source": "existing fixed-target sensitivity analysis",
        "note": "Common simulation seed per sample; intervals quantify Sobol estimation uncertainty, not variation across seeds.",
    }
    metadata_path = args.output_dir / "analysis_metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError("Existing output metadata differs; choose a new output directory")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    results = {}
    for policy in definitions:
        result = base.run_sensitivity_analysis(
            policy, n_jobs=args.n_jobs, output_dir=args.output_dir,
            n_samples=args.n_samples, seed=args.seed, bmp_cost_mode="annual")
        if not result[0]:
            raise RuntimeError(f"Sobol analysis did not complete for {policy}")
        results[policy] = result
    base.run_combined_analysis(results, args.output_dir)
    bau_source = (base.PROJ_PATH / "sensitivity_results_fixed_target_total_cost"
                  / "annual" / "BAU" / "sobol_indices.csv")
    if bau_source.exists():
        bau_dest = args.output_dir / "annual" / "BAU" / "sobol_indices.csv"
        bau_dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bau_source, bau_dest)
        print(f"Copied existing fixed-target BAU indices to {bau_dest}")
        # Include the unchanged BAU results in the combined summary and figure.
        combined_path = args.output_dir / "Combined" / "combined_sobol_summary.csv"
        combined = pd.read_csv(combined_path)
        bau_summary = pd.read_csv(base.PROJ_PATH / "sensitivity_results_fixed_target_total_cost"
                                  / "Combined" / "combined_sobol_summary.csv")
        combined = pd.concat([bau_summary[bau_summary.Scenario == "BAU"], combined],
                             ignore_index=True)
        combined.to_csv(combined_path, index=False)
        import gsa_figures
        figure_dir = args.output_dir / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        gsa_figures.set_style()
        indices = gsa_figures.load_indices(args.output_dir)
        for make_figure in (gsa_figures.figure_7, gsa_figures.figure_heatmap,
                            gsa_figures.figure_qlearning):
            print(f"Saved {make_figure(indices, figure_dir)}")
    else:
        print("BAU source indices not found; three-policy figure was not generated")


if __name__ == "__main__":
    main()
