"""Sobol GSA with the agency reduction target held fixed.

Varied parameters are social influence, cost-share rate, exploration rate,
learning rate, and discount factor. The agency reduction target remains at
the reference value (0.26) and is not sampled.
"""

import argparse
from pathlib import Path

import sobol_sensitivity_analysis as base


FIXED_TARGET_PARAMETER_DEFINITIONS = {
    "BAU": {
        "num_vars": 5,
        "names": ["a", "subsidy_rate", "epsilon", "learning_rate",
                  "discount_factor"],
        "bounds": [[0.0, 0.4], [0.0, 0.85], [0.05, 0.30],
                   [0.50, 0.95], [0.50, 0.95]],
    },
    "Cap_Trade": {
        "num_vars": 5,
        "names": ["a", "subsidy_rate", "epsilon", "learning_rate",
                  "discount_factor"],
        "bounds": [[0.0, 0.4], [0.0, 0.50], [0.05, 0.30],
                   [0.50, 0.95], [0.50, 0.95]],
    },
    "Hybrid": {
        "num_vars": 5,
        "names": ["a", "subsidy_rate", "epsilon", "learning_rate",
                  "discount_factor"],
        "bounds": [[0.0, 0.4], [0.0, 0.75], [0.05, 0.30],
                   [0.50, 0.95], [0.50, 0.95]],
    },
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", nargs="+",
                        default=["BAU", "Cap_Trade", "Hybrid"])
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--n_samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=base.FIXED_PARAMS["seed"])
    parser.add_argument("--bmp_cost_mode",
                        choices=("annual", "contract_start"), default="annual")
    parser.add_argument(
        "--output_dir", type=Path,
        default=Path(__file__).resolve().parent
        / "sensitivity_results_fixed_target_total_cost",
    )
    args = parser.parse_args(argv)

    original_definitions = base.PARAM_DEFINITIONS
    base.PARAM_DEFINITIONS = FIXED_TARGET_PARAMETER_DEFINITIONS
    try:
        all_results = {}
        for scenario in args.scenarios:
            all_results[scenario] = base.run_sensitivity_analysis(
                scenario,
                n_jobs=args.n_jobs,
                output_dir=args.output_dir,
                n_samples=args.n_samples,
                seed=args.seed,
                bmp_cost_mode=args.bmp_cost_mode,
            )
        if all_results:
            base.run_combined_analysis(all_results, args.output_dir)
    finally:
        base.PARAM_DEFINITIONS = original_definitions


if __name__ == "__main__":
    main()
