"""Build seed-level and paired reviewer tables from saved experiment runs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import INFLATION_RATE, POLICIES, SEEDS, build_cases
from .run_matrix import DEFAULT_OUTPUT, load_pickle


METRICS = (
    "cumulative_tn_reduced_mg",
    "cumulative_tn_reduction_pct",
    "mean_annual_tn_reduction_pct",
    "final_year_tn_reduction_pct",
    "mean_adoption_rate",
    "final_adoption_rate",
    "gross_bmp_cost_usd",
    "admin_cost_usd",
    "transaction_cost_usd",
    "resource_cost_before_admin_usd",
    "resource_cost_usd",
    "resource_cost_per_mg_before_admin_usd",
    "resource_cost_per_mg_tn_reduced_usd",
    "resource_cost_per_pct_reduction_usd",
    "resource_cost_per_pct_point_usd",
    "resource_cost_before_admin_per_pct_point_usd",
    "contract_year_cost_per_pct_point_usd",
    "expenditure_with_penalties_usd",
    "expenditure_with_penalties_per_pct_point_usd",
    "subsidies_usd",
    "credit_purchases_usd",
    "credit_traded_mg",
    "unfulfilled_demand_mg",
    "penalties_usd",
    "banked_credits_expired_mg",
    "pending_bmp_effect_agent_years",
    "q_greedy_action_stability",
)

# Policies are ranked on TN % reduction relative to the same-year no-new-BMP
# baseline, not on Mg, because outlet loads vary with hydrology across years.
RANK_METRICS = (
    ("mean_annual_tn_reduction_pct", "max"),
    ("resource_cost_per_pct_point_usd", "min"),
    ("final_year_tn_reduction_pct", "max"),
)
BMP_UNIT_COST = (22.73 * 2.47105) * 1000 * 5  # $ per 1,000-ha unit per five-year contract


def per_pct_point(cost, percent):
    """Cost per percentage point of mean annual TN reduction; NaN if <= 0."""
    return np.where(percent > 0, cost / percent, np.nan)


def scenario_families():
    """Case sets compared within seed; unchanged policies use their reference."""
    ref = {p: f"reference_{p}" for p in POLICIES}
    families = [("reference", ref)]
    for lag in (1, 2, 3):
        families.append((f"lag_{lag}", {p: f"lag_{lag}_{p}" for p in POLICIES}))
    families.append(("banking", {**ref, "Cap_Trade": "bank_1_Cap_Trade",
                                 "Hybrid": "bank_1_Hybrid"}))
    families.append(("network", {**ref, "BAU": "network_6_BAU",
                                 "Hybrid": "network_6_Hybrid"}))
    market = ("Cap_Trade", "Hybrid")
    families.append(("grid_4x4_CT_vs_HYB", {p: ref[p] for p in market}))
    for bins in (3, 5):
        families.append((f"grid_{bins}x{bins}_CT_vs_HYB",
                         {p: f"grid_{bins}x{bins}_{p}" for p in market}))
    families.append(("banking_CT_vs_HYB",
                     {p: f"bank_1_{p}" for p in market}))
    return families


def first_rank_counts(frame, members, metric, direction):
    """Within-seed first-rank counts; ties split equally."""
    selected = frame[frame.case.isin(members.values())]
    wins = {policy: 0.0 for policy in members}
    complete_seeds = 0
    for _, group in selected.groupby("seed"):
        values = pd.to_numeric(group[metric], errors="coerce")
        if set(group.policy) != set(members) or values.isna().any():
            continue
        target = values.max() if direction == "max" else values.min()
        winners = group.policy[values == target].tolist()
        for winner in winners:
            wins[winner] += 1 / len(winners)
        complete_seeds += 1
    return wins, complete_seeds


def mean_interval(values, *, seed=1234, draws=5000):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(values, size=(draws, len(values)), replace=True)
    bounds = np.quantile(sampled.mean(axis=1), [0.025, 0.975])
    return (float(values.mean()), float(bounds[0]), float(bounds[1]))


def load_runs(output_dir):
    records = []
    for path in sorted(output_dir.glob("*/seed_*/summary.json")):
        record = json.loads(path.read_text())
        if record.get("status") != "complete":
            continue
        records.append({
            "case": record["case"]["name"],
            "policy": record["case"]["policy"],
            "delay_years": record["case"]["response_delay_years"],
            "state_bins": record["case"]["state_bins"],
            "credit_banking": record["case"]["credit_banking"],
            "network": record["case"]["network"],
            "bmp_cost_mode": record["case"].get("bmp_cost_mode", "annual"),
            "seed": record["seed"],
            **record["metrics"],
        })
    if not records:
        raise FileNotFoundError(f"No completed runs under {output_dir}")
    frame = pd.DataFrame(records)
    if frame.duplicated(["case", "seed"]).any():
        raise ValueError("Duplicate case/seed summaries")
    percent = frame.mean_annual_tn_reduction_pct.to_numpy(float)
    frame["resource_cost_per_pct_point_usd"] = per_pct_point(
        frame.resource_cost_usd.to_numpy(float), percent)
    frame["resource_cost_before_admin_per_pct_point_usd"] = per_pct_point(
        frame.resource_cost_before_admin_usd.to_numpy(float), percent)
    # Submitted-manuscript view: total expenditure = gross BMP + penalties.
    frame["expenditure_with_penalties_usd"] = (
        frame.gross_bmp_cost_usd + frame.penalties_usd)
    frame["expenditure_with_penalties_per_pct_point_usd"] = per_pct_point(
        frame.expenditure_with_penalties_usd.to_numpy(float), percent)
    return frame


def contract_year_cost_sensitivity(output_dir, frame):
    """Resource cost if each active contract-year pays the annualized BMP cost.

    The revised model charges one annualized payment for every active contract
    in every contract year. Keep this ledger aligned with the selected model
    accounting so annual-cost runs can produce the same manuscript tables.
    """
    rows = []
    factors = (1 + INFLATION_RATE) ** np.arange(1, 13)
    for record in frame.itertuples():
        run_dir = output_dir / record.case / f"seed_{record.seed}"
        annual = pd.read_csv(run_dir / "annual.csv")
        unit_cost = BMP_UNIT_COST / 5.0
        expected = annual.active_bmp_units * unit_cost * factors
        if (record.bmp_cost_mode == "annual"
                and not np.allclose(expected, annual.bmp_cost_usd, rtol=1e-6,
                                    atol=1e-6)):
            raise ValueError(f"BMP annual-cost indexing differs: {run_dir}")
        active = float(expected.sum())
        cost = 1.1 * active + float(annual.transaction_cost_usd.sum())
        rows.append({
            "case": record.case, "policy": record.policy,
            "seed": record.seed,
            "booked_gross_bmp_cost_usd": float(annual.bmp_cost_usd.sum()),
            "contract_year_gross_bmp_cost_usd": active,
            "contract_year_resource_cost_usd": cost,
            "mean_annual_tn_reduction_pct":
                record.mean_annual_tn_reduction_pct,
            "contract_year_cost_per_pct_point_usd": float(per_pct_point(
                cost, record.mean_annual_tn_reduction_pct)),
        })
    return pd.DataFrame(rows)


def make_tables(output_dir, require_complete=False):
    output_dir = Path(output_dir)
    frame = load_runs(output_dir)
    if require_complete:
        expected = {(case.name, seed) for case in build_cases() for seed in SEEDS}
        found = set(zip(frame.case, frame.seed))
        if found != expected:
            raise ValueError(
                f"Incomplete experiment matrix: {len(expected - found)} missing, "
                f"{len(found - expected)} unexpected runs"
            )
    table_dir = output_dir / "tables"
    table_dir.mkdir(exist_ok=True)
    contract_year = contract_year_cost_sensitivity(output_dir, frame)
    contract_year.to_csv(table_dir / "contract_year_cost_sensitivity.csv",
                         index=False)
    frame = frame.merge(
        contract_year[["case", "seed", "contract_year_cost_per_pct_point_usd"]],
        on=["case", "seed"], validate="one_to_one")
    frame.to_csv(table_dir / "individual_runs.csv", index=False)

    case_rows = []
    for (case, policy), group in frame.groupby(["case", "policy"]):
        for metric in METRICS:
            vals = pd.to_numeric(group[metric], errors="coerce").dropna()
            mean, low, high = mean_interval(vals)
            case_rows.append({
                "case": case, "policy": policy, "metric": metric,
                "n_valid": len(vals), "mean": mean,
                "median": vals.median() if len(vals) else np.nan,
                "ci95_low": low, "ci95_high": high,
            })
    pd.DataFrame(case_rows).to_csv(table_dir / "case_summary.csv", index=False)

    paired_rows = []
    for case in build_cases():
        if case.name.startswith("reference_"):
            continue
        altered = frame[frame.case == case.name].set_index("seed")
        reference = frame[frame.case == f"reference_{case.policy}"].set_index("seed")
        shared_seeds = altered.index.intersection(reference.index)
        for metric in METRICS:
            differences = (
                pd.to_numeric(altered.loc[shared_seeds, metric], errors="coerce")
                - pd.to_numeric(reference.loc[shared_seeds, metric], errors="coerce")
            ).dropna()
            mean, low, high = mean_interval(differences)
            paired_rows.append({
                "case": case.name, "reference": f"reference_{case.policy}",
                "policy": case.policy, "metric": metric,
                "n_pairs": len(differences), "mean_difference": mean,
                "median_difference": differences.median()
                if len(differences) else np.nan,
                "ci95_low": low, "ci95_high": high,
            })
    pd.DataFrame(paired_rows).to_csv(
        table_dir / "paired_differences.csv", index=False
    )

    rank_rows = []
    for delay in (0, 1, 2, 3):
        members = {p: f"reference_{p}" if delay == 0 else f"lag_{delay}_{p}"
                   for p in POLICIES}
        for metric, direction in RANK_METRICS[:2]:
            wins, complete_seeds = first_rank_counts(frame, members, metric,
                                                     direction)
            for policy in POLICIES:
                rank_rows.append({
                    "delay_years": delay, "metric": metric,
                    "policy": policy, "complete_seed_count": complete_seeds,
                    "first_rank_count": wins[policy],
                    "first_rank_fraction": wins[policy] / complete_seeds
                    if complete_seeds else np.nan,
                })
    pd.DataFrame(rank_rows).to_csv(
        table_dir / "policy_rank_frequency.csv", index=False
    )

    scenario_rows = []
    for family, members in scenario_families():
        for metric, direction in RANK_METRICS + (
                ("contract_year_cost_per_pct_point_usd", "min"),
                ("expenditure_with_penalties_per_pct_point_usd", "min")):
            wins, complete_seeds = first_rank_counts(frame, members, metric,
                                                     direction)
            for policy, case in members.items():
                scenario_rows.append({
                    "family": family, "metric": metric, "policy": policy,
                    "case": case, "complete_seed_count": complete_seeds,
                    "first_rank_count": wins[policy],
                    "first_rank_fraction": wins[policy] / complete_seeds
                    if complete_seeds else np.nan,
                })
    pd.DataFrame(scenario_rows).to_csv(
        table_dir / "scenario_rank_frequency.csv", index=False
    )

    annual_rows = []
    for record in frame.itertuples():
        path = output_dir / record.case / f"seed_{record.seed}" / "annual.csv"
        if not path.exists():
            raise FileNotFoundError(f"Annual series missing for {record.case}, seed {record.seed}")
        annual = pd.read_csv(path)
        annual["case"] = record.case
        annual["policy"] = record.policy
        annual["seed"] = record.seed
        annual_rows.append(annual)
    annual_all = pd.concat(annual_rows, ignore_index=True)
    trajectory_rows = []
    for (case, policy, year), group in annual_all.groupby(
        ["case", "policy", "year"]
    ):
        for metric in (
            "tn_reduced_mg", "tn_reduction_pct", "adoption_rate",
            "active_bmp_units", "credit_traded_mg", "penalties_usd",
        ):
            mean, low, high = mean_interval(group[metric])
            values = group[metric].to_numpy(float)
            trajectory_rows.append({
                "case": case, "policy": policy, "year": year,
                "metric": metric, "n": len(group), "mean": mean,
                "ci95_low": low, "ci95_high": high,
                # Seed-to-seed spread of individual runs (not of the mean).
                "p05": float(np.percentile(values, 5)),
                "p95": float(np.percentile(values, 95)),
            })
    pd.DataFrame(trajectory_rows).to_csv(
        table_dir / "annual_trajectories.csv", index=False
    )
    return table_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    print(make_tables(args.output_dir, args.require_complete))


if __name__ == "__main__":
    main()
