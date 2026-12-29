"""Create an auditable policy-cost and outlet-TN table for delays 0-3.

The main TN measure is the arithmetic mean of the twelve annual percentages,
where each annual percentage uses that year's no-new-BMP outlet load.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import POLICIES, SEEDS


HERE = Path(__file__).resolve().parent
DEFAULT_RUNS = HERE / "outputs"
METRICS = (
    "mean_annual_tn_reduction_pct",
    "final_year_tn_reduction_pct",
    "mean_adoption_rate",
    "gross_bmp_cost_usd",
    "transaction_cost_usd",
    "admin_cost_usd",
    "resource_cost_usd",
    "penalties_usd",
    "expenditure_with_penalties_usd",
    "resource_cost_per_pct_point_usd",
)


def case_name(policy, lag):
    return f"reference_{policy}" if lag == 0 else f"lag_{lag}_{policy}"


def build_table(runs):
    table_dir = runs / "tables"
    case_summary = pd.read_csv(table_dir / "case_summary.csv")
    individual = pd.read_csv(table_dir / "individual_runs.csv")
    rows = []
    for lag in range(4):
        for policy in POLICIES:
            case = case_name(policy, lag)
            seed_rows = individual[individual.case == case]
            if set(seed_rows.seed) != set(SEEDS) or len(seed_rows) != len(SEEDS):
                raise ValueError(f"Expected 30 unique prespecified seeds for {case}")
            row = {"delay_years": lag, "policy": policy, "n_seeds": len(SEEDS)}
            for metric in METRICS:
                summary = case_summary[(case_summary.case == case)
                                       & (case_summary.metric == metric)]
                if len(summary) != 1 or int(summary.n_valid.item()) != len(SEEDS):
                    raise ValueError(f"Missing complete summary for {case}: {metric}")
                values = seed_rows[metric].to_numpy(float)
                if not np.isclose(values.mean(), summary["mean"].item()):
                    raise ValueError(f"Seed mean differs from case summary: {case} {metric}")
                for column in ("mean", "ci95_low", "ci95_high"):
                    row[f"{metric}_{column}"] = float(summary[column].item())
            rows.append(row)
    return pd.DataFrame(rows)


def markdown_table(table):
    lines = [
        "# Revised Table 3: policy outcomes by BMP response delay",
        "",
        "All values are means across 30 prespecified seeds (42-71). Each year's outlet TN reduction (%) is 100 x (same-year no-new-BMP load - policy load) / same-year no-new-BMP load. The 2010-2021 column is the arithmetic mean of those 12 annual percentages. Brackets give 95% bootstrap intervals for the seed mean. The year-12 column reports 2021 separately. Costs cover all 12 years. BMP costs are charged annually while physical BMP contracts remain active for five years. Administrative cost is the assumed 10% of gross BMP cost. Resource cost includes gross BMP, administration, and transaction fees; penalties are reported separately as transfers. Cost per percentage point divides cumulative resource cost by the mean annual TN reduction percentage. Physical BMP response delay does not change the five-year contract period.",
        "",
        "| Delay (years) | Policy | Mean annual TN reduction (%) [95% CI] | 2021 TN reduction (%) | Mean adoption (%) | BMP ($M) | Admin ($M) | Transaction ($M) | Resource cost ($M) | Penalties ($M) | BMP + penalties ($M) | Resource cost ($M per percentage point) |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in table.itertuples():
        def value(metric):
            return getattr(row, metric + "_mean")

        pct = value("mean_annual_tn_reduction_pct")
        lo = getattr(row, "mean_annual_tn_reduction_pct_ci95_low")
        hi = getattr(row, "mean_annual_tn_reduction_pct_ci95_high")
        entries = (
            str(row.delay_years),
            {"BAU": "BAU", "Cap_Trade": "C&T", "Hybrid": "HYB"}[row.policy],
            f"{pct:.2f} [{lo:.2f}, {hi:.2f}]",
            f"{value('final_year_tn_reduction_pct'):.2f}",
            f"{100 * value('mean_adoption_rate'):.1f}",
            f"{value('gross_bmp_cost_usd') / 1e6:.1f}",
            f"{value('admin_cost_usd') / 1e6:.1f}",
            f"{value('transaction_cost_usd') / 1e6:.1f}",
            f"{value('resource_cost_usd') / 1e6:.1f}",
            f"{value('penalties_usd') / 1e6:.1f}",
            f"{value('expenditure_with_penalties_usd') / 1e6:.1f}",
            f"{value('resource_cost_per_pct_point_usd') / 1e6:.2f}",
        )
        lines.append("| " + " | ".join(entries) + " |")
    return "\n".join(lines) + "\n"


def annual_tn_table(runs):
    annual = pd.read_csv(runs / "tables" / "annual_trajectories.csv")
    rows = []
    for lag in range(4):
        for policy in POLICIES:
            case = case_name(policy, lag)
            subset = annual[(annual.case == case)
                            & (annual.metric == "tn_reduction_pct")].sort_values("year")
            if subset.year.tolist() != list(range(2010, 2022)) or not (subset.n == len(SEEDS)).all():
                raise ValueError(f"Incomplete annual TN percentages for {case}")
            for record in subset.itertuples():
                rows.append({"delay_years": lag, "policy": policy,
                             "year": record.year, "n_seeds": record.n,
                             "mean_tn_reduction_pct": record.mean,
                             "ci95_low": record.ci95_low,
                             "ci95_high": record.ci95_high})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RUNS)
    args = parser.parse_args(argv)
    runs = args.output_dir.resolve()
    table = build_table(runs)
    table_dir = runs / "tables"
    table.to_csv(table_dir / "revised_table3_by_lag.csv", index=False)
    (table_dir / "revised_table3_by_lag.md").write_text(markdown_table(table))
    annual_tn_table(runs).to_csv(table_dir / "annual_tn_reduction_pct_by_lag.csv",
                                 index=False)
    print(table_dir / "revised_table3_by_lag.md")


if __name__ == "__main__":
    main()
