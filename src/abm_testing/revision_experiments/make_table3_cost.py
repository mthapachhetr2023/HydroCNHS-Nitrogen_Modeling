"""Manuscript Table 3 and the SI administrative-cost table (Section 4.4).

Reads tables/individual_runs.csv for the 30 reference runs of each policy
(no BMP response delay, 10% administrative rate) and writes, to the
figures folder of the output directory:
  Table3_30seed_Cost.csv        30-run mean, 5th and 95th percentile
  Table3_30seed_Cost.md         Table 3 as formatted for the manuscript
  TableS_30seed_Admin_Cost.csv  resource cost at other administrative rates
  TableS_30seed_Admin_Cost.md   the SI table as formatted
The administrative cost is computed after the simulation and does not affect
agent decisions or TN loads, so other rates need no new simulations.

From abm_testing:
    python -m revision_experiments.make_table3_cost
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs"
POLICY_LABELS = {"BAU": "BAU", "Cap_Trade": "C&T", "Hybrid": "HYB"}

# (column in individual_runs.csv, table header, divisor, show 5th-95th range)
COLUMNS = (
    ("mean_annual_tn_reduction_pct", "Mean annual TN reduction (%)", 1, True),
    ("final_year_tn_reduction_pct", "2021 TN reduction (%)", 1, False),
    ("gross_bmp_cost_usd", "Gross BMP cost ($M)", 1e6, False),
    ("admin_cost_usd", "Administrative cost ($M)", 1e6, False),
    ("transaction_cost_usd", "Transaction fees ($M)", 1e6, False),
    ("resource_cost_usd", "Resource cost ($M)", 1e6, False),
    ("resource_cost_per_mg_tn_reduced_usd",
     "Resource cost per Mg TN reduced ($/Mg)", 1, True),
    ("subsidies_usd", "Cost-share subsidy ($M)", 1e6, False),
    ("credit_purchases_usd", "Credit purchases ($M)", 1e6, False),
    ("penalties_usd", "Penalties ($M)", 1e6, False),
)

TITLE = ("Table 3. Resource cost, transfers, and TN reduction under BAU, "
         "C&T, and HYB (2010–2021).")
NOTE = (
    "Note. Values are means of 30 runs; parentheses give the 5th–95th "
    "percentile range of runs. TN reduction is measured at the basin outlet "
    "relative to the same-year no-new-BMP baseline. Gross BMP cost is "
    "charged annually while the physical BMP contract remains active for "
    "five years and includes the cost-share "
    "subsidy. Administrative cost is 10% of gross BMP cost. Resource cost is "
    "gross BMP cost plus administrative cost plus market fees paid by buyers "
    "and sellers. Resource cost per Mg is resource cost divided by "
    "cumulative TN reduction. Subsidies, credit purchases, and "
    "penalties are transfers and are not added to resource cost."
)
GROUPS = ("Column groups: TN reduction (columns 2–3), Resource cost "
          "(columns 4–8), Transfers (columns 9–11).")


ADMIN_RATES = (0.0, 0.10, 0.30, 0.60)
ADMIN_TITLE = ("Table S5. Resource cost of BAU, C&T, and HYB under "
               "different administrative cost rates.")
ADMIN_NOTE = (
    "Note. Resource cost is gross BMP cost plus administrative cost (the "
    "given percentage of gross BMP cost) plus market fees over 12 years. "
    "Cost per Mg is resource cost divided by the cumulative TN reduction "
    "at the basin outlet. The administrative cost does "
    "not affect agent decisions or TN loads. Values are means of 30 runs; "
    "10% is the rate used in the main simulations (Table 3)."
)


def admin_sensitivity(runs):
    rows = []
    for rate in ADMIN_RATES:
        row = {"admin_rate_pct": 100 * rate}
        for policy, label in POLICY_LABELS.items():
            group = runs[runs.policy == policy]
            cost = (group.gross_bmp_cost_usd * (1 + rate)
                    + group.transaction_cost_usd)
            row[f"{label}_resource_cost_musd"] = cost.mean() / 1e6
            row[f"{label}_cost_per_mg_usd"] = (
                cost / group.cumulative_tn_reduced_mg).mean()
            row[f"{label}_admin_share_pct"] = (
                100 * rate * group.gross_bmp_cost_usd / cost).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def admin_markdown(table):
    labels = list(POLICY_LABELS.values())
    header = (["Administrative rate (% of gross BMP cost)"]
              + [f"{label} ($M)" for label in labels]
              + [f"{label} ($/Mg)" for label in labels])
    lines = [ADMIN_TITLE, "", "| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    for _, row in table.iterrows():
        rate = f"{row.admin_rate_pct:.0f}"
        if row.admin_rate_pct == 10:
            rate += " (main simulations)"
        cells = ([rate]
                 + [f"{row[f'{label}_resource_cost_musd']:.1f}"
                    for label in labels]
                 + [f"{row[f'{label}_cost_per_mg_usd']:,.0f}"
                    for label in labels])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines + ["", ADMIN_NOTE, ""])


def reference_runs(output_dir):
    runs = pd.read_csv(output_dir / "tables" / "individual_runs.csv")
    runs = runs[runs.case.str.startswith("reference_")]
    for policy in POLICY_LABELS:
        seeds = runs.loc[runs.policy == policy, "seed"]
        if len(seeds) != 30 or seeds.nunique() != 30:
            raise ValueError(f"Expected 30 reference runs for {policy}")
    return runs


def summarize(runs):
    rows = []
    for policy, label in POLICY_LABELS.items():
        group = runs[runs.policy == policy]
        row = {"design": label}
        for column, _, divisor, _ in COLUMNS:
            values = group[column].to_numpy(float) / divisor
            row[f"{column}_mean"] = values.mean()
            row[f"{column}_p05"] = np.percentile(values, 5)
            row[f"{column}_p95"] = np.percentile(values, 95)
        rows.append(row)
    return pd.DataFrame(rows)


def markdown(summary):
    header = ["Design"] + [title for _, title, _, _ in COLUMNS]
    lines = [TITLE, "", "| " + " | ".join(header) + " |",
             "|" + "---|" * len(header)]
    for _, row in summary.iterrows():
        cells = [row.design]
        for column, _, _, show_range in COLUMNS:
            form = ",.0f" if column.endswith("per_mg_tn_reduced_usd") else ".1f"
            cell = f"{row[f'{column}_mean']:{form}}"
            if show_range:
                cell += (f" ({row[f'{column}_p05']:{form}}–"
                         f"{row[f'{column}_p95']:{form}})")
            cells.append(cell)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines + ["", NOTE, "", GROUPS, ""])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    runs = reference_runs(args.output_dir)
    summary = summarize(runs)
    admin = admin_sensitivity(runs)
    figures = args.output_dir / "figures"
    figures.mkdir(exist_ok=True)
    summary.to_csv(figures / "Table3_30seed_Cost.csv", index=False)
    (figures / "Table3_30seed_Cost.md").write_text(markdown(summary),
                                                   encoding="utf-8")
    admin.to_csv(figures / "TableS_30seed_Admin_Cost.csv", index=False)
    (figures / "TableS_30seed_Admin_Cost.md").write_text(
        admin_markdown(admin), encoding="utf-8")
    for name in ("Table3_30seed_Cost", "TableS_30seed_Admin_Cost"):
        print(figures / f"{name}.md")


if __name__ == "__main__":
    main()
