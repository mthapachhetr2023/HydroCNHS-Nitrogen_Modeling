"""Fig. 5 totals and SI Tables S4-S5 over the 30 reference runs per policy.

As in the submitted manuscript (one run), each agent-year is classified by
its compliance status after the credit market clears
(make_manuscript_figure_final.compliance_category):
  Abate   = the agent chose to install BMPs (status Abated and its
            corrected-model variants that also settled a residual deficit)
  Buy     = Bought or Partial_Buy (received at least some credits)
  Penalty = Penalized (chose Penalty, or chose Buy and received no credits)
  Seller  = Sold (surplus allowances offered for sale; not in Fig. 5)
Counts are agent-years (330 agents x 12 years = 3960 per run). The tables
report the mean of the 30 runs; the CSV files also give the 5th and 95th
percentiles of runs.

Writes to <output-dir>/tables/:
  fig5_compliance_totals.csv          Fig. 5b totals per policy
  si_table_s4_mac_quartile.csv        Table S4 (submitted layout)
  si_table_s5_penalty_reduction.csv   Table S5 (submitted layout)
  compliance_diagnostics_*.csv        supporting checks, not manuscript tables
  fig5_compliance_tables.md           all of the above, formatted

From abm_testing:
    python -m revision_experiments.compliance_actions
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import POLICIES, SEEDS
from .make_manuscript_figure_final import (
    compliance_category,
    spatial_arrays,
    validated_seed_mac,
)
from .run_matrix import DEFAULT_OUTPUT, load_pickle


ABM_ROOT = Path(__file__).resolve().parents[1]
MARKET = ("Cap_Trade", "Hybrid")
LABELS = {"BAU": "BAU", "Cap_Trade": "C&T", "Hybrid": "HYB"}
QUARTILES = ("Q1 (Low)", "Q2", "Q3", "Q4 (High)")
CATEGORIES = ("Abate", "Buy", "Penalty", "Sell")
AGENT_YEARS = 330 * 12
TOL = 1e-9
# Farms at or above this cropland area use the higher-propensity Beta
# adoption parameters (abm_sim_integrated.py).
LARGE_FARM_HA = 1103.65


def summary(values):
    values = np.asarray(values, dtype=float)
    return {"mean": values.mean(), "p05": np.percentile(values, 5),
            "p95": np.percentile(values, 95), "n_runs": len(values)}


def load_run(output_dir, policy, seed):
    """Agent x year arrays of one reference run."""
    path = (output_dir / f"reference_{policy}" / f"seed_{seed}"
            / "collector.pkl.gz")
    dc = load_pickle(path)
    status = dc.get_field("compliance_status")
    if status.shape != (330, 12) or list(status.index) != list(range(1, 331)):
        raise ValueError(f"Invalid status matrix in {path}")
    run = {"category": compliance_category(status.to_numpy()),
           "action": dc.get_field("selected_action").to_numpy(object)}
    if policy in MARKET:
        run["penalty"] = dc.get_field("penalty_volume_mg").to_numpy(float)
        run["bought"] = dc.get_field("credit_bought_mg").to_numpy(float)
        run["supply_mg"] = float(sum(dc.total_supply))
        run["unfilled_mg"] = float(sum(dc.unfulfilled_demand))
    return run


def run_counts(run, policy):
    """Fig. 5b totals, Table S5 per-agent statistics, and diagnostics."""
    category = run["category"]
    counts = {name: int((category == name).sum()) for name in CATEGORIES}
    if policy not in MARKET:
        return counts
    if sum(counts.values()) != AGENT_YEARS:
        raise ValueError(f"{policy}: categories do not partition agent-years")
    per_agent = (category == "Penalty").sum(axis=1)
    counts.update({
        "penalty_per_agent_mean": per_agent.mean(),
        "penalty_per_agent_median": float(np.median(per_agent)),
        "penalty_per_agent_max": int(per_agent.max()),
        "agents_with_penalty": int((per_agent >= 1).sum()),
    })
    # Diagnostics: actions chosen before clearing and penalties actually paid.
    action, paid = run["action"], run["penalty"] > TOL
    counts.update({
        "buy_action": int((action == "Buy").sum()),
        "penalty_action": int((action == "Penalty").sum()),
        "buy_no_credits": int(((category == "Penalty") & (action == "Buy")).sum()),
        "credits_bought": int((run["bought"] > TOL).sum()),
        "penalty_paid": int(paid.sum()),
        "penalty_paid_partial_buy": int((paid & (category == "Buy")).sum()),
        "penalty_paid_after_abate": int((paid & (category == "Abate")).sum()),
        "supply_mg": run["supply_mg"],
        "unfilled_mg": run["unfilled_mg"],
    })
    return counts


def mac_quartile_shares(run, mac, cropland_ha):
    """Percent of each MAC quartile's agent-years in each category;
    quartiles from this run's agent MAC (25th, 50th, 75th percentiles)."""
    quartile = pd.qcut(mac, 4, labels=QUARTILES).to_numpy()
    rows = []
    for label in QUARTILES:
        members = quartile == label
        category = run["category"][members]
        row = {"quartile": label, "n": int(members.sum()),
               "mac_min": mac[members].min(), "mac_max": mac[members].max(),
               "large_farm_pct": 100 * (cropland_ha[members]
                                        >= LARGE_FARM_HA).mean(),
               "median_cropland_ha": np.median(cropland_ha[members])}
        for name in CATEGORIES:
            row[name] = 100 * (category == name).sum() / category.size
        rows.append(row)
    return rows


def rank_correlations(run, policy, seed, mac, tn_load):
    """Spearman rho between each agent's years in a category (or with any
    penalty paid) and its MAC or 2009 baseline TN load, for one run."""
    series = {name: (run["category"] == name).sum(axis=1)
              for name in ("Abate", "Buy", "Penalty")
              if policy in MARKET or name == "Abate"}
    if policy in MARKET:
        series["Any penalty paid"] = (run["penalty"] > TOL).sum(axis=1)
    return [{"policy": policy, "seed": seed, "series": name, "versus": versus,
             "rho": spearmanr(years, values)[0]}
            for name, years in series.items()
            for versus, values in (("MAC", mac), ("2009 baseline load", tn_load))]


def build_tables(output_dir):
    from util import load_pkl

    cropland = load_pkl(ABM_ROOT / "exp7_abm" / "abm_agt_attr.pkl")[3]
    ids, area, tn_load = spatial_arrays(output_dir, cropland)
    if ids != list(range(1, 331)):
        raise ValueError("Agent order differs from the status matrices")

    per_run = {policy: [] for policy in POLICIES}
    shares, rho, yearly = [], [], []
    for seed in SEEDS:
        _, mac = validated_seed_mac(output_dir, seed, tn_load, area)
        for policy in POLICIES:
            run = load_run(output_dir, policy, seed)
            per_run[policy].append(run_counts(run, policy))
            for row in mac_quartile_shares(run, mac, area):
                shares.append({"policy": policy, "seed": seed, **row})
            rho += rank_correlations(run, policy, seed, mac, tn_load)
            for name in CATEGORIES:
                for year, n in enumerate((run["category"] == name).sum(axis=0), 1):
                    yearly.append({"policy": policy, "seed": seed,
                                   "category": name, "year": year, "agents": n})

    def stats(policy, key):
        return summary([counts[key] for counts in per_run[policy]])

    totals = pd.DataFrame([
        {"policy": policy, "category": name, **stats(policy, name)}
        for policy in POLICIES for name in CATEGORIES
        if policy in MARKET or name == "Abate"
    ])

    shares = pd.DataFrame(shares)
    s4 = []
    for (policy, quartile), group in shares.groupby(["policy", "quartile"],
                                                    sort=False):
        row = {"policy": policy, "quartile": quartile,
               "mac_min_mean": group.mac_min.mean(),
               "mac_max_mean": group.mac_max.mean(),
               "n": int(group.n.iloc[0])}
        for name in CATEGORIES:
            row.update({f"{name}_pct_{k}": v for k, v in
                        summary(group[name]).items() if k != "n_runs"})
        row.update({"large_farm_pct_mean": group.large_farm_pct.mean(),
                    "median_cropland_ha_mean": group.median_cropland_ha.mean(),
                    "n_runs": group.seed.nunique()})
        s4.append(row)
    s4 = pd.DataFrame(s4)

    s5_rows = (
        ("Penalty", "Cumulative penalty events (agent-years)", "percent"),
        ("penalty_per_agent_mean", "Mean per-agent penalty count", "difference"),
        ("penalty_per_agent_median", "Median per-agent penalty count", "difference"),
        ("penalty_per_agent_max", "Maximum penalty count", None),
        ("agents_with_penalty", "Agents with >=1 penalty", "difference"),
    )
    s5 = []
    for key, label, kind in s5_rows:
        ct, hyb = stats("Cap_Trade", key), stats("Hybrid", key)
        difference = {"percent": 100 * (ct["mean"] - hyb["mean"]) / ct["mean"],
                      "difference": ct["mean"] - hyb["mean"]}.get(kind, np.nan)
        s5.append({"metric": label, "difference_kind": kind or "none",
                   **{f"ct_{k}": v for k, v in ct.items() if k != "n_runs"},
                   **{f"hyb_{k}": v for k, v in hyb.items() if k != "n_runs"},
                   "difference": difference})
    s5 = pd.DataFrame(s5)

    diagnostics = pd.DataFrame([
        {"policy": policy, "quantity": key, **stats(policy, key)}
        for policy in MARKET for key in (
            "Sell", "buy_action", "penalty_action", "buy_no_credits",
            "credits_bought", "penalty_paid", "penalty_paid_partial_buy",
            "penalty_paid_after_abate", "supply_mg", "unfilled_mg")
    ])
    rho = pd.DataFrame(rho)
    correlations = pd.DataFrame([
        {"policy": policy, "years_in": series, "versus": versus,
         **summary(group.rho)}
        for (policy, series, versus), group in rho.groupby(
            ["policy", "series", "versus"], sort=False)
    ])
    by_year = (pd.DataFrame(yearly).groupby(["policy", "category", "year"],
                                            sort=False).agents
               .agg(mean="mean", p05=lambda x: np.percentile(x, 5),
                    p95=lambda x: np.percentile(x, 95)).reset_index())
    return totals, s4, s5, diagnostics, correlations, by_year


DIAGNOSTIC_LABELS = {
    "Sell": "Seller agent-years (not in Fig. 5)",
    "buy_action": "Buy actions chosen before market clearing",
    "penalty_action": "Penalty actions chosen before market clearing",
    "buy_no_credits": "Buy chosen, no credits received (counted as Penalty)",
    "credits_bought": "Agent-years with credits bought",
    "penalty_paid": "Agent-years with any penalty paid",
    "penalty_paid_partial_buy": "  of which Partial_Buy (counted as Buy)",
    "penalty_paid_after_abate": "  of which after Abate (counted as Abate)",
    "supply_mg": "Credit supply offered (Mg, 12-year total)",
    "unfilled_mg": "Purchase demand not filled (Mg, 12-year total)",
}


def fmt(stats, digits=0):
    mean, low, high = stats
    return f"{mean:,.{digits}f} ({low:,.{digits}f}-{high:,.{digits}f})"


def markdown(totals, s4, s5, diagnostics, correlations, by_year):
    lines = [
        "# Fig. 5 and SI Tables S4-S5: 30-run values", "",
        "Each agent-year is classified by its compliance status after the "
        "credit market clears, as in the submitted manuscript: Abate = chose "
        "to install BMPs; Buy = received at least some credits (Bought or "
        "Partial_Buy); Penalty = Penalized (chose Penalty, or chose Buy and "
        "received no credits). Values are the mean of 30 runs; the 5th-95th "
        "percentile of runs is in parentheses where shown.", "",
        "## Fig. 5b: total compliance actions (agent-years per run)", "",
        "| Action | BAU | C&T | HYB |", "|---|---|---|---|"]
    for name in ("Abate", "Buy", "Penalty"):
        cells = []
        for policy in POLICIES:
            row = totals[(totals.policy == policy) & (totals.category == name)]
            cells.append(fmt((row["mean"].iloc[0], row.p05.iloc[0],
                              row.p95.iloc[0])) if len(row) else "n/a")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")

    lines += ["", "## Table S4 (submitted layout, 30-run means)", "",
              "| Scenario | Quartile | MAC Range ($/Mg) | Abate (%) | Buy (%) | "
              "Penalty (%) | n |", "|---|---|---|---|---|---|---|"]
    for policy in ("Cap_Trade", "Hybrid", "BAU"):
        for i, row in enumerate(s4[s4.policy == policy].itertuples()):
            buy = "-" if policy == "BAU" else f"{row.Buy_pct_mean:.1f}"
            pen = "-" if policy == "BAU" else f"{row.Penalty_pct_mean:.1f}"
            lines.append(
                f"| {LABELS[policy] if i == 0 else ''} | {row.quartile} | "
                f"{row.mac_min_mean:,.0f}-{row.mac_max_mean:,.0f} | "
                f"{row.Abate_pct_mean:.1f} | {buy} | {pen} | {row.n} |")

    lines += ["", "## Table S5 (submitted layout, 30-run means)", "",
              "| Metric | C&T | HYB | Difference |", "|---|---|---|---|"]
    for row in s5.itertuples():
        digits = 0 if row.metric.startswith(("Cumulative", "Agents")) else 2
        difference = {"percent": f"{row.difference:.1f}%",
                      "difference": f"{row.difference:.{digits}f}",
                      "none": "-"}[row.difference_kind]
        lines.append(f"| {row.metric} | {row.ct_mean:,.{digits}f} | "
                     f"{row.hyb_mean:,.{digits}f} | {difference} |")
    lines += ["", "Ranges of runs for Table S5 (5th-95th percentile):", "",
              "| Metric | C&T | HYB |", "|---|---|---|"]
    for row in s5.itertuples():
        digits = 0 if row.metric.startswith(("Cumulative", "Agents")) else 2
        lines.append(f"| {row.metric} | "
                     f"{fmt((row.ct_mean, row.ct_p05, row.ct_p95), digits)} | "
                     f"{fmt((row.hyb_mean, row.hyb_p05, row.hyb_p95), digits)} |")

    lines += ["", "# Supporting diagnostics (not manuscript tables)", "",
              "## Status categories versus actions and penalties paid", "",
              "| Quantity | C&T | HYB |", "|---|---|---|"]
    for key, label in DIAGNOSTIC_LABELS.items():
        cells = []
        for policy in MARKET:
            row = diagnostics[(diagnostics.policy == policy)
                              & (diagnostics.quantity == key)].iloc[0]
            cells.append(fmt((row["mean"], row.p05, row.p95)))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    lines += ["", "## Table S4 with run ranges and farm size", "",
              "| Scenario | Quartile | Abate (%) | Buy (%) | Penalty (%) | "
              "Seller (%) | Farms >= 1,103.65 ha (%) | Median cropland (ha) |",
              "|---|---|---|---|---|---|---|---|"]
    for row in s4.itertuples():
        cells = [fmt((getattr(row, f"{n}_pct_mean"), getattr(row, f"{n}_pct_p05"),
                      getattr(row, f"{n}_pct_p95")), 1) for n in CATEGORIES]
        lines.append(f"| {LABELS[row.policy]} | {row.quartile} | "
                     + " | ".join(cells)
                     + f" | {row.large_farm_pct_mean:.0f} | "
                       f"{row.median_cropland_ha_mean:,.0f} |")

    lines += ["", "## Rank correlation of agent years with MAC and 2009 "
              "baseline TN load", "",
              "Spearman rho across the 330 agents within each run (each run's "
              "own MAC), summarized over the 30 runs as mean (5th, 95th).", "",
              "| Design | Years in | vs MAC | vs 2009 baseline load |",
              "|---|---|---|---|"]
    for (policy, series), group in correlations.groupby(
            ["policy", "years_in"], sort=False):
        cells = [f"{r['mean']:+.2f} ({r.p05:+.2f}, {r.p95:+.2f})"
                 for _, r in group.iterrows()]
        lines.append(f"| {LABELS[policy]} | {series} | " + " | ".join(cells) + " |")

    lines += ["", "## Agents in each category by policy year (30-run mean)",
              "", "| Design | Category | " + " | ".join(str(y) for y in range(1, 13))
              + " |", "|---|---|" + "---|" * 12]
    for (policy, category), group in by_year.groupby(["policy", "category"],
                                                     sort=False):
        if group["mean"].sum() == 0:
            continue
        lines.append(f"| {LABELS[policy]} | {category} | "
                     + " | ".join(f"{v:.0f}" for v in group["mean"]) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    totals, s4, s5, diagnostics, correlations, by_year = build_tables(
        args.output_dir)
    out = args.output_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    # Remove the earlier action-based versions of these tables.
    for stale in ("compliance_actions_by_policy.csv",
                  "si_table_s4_mac_quartile_actions.csv",
                  "mac_rank_correlation.csv", "compliance_actions_by_year.csv"):
        (out / stale).unlink(missing_ok=True)
    totals.to_csv(out / "fig5_compliance_totals.csv", index=False)
    s4.to_csv(out / "si_table_s4_mac_quartile.csv", index=False)
    s5.to_csv(out / "si_table_s5_penalty_reduction.csv", index=False)
    diagnostics.to_csv(out / "compliance_diagnostics_settlement.csv", index=False)
    correlations.to_csv(out / "compliance_diagnostics_rank_correlation.csv",
                        index=False)
    by_year.to_csv(out / "compliance_diagnostics_by_year.csv", index=False)
    (out / "fig5_compliance_tables.md").write_text(
        markdown(totals, s4, s5, diagnostics, correlations, by_year))
    print(out / "fig5_compliance_tables.md")


if __name__ == "__main__":
    main()
