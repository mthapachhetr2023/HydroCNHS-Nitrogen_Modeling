"""Build Q-learning diagnostics and validation outputs for the reference runs."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .run_matrix import load_pickle
from . import journal_style


POLICIES = ("Cap_Trade", "Hybrid")
LABELS = {"Cap_Trade": "C&T", "Hybrid": "HYB"}
DECISION_COLORS = {
    ("Cap_Trade", "exploration"): "#e69f00",
    ("Cap_Trade", "greedy"): "#0072b2",
    ("Hybrid", "exploration"): "#d55e00",
    ("Hybrid", "greedy"): "#009e73",
}
POLICY_COLORS = {"Cap_Trade": "#0072b2", "Hybrid": "#d55e00"}
ACTION_COLORS = {"Abate": "#60b96e", "Buy": "#63a9d2",
                 "Penalty": "#fa6046"}


def collect(output_dir):
    yearly = []
    summary = []
    for policy in POLICIES:
        source_counts = {"exploration": 0, "greedy": 0}
        action_counts = {action: 0 for action in ACTION_COLORS}
        zero_unit_abate = 0
        no_capacity_status = 0
        td_by_year = []
        for path in sorted((output_dir / f"reference_{policy}").glob(
                "seed_*/collector.pkl.gz")):
            dc = load_pickle(path)
            source = dc.q_choice_source.to_numpy(object)
            actions = dc.selected_action.to_numpy(object)
            units = dc.new_bmp_units.to_numpy(float)
            statuses = dc.compliance_status.to_numpy(object)
            for year in range(source.shape[1]):
                values = source[:, year]
                selected = actions[:, year]
                q_mask = np.isin(values, ("exploration", "greedy"))
                total = int(q_mask.sum())
                row = {
                    "policy": policy,
                    "seed": int(path.parent.name.split("_")[1]),
                    "year": year + 1,
                    "q_decisions": total,
                    "exploration": int((values == "exploration").sum()),
                    "greedy": int((values == "greedy").sum()),
                    "exploration_share": (
                        float((values == "exploration").sum() / total)
                        if total else np.nan
                    ),
                    "greedy_share": (
                        float((values == "greedy").sum() / total)
                        if total else np.nan
                    ),
                    "td_error": float(dc.mean_abs_td_error[year]),
                }
                yearly.append(row)
            for action in ACTION_COLORS:
                action_counts[action] += int((actions == action).sum())
            source_counts["exploration"] += int(
                (source == "exploration").sum())
            source_counts["greedy"] += int((source == "greedy").sum())
            zero_unit_abate += int(
                ((actions == "Abate") & (units <= 1e-9)).sum())
            no_capacity_status += sum(
                str(status).startswith("No_BMP_Capacity")
                for status in statuses.ravel()
            )
            td_by_year.append(np.asarray(dc.mean_abs_td_error, dtype=float))
        total_q = sum(source_counts.values())
        summary.extend([
            {"policy": policy, "metric": "exploration_share",
             "value": source_counts["exploration"] / total_q},
            {"policy": policy, "metric": "greedy_share",
             "value": source_counts["greedy"] / total_q},
            {"policy": policy, "metric": "zero_unit_abate",
             "value": zero_unit_abate},
            {"policy": policy, "metric": "no_capacity_status",
             "value": no_capacity_status},
            *({"policy": policy, "metric": f"action_{action.lower()}",
               "value": count} for action, count in action_counts.items()),
        ])
    return pd.DataFrame(yearly), pd.DataFrame(summary)


def make_figure(yearly, summary, output_dir):
    journal_style.apply_style()
    fig = plt.figure(figsize=(journal_style.FULL_PAGE, 5.2))
    grid = fig.add_gridspec(2, 2, height_ratios=(1.0, 0.78),
                            hspace=0.42, wspace=0.28)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]),
            fig.add_subplot(grid[1, :])]
    years = np.arange(1, 13)
    for policy, linestyle, marker in (
        ("Cap_Trade", "-", "o"), ("Hybrid", "--", "s")
    ):
        data = yearly[yearly.policy == policy]
        grouped = data.groupby("year")
        for source, color, label in (
            ("exploration", DECISION_COLORS[(policy, "exploration")],
             "Exploration"),
            ("greedy", DECISION_COLORS[(policy, "greedy")], "Greedy"),
        ):
            q05 = grouped[f"{source}_share"].quantile(0.05)
            q95 = grouped[f"{source}_share"].quantile(0.95)
            axes[0].plot(
                years, grouped[f"{source}_share"].mean(),
                color=color, linestyle=linestyle,
                marker=marker, label=f"{LABELS[policy]} {label}",
            )
            axes[0].fill_between(
                years, q05, q95, color=color, alpha=0.10, linewidth=0,
            )

        td = grouped.td_error
        axes[1].plot(
            years, td.mean() / 1e5, color=POLICY_COLORS[policy],
            linestyle=linestyle,
            marker=marker, label=LABELS[policy],
        )
        axes[1].fill_between(
            years, td.quantile(0.05) / 1e5, td.quantile(0.95) / 1e5,
            color=POLICY_COLORS[policy], alpha=0.10, linewidth=0,
        )
    axes[0].set_ylabel("Share of Q-learning decisions")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("(a) Exploration and exploitation")
    axes[0].legend(
        ncol=2, loc="center", framealpha=0.85, borderpad=0.35,
        labelspacing=0.25, columnspacing=0.8, handlelength=1.5,
    )
    axes[1].set_ylabel(r"Mean absolute TD update ($\times 10^5$)")
    axes[1].set_title("(b) Temporal-difference updates")
    axes[1].legend()

    positions = np.arange(len(POLICIES))
    bottom = np.zeros(len(POLICIES))
    for action in ACTION_COLORS:
        values = np.array([
            summary[(summary.policy == policy)
                    & (summary.metric == f"action_{action.lower()}")].value.iloc[0]
            for policy in POLICIES
        ])
        totals = np.array([
            summary[(summary.policy == policy)
                    & (summary.metric.str.startswith("action_"))].value.sum()
            for policy in POLICIES
        ])
        values = 100 * values / totals
        axes[2].barh(
            positions, values, left=bottom, color=ACTION_COLORS[action],
            label="Adopt" if action == "Abate" else action,
        )
        bottom += values
    axes[2].set_yticks(positions, [LABELS[p] for p in POLICIES])
    axes[2].set_xlabel("Share of primary actions (%)")
    axes[2].set_xlim(0, 100)
    axes[2].set_title("(c) Primary action mix")
    axes[2].legend()
    for ax in axes[:2]:
        ax.set_xlabel("Simulation year")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[2].grid(axis="x", alpha=0.25)
    axes[2].set_axisbelow(True)
    path = output_dir / "Fig_Diagnostics_Validation.png"
    journal_style.save(fig, path)
    return path


def make_learning_figure(yearly, output_dir):
    """Create a two-panel learning figure with run-level 5th-95th bands."""
    journal_style.apply_style()
    fig, axes = plt.subplots(
        1, 2, figsize=(journal_style.FULL_PAGE, 3.2),
        sharex=True,
    )
    fig.subplots_adjust(left=0.14, right=0.995, bottom=0.18, top=0.88,
                        wspace=0.28)
    years = np.arange(1, 13)
    policy_styles = {
        "Cap_Trade": ("#e69f00", "-", "o"),
        "Hybrid": ("#009e73", "-", "D"),
    }
    for policy in POLICIES:
        data = yearly[yearly.policy == policy].groupby("year")
        color, linestyle, marker = policy_styles[policy]
        td = data.td_error
        axes[0].plot(
            years, td.mean(), color=color, linestyle=linestyle,
            marker=marker, label=LABELS[policy],
        )
        axes[0].fill_between(
            years, td.quantile(0.05), td.quantile(0.95),
            color=color, alpha=0.18, linewidth=0,
        )
        greedy = data.greedy_share
        axes[1].plot(
            years, greedy.mean() * 100, color=color, linestyle=linestyle,
            marker=marker, label=LABELS[policy],
        )
        axes[1].fill_between(
            years, greedy.quantile(0.05) * 100, greedy.quantile(0.95) * 100,
            color=color, alpha=0.18, linewidth=0,
        )
    axes[0].set_title("(a) Temporal-difference updates")
    axes[0].set_ylabel("Mean absolute TD update")
    axes[1].set_title("(b) Greedy action share")
    axes[1].set_ylabel("Greedy decisions (%)")
    axes[1].set_ylim(0, 100)
    for ax in axes:
        ax.set_xlabel("Simulation year")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend()
    path = output_dir / "Fig_Learning_Diagnostics.png"
    journal_style.save(fig, path)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    yearly, summary = collect(args.input_dir)
    yearly.to_csv(args.output_dir / "diagnostics_by_year.csv", index=False)
    summary.to_csv(args.output_dir / "diagnostics_summary.csv", index=False)
    print(make_figure(yearly, summary, args.output_dir))
    print(make_learning_figure(yearly, args.output_dir))


if __name__ == "__main__":
    main()
