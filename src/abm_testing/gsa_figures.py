"""
gsa_figures.py

Figures for the total-cost Sobol global sensitivity analyses.

- Fig7_GSA_TN.png: main-text Fig. 7. Total-order indices (bars, 95% CI)
  for mean annual TN reduction, by policy.
- FigS_GSA_heatmap.png: SI. Total-order indices for every parameter and
  output, by policy.
- FigS_GSA_Qlearning.png: SI. Q-learning parameters across all outputs for
  Cap-and-Trade and Hybrid.

Figures are drawn at the Journal of Hydrology printed width (190 mm, 300 dpi)
and saved as PNG and vector PDF (revision_experiments/journal_style.py).

Run: python gsa_figures.py [--analysis fixed-target]
The default analysis (fixed-target-penalty) is the one shown in Fig. 7.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from revision_experiments.journal_style import FULL_PAGE, apply_style, save

PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIRS = {
    "fixed-target-penalty": PROJECT_DIR / "sensitivity_results_fixed_target_penalty_total_cost",
    "target-varied": PROJECT_DIR / "sensitivity_results_total_cost",
    "fixed-target": PROJECT_DIR / "sensitivity_results_fixed_target_total_cost",
}

POLICIES = ["BAU", "Cap_Trade", "Hybrid"]
POLICY_TITLES = {"BAU": "BAU", "Cap_Trade": "Cap-and-Trade", "Hybrid": "Hybrid"}
POLICY_SHORT = {"BAU": "BAU", "Cap_Trade": "C&T", "Hybrid": "HYB"}

# Fixed parameter order, grouped by family, so panels can be compared.
PARAMS = [
    ("a", "Social influence weight", "Social"),
    ("final_target_reduction", "Reduction target", "Policy"),
    ("penalty_multiplier", "Penalty multiplier", "Policy"),
    ("subsidy_rate", "Cost-share rate", "Policy"),
    ("epsilon", "Exploration rate (ε)", "Q-learning"),
    ("learning_rate", "Learning rate", "Q-learning"),
    ("discount_factor", "Discount factor", "Q-learning"),
]
PARAM_LABEL = {p: label for p, label, _ in PARAMS}
PARAM_FAMILY = {p: fam for p, _, fam in PARAMS}
Q_PARAMS = ["epsilon", "learning_rate", "discount_factor"]

# Categorical slots 1-3 of the reference palette (validated all-pairs).
FAMILY_COLOR = {"Social": "#2a78d6", "Policy": "#eb6834", "Q-learning": "#1baf7a"}
FAMILY_LABEL = {"Social": "Social influence", "Policy": "Policy design",
                "Q-learning": "Q-learning"}

OUTPUTS = [
    ("mean_annual_tn_reduction_pct", "Mean annual\nTN reduction\n(%)"),
    ("final_year_tn_reduction_pct", "12th-year\nTN reduction\n(%)"),
    ("mean_adoption_pct", "Mean BMP\nadoption (%)"),
    ("resource_cost_musd", "Resource\ncost"),
    ("resource_cost_per_pct_point_musd", "Resource cost per\npercentage point"),
    ("penalties_musd", "Penalties"),
    ("subsidies_musd", "Subsidies"),
]

INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#dddddd"


def set_style():
    # Journal of Hydrology printed size and type (journal_style.py).
    apply_style()
    plt.rcParams.update({
        "axes.titleweight": "bold",
        "axes.edgecolor": INK_2,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    })


def load_indices(results_dir):
    frames = []
    for policy in POLICIES:
        path = results_dir / policy / "sobol_indices.csv"
        if not path.exists():
            path = results_dir / "annual" / policy / "sobol_indices.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}; run sobol_sensitivity_analysis.py")
        df = pd.read_csv(path)
        df["policy"] = policy
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def policy_params(indices, policy):
    present = set(indices.loc[indices.policy == policy, "parameter"])
    return [p for p, _, _ in PARAMS if p in present]


def sobol_bars(ax, rows, y_labels, colors, n_slots=None, values=True, y=None,
               first_order=True):
    """Horizontal total-order bars with CI, first-order diamonds (optional),
    and total-order values; rows are top-aligned in n_slots positions unless
    explicit y positions are given."""
    n_slots = n_slots or len(rows)
    if y is None:
        y = n_slots - 1 - np.arange(len(rows))
    ax.barh(y, rows["ST"], height=0.62, color=colors, edgecolor="white",
            linewidth=0.8, zorder=2)
    ax.errorbar(rows["ST"], y, xerr=rows["ST_conf"], fmt="none",
                ecolor=INK_2, elinewidth=0.8, capsize=2, zorder=3)
    if first_order:
        ax.scatter(rows["S1"], y, marker="D", s=24, facecolor="white",
                   edgecolor=INK, linewidth=0.8, zorder=4)
    if values:
        for yi, st, conf in zip(y, rows["ST"], rows["ST_conf"]):
            ax.text(max(st + conf, 0) + 0.06, yi, f"{st:.2f}", va="center",
                    ha="left", fontsize=9, color=INK_2)
    ax.set_yticks(y, y_labels)
    ax.set_ylim(-0.6, n_slots - 0.4)
    ax.set_xlim(-0.05, 1.32)
    ax.axvline(0, color=INK_2, linewidth=0.6)
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)


def figure_7(indices, figure_dir):
    """Main-text Fig. 7: total-order indices for mean annual TN reduction,
    by policy. All panels share the fixed parameter rows, labeled once on
    the left. Only total-order indices are shown; first-order indices remain
    available in sobol_indices.csv."""
    output = "mean_annual_tn_reduction_pct"
    # Omit parameters fixed in every policy, while retaining shared rows for
    # parameters varied in at least one policy.
    present = set(indices.loc[indices.output == output, "parameter"])
    displayed = [entry for entry in PARAMS if entry[0] in present]
    slots = {p: len(displayed) - 1 - i for i, (p, _, _) in enumerate(displayed)}
    fig, axes = plt.subplots(1, 3, figsize=(FULL_PAGE, 3.6), sharey=True,
                             constrained_layout=True)
    for ax, policy, letter in zip(axes, POLICIES, "abc"):
        params = policy_params(indices, policy)
        rows = (indices[(indices.policy == policy) & (indices.output == output)]
                .set_index("parameter").loc[params].reset_index())
        colors = [FAMILY_COLOR[PARAM_FAMILY[p]] for p in params]
        sobol_bars(ax, rows, [PARAM_LABEL[p] for p in params], colors,
                   n_slots=len(displayed), y=[slots[p] for p in params],
                   first_order=False)
        for p, _, _ in displayed:
            if p not in params:
                ax.text(0.03, slots[p], "not varied", va="center", ha="left",
                        fontsize=9, style="italic", color=INK_2)
        ax.set_title(f"({letter}) {POLICY_TITLES[policy]}", loc="left")
        ax.set_xlabel(r"Sobol total-order index ($S_T$)")
    axes[0].set_yticks([slots[p] for p, _, _ in displayed],
                       [label for _, label, _ in displayed])
    handles = [Patch(facecolor=FAMILY_COLOR[f], label=FAMILY_LABEL[f])
               for f in FAMILY_COLOR]
    handles.append(axes[0].errorbar([], [], xerr=[], fmt="none", ecolor=INK_2,
                                    elinewidth=0.8, capsize=2,
                                    label="95% confidence interval"))
    fig.legend(handles=handles, loc="outside upper center", ncol=4,
               frameon=False)
    path = save(fig, figure_dir / "Fig7_GSA_TN")
    return path


def figure_heatmap(indices, figure_dir):
    """SI: total-order indices, every parameter x output, by policy."""
    n_rows = [len(policy_params(indices, p)) for p in POLICIES]
    fig, axes = plt.subplots(
        3, 1, figsize=(FULL_PAGE, 7.6), constrained_layout=True,
        gridspec_kw={"height_ratios": n_rows},
    )
    cmap = plt.get_cmap("Blues")
    for ax, policy, letter in zip(axes, POLICIES, "abc"):
        params = policy_params(indices, policy)
        sub = indices[indices.policy == policy]
        grid = np.full((len(params), len(OUTPUTS)), np.nan)
        for i, p in enumerate(params):
            for j, (o, _) in enumerate(OUTPUTS):
                hit = sub[(sub.parameter == p) & (sub.output == o)]
                if len(hit):
                    grid[i, j] = hit["ST"].iloc[0]
        shown = np.clip(grid, 0, 1)
        ax.imshow(np.ma.masked_invalid(shown), cmap=cmap, vmin=0, vmax=1,
                  aspect="auto")
        for i in range(len(params)):
            for j in range(len(OUTPUTS)):
                if np.isnan(grid[i, j]):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                               facecolor="#f2f2f0",
                                               edgecolor="white", hatch="//",
                                               linewidth=0))
                    ax.text(j, i, "n/a", ha="center", va="center",
                            color=INK_2, fontsize=9)
                else:
                    value = grid[i, j]
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                            fontsize=9,
                            color="white" if value > 0.55 else INK)
        ax.set_xticks(np.arange(len(OUTPUTS)),
                      [label for _, label in OUTPUTS] if letter == "c"
                      else [""] * len(OUTPUTS))
        ax.set_yticks(np.arange(len(params)), [PARAM_LABEL[p] for p in params])
        for tick, p in zip(ax.get_yticklabels(), params):
            tick.set_color(INK)
        ax.set_xticks(np.arange(len(OUTPUTS) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(params) + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="minor", length=0)
        ax.set_title(f"({letter}) {POLICY_TITLES[policy]}", loc="left")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02)
    cbar.set_label(r"Total-order Sobol index ($S_T$)")
    return save(fig, figure_dir / "FigS_GSA_heatmap")


def figure_qlearning(indices, figure_dir):
    """SI: Q-learning parameters across all outputs, C&T and HYB."""
    policies = ["Cap_Trade", "Hybrid"]
    outputs = [o for o, _ in OUTPUTS]
    fig, axes = plt.subplots(2, 3, figsize=(FULL_PAGE, 6.4), sharex=True,
                             constrained_layout=True)
    letters = iter("abcdef")
    for r, policy in enumerate(policies):
        sub = indices[indices.policy == policy]
        for c, param in enumerate(Q_PARAMS):
            ax = axes[r, c]
            rows = (sub[sub.parameter == param].set_index("output")
                    .reindex(outputs).reset_index())
            rows[["S1", "ST", "ST_conf"]] = rows[["S1", "ST", "ST_conf"]].fillna(0)
            # Two-line output labels keep the label column narrow; the
            # heatmap's three-line TN labels would overlap on this axis.
            sobol_bars(ax, rows, [dict(OUTPUTS)[o].replace("\n(%)", " (%)")
                                  for o in outputs]
                       if c == 0 else [""] * len(outputs),
                       [FAMILY_COLOR["Q-learning"]] * len(outputs))
            ax.set_title(f"({next(letters)}) {POLICY_SHORT[policy]}: "
                         f"{PARAM_LABEL[param].lower()}", loc="left")
            if r == 1:
                ax.set_xlabel("Sobol index")
    handles = [
        Patch(facecolor=FAMILY_COLOR["Q-learning"],
              label=r"Total-order index ($S_T$, 95% CI)"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white",
               markeredgecolor=INK, markersize=5, label=r"First-order index ($S_1$)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=2,
               frameon=False)
    return save(fig, figure_dir / "FigS_GSA_Qlearning")


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", choices=RESULTS_DIRS, default="fixed-target-penalty")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="Override the selected analysis input directory")
    parser.add_argument("--figure-dir", type=Path, default=None,
                        help="Override the output directory (default: RESULTS_DIR/figures)")
    args = parser.parse_args()
    results_dir = args.results_dir or RESULTS_DIRS[args.analysis]
    figure_dir = args.figure_dir or results_dir / "figures"
    set_style()
    indices = load_indices(results_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    for path in (figure_7(indices, figure_dir),
                 figure_heatmap(indices, figure_dir),
                 figure_qlearning(indices, figure_dir)):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
