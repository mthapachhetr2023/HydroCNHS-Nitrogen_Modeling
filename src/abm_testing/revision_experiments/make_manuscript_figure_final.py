"""Create PNG figures from the validated 30-seed reviewer runs.

Figures are drawn at their printed width (journal_style.py).

From abm_testing, after the validated run matrix finishes:
    MPLBACKEND=Agg python -m revision_experiments.make_manuscript_figure_final
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

# IDE Run buttons execute this file by path, so Python does not automatically
# assign the revision_experiments package context required by relative imports.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "revision_experiments"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .config import POLICIES, SEEDS
from .journal_style import DPI, FONT_MIN, FULL_PAGE, apply_style, check_figure
from .run_matrix import load_pickle

DEFAULT_FIGURE_OUTPUT = Path(__file__).resolve().parent / "outputs"


COLORS = {
    "BAU": "#0072B2",
    "Cap_Trade": "#D55E00",
    "Hybrid": "#009E73",
}
# Policy names as written in the manuscript.
LABELS = {"BAU": "BAU", "Cap_Trade": "C&T", "Hybrid": "HYB"}
SHORT_LABELS = LABELS
# Figure text for compliance categories; the "Abate" key is kept internally
# because compliance_actions.py (Tables S4-S5) matches on it.
ACTION_LABELS = {"Abate": "Adopt", "Buy": "Buy", "Penalty": "Penalty"}
YEARS = np.arange(2010, 2022)
SIM_YEARS = np.arange(12)
# Thin edges of the 5th-95th percentile bands and whiskers.
EDGE = dict(linewidth=0.6, linestyle=(0, (3, 2)))
WHISKER = dict(fmt="none", ecolor="#444444", elinewidth=0.6, capsize=1.5)


def set_style():
    # Journal of Hydrology sizes: figures are drawn at their printed width.
    apply_style()
    plt.rcParams.update(
        {
            "axes.spines.top": True,
            "axes.spines.right": True,
        }
    )


def style_axis(ax, *, x_label=False):
    ax.set_xlim(-0.48, 11.48)
    # Simulation years are labeled 1-12 so the final year reads as year 12.
    ax.set_xticks(SIM_YEARS, SIM_YEARS + 1)
    ax.grid(color="#dddddd", linestyle="--", linewidth=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    if x_label:
        ax.set_xlabel("Simulation year")


def panel_label(ax, label):
    ax.text(
        0.0,
        1.02,
        label,
        transform=ax.transAxes,
        fontsize=11,
        fontweight="bold",
        va="bottom",
    )


def save_figure(fig, output_dir, stem):
    path = (Path(output_dir) / stem).with_suffix("")
    check_figure(fig)
    fig.savefig(path.with_suffix(".png"), dpi=DPI, facecolor="white")
    plt.close(fig)
    return path.with_suffix(".png")


def annual_metric(trajectories, case, metric, band="ci"):
    """Annual 30-seed mean with either the 95% bootstrap interval of the
    mean (band="ci") or the 5th-95th percentile range of runs (band="pct")."""
    subset = trajectories[
        (trajectories.case == case) & (trajectories.metric == metric)
    ].sort_values("year")
    if list(subset.year) != list(YEARS) or not (subset.n == 30).all():
        raise ValueError(f"Incomplete 30-seed annual series: {case}, {metric}")
    low, high = {"ci": ("ci95_low", "ci95_high"), "pct": ("p05", "p95")}[band]
    return tuple(subset[column].to_numpy(float) for column in ("mean", low, high))


def run_spread(matrix):
    """30-run mean and 5th-95th percentile for each year (columns)."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape[0] != len(SEEDS):
        raise ValueError("Expected one row per stochastic run")
    return (
        matrix.mean(axis=0),
        np.percentile(matrix, 5, axis=0),
        np.percentile(matrix, 95, axis=0),
    )


def figure_3(trajectories, output_dir):
    # Grouped adoption bars and TN lines, as in the submitted Fig. 3. Bands
    # and whiskers show the 5th-95th percentile range of the 30 runs.
    fig, ax = plt.subplots(figsize=(FULL_PAGE, 4.4), constrained_layout=True)
    twin = ax.twinx()
    bars, lines = [], []
    markers = {"BAU": "s", "Cap_Trade": "^", "Hybrid": "D"}
    for index, policy in enumerate(POLICIES):
        case = f"reference_{policy}"
        adoption, a_low, a_high = annual_metric(
            trajectories, case, "adoption_rate", band="pct"
        )
        x = SIM_YEARS + (index - 1) * 0.25
        bar = ax.bar(
            x,
            adoption * 100,
            width=0.25,
            alpha=0.45,
            color=COLORS[policy],
            edgecolor=COLORS[policy],
            linewidth=0.5,
            label=f"{LABELS[policy]} adoption",
        )
        ax.errorbar(
            x,
            adoption * 100,
            yerr=[(adoption - a_low) * 100, (a_high - adoption) * 100],
            zorder=3,
            **WHISKER,
        )
        bars.append(bar)
        reduced, low, high = annual_metric(
            trajectories, case, "tn_reduction_pct", band="pct"
        )
        twin.fill_between(
            SIM_YEARS,
            low,
            high,
            color=COLORS[policy],
            alpha=0.22,
            linewidth=0,
            zorder=2,
        )
        for edge in (low, high):
            twin.plot(
                SIM_YEARS, edge, color=COLORS[policy], alpha=0.9, zorder=3, **EDGE
            )
        (line,) = twin.plot(
            SIM_YEARS,
            reduced,
            marker=markers[policy],
            color=COLORS[policy],
            label=f"{LABELS[policy]} TN reduction",
            zorder=4,
        )
        lines.append(line)
    ax.set_ylabel("BMP adoption rate (%)")
    ax.set_xlabel("Simulation year")
    ax.set_ylim(0, 110)
    twin.set_ylabel("TN reduction (%)")
    twin.set_ylim(bottom=0)
    style_axis(ax)
    band = plt.Rectangle(
        (0, 0),
        1,
        1,
        facecolor="#999999",
        alpha=0.35,
        edgecolor="#555555",
        linestyle=(0, (3, 2)),
    )
    fig.legend(
        bars + lines + [band],
        [h.get_label() for h in bars + lines] + ["5th-95th percentile of 30 runs"],
        loc="outside upper center",
        ncol=3,
        frameon=False,
    )
    save_figure(fig, output_dir, "Fig3_30seed_BMP_TN")


def market_panel(output_dir):
    paths = {
        policy: [
            output_dir / f"reference_{policy}" / f"seed_{seed}" / "collector.pkl.gz"
            for seed in SEEDS
        ]
        for policy in ("Cap_Trade", "Hybrid")
    }
    records = {}
    fields = ("credit_price", "market_volume", "num_buyers", "num_sellers")
    for policy, collector_paths in paths.items():
        arrays = {field: [] for field in fields}
        for path in collector_paths:
            dc = load_pickle(path)
            for field in fields:
                values = np.asarray(getattr(dc, field), dtype=float)
                if len(values) != 12:
                    raise ValueError(f"Wrong market series length in {path}")
                arrays[field].append(values)
        records[policy] = {
            field: np.stack(sequences) for field, sequences in arrays.items()
        }
    return records


# Fig. 6 panel titles; panel (b) counts agents submitting orders.
FIG6_TITLES = (
    "Credit price and trading volume",
    "Market participation",
)


def figure_6(records, output_dir):
    fig, axes = plt.subplots(
        2, 1, figsize=(FULL_PAGE, 6.2), sharex=True, constrained_layout=True
    )
    top, bottom = axes
    volume_axis = top.twinx()
    handles = []
    for index, policy in enumerate(("Cap_Trade", "Hybrid")):
        color = COLORS[policy]
        marker = "^" if index == 0 else "D"
        linestyle = "-" if index == 0 else "--"
        price = records[policy]["credit_price"]
        volume = records[policy]["market_volume"]
        participants = records[policy]["num_buyers"] + records[policy]["num_sellers"]
        # Mean with the 5th-95th percentile range of the 30 runs.
        pest = np.column_stack(run_spread(price))
        vest = np.column_stack(run_spread(volume))
        lest = np.column_stack(run_spread(participants))
        pmean, vmean, lmean = pest[:, 0], vest[:, 0], lest[:, 0]
        bar = volume_axis.bar(
            SIM_YEARS + (index - 0.5) * 0.35,
            vmean,
            width=0.35,
            alpha=0.35,
            color=color,
            edgecolor=color,
            linewidth=0.5,
            label=f"{LABELS[policy]} volume",
        )
        (line,) = top.plot(
            SIM_YEARS,
            pmean,
            marker=marker,
            linestyle=linestyle,
            color=color,
            label=f"{LABELS[policy]} price",
            zorder=5,
        )
        top.fill_between(
            SIM_YEARS, pest[:, 1], pest[:, 2], color=color, alpha=0.12, linewidth=0
        )
        for edge in (pest[:, 1], pest[:, 2]):
            top.plot(SIM_YEARS, edge, color=color, **EDGE)
        volume_axis.errorbar(
            SIM_YEARS + (index - 0.5) * 0.35,
            vmean,
            yerr=[vmean - vest[:, 1], vest[:, 2] - vmean],
            **WHISKER,
        )
        (lline,) = bottom.plot(
            SIM_YEARS,
            lmean,
            marker=marker,
            linestyle=linestyle,
            color=color,
            label=LABELS[policy],
        )
        bottom.fill_between(
            SIM_YEARS, lest[:, 1], lest[:, 2], color=color, alpha=0.18, linewidth=0
        )
        for edge in (lest[:, 1], lest[:, 2]):
            bottom.plot(SIM_YEARS, edge, color=color, **EDGE)
        handles.extend([line, bar])
    top.set_ylabel("Credit price ($/Mg TN)")
    volume_axis.set_ylabel("Volume traded (Mg)")
    band = plt.Rectangle(
        (0, 0),
        1,
        1,
        facecolor="#999999",
        alpha=0.35,
        edgecolor="#555555",
        linestyle=(0, (3, 2)),
        label="5th-95th percentile of 30 runs",
    )
    fig.legend(
        handles=handles + [band], loc="outside upper center", ncol=3, frameon=False
    )
    bottom.set_ylabel("Agents submitting buy or sell orders\n(number of agents)")
    bottom.set_xlabel("Simulation year")
    bottom.legend(loc="upper right", framealpha=0.95, edgecolor="black")
    for ax, label, title in zip(axes, ("(a)", "(b)"), FIG6_TITLES):
        style_axis(ax)
        panel_label(ax, label)
        ax.set_title(title, fontweight="bold")
        for spine in ax.spines.values():
            spine.set_visible(True)
    volume_axis.set_ylim(bottom=0)
    save_figure(fig, output_dir, "Fig6_30seed_Credit_Market")


def resource_cost_matrix(output_dir, policy):
    rows = []
    for seed in SEEDS:
        path = output_dir / f"reference_{policy}" / f"seed_{seed}" / "annual.csv"
        annual = pd.read_csv(path)
        if list(annual.year) != list(YEARS):
            raise ValueError(f"Wrong cost years in {path}")
        annual_resource = (
            annual.bmp_cost_usd + annual.admin_cost_usd + annual.transaction_cost_usd
        ).to_numpy(float) / 1e6
        rows.append(annual_resource)
    return np.stack(rows)


def figure_s5(output_dir, figure_dir):
    fig, axes = plt.subplots(1, 2, figsize=(FULL_PAGE, 3.4), constrained_layout=True)
    for policy in POLICIES:
        annual = resource_cost_matrix(output_dir, policy)
        cumulative = np.cumsum(annual, axis=1)
        reductions = []
        for seed in SEEDS:
            annual_run = pd.read_csv(
                output_dir / f"reference_{policy}" / f"seed_{seed}" / "annual.csv"
            )
            # Outlet TN avoided relative to the no-new-BMP baseline, in Mg.
            reductions.append(np.cumsum(annual_run.tn_reduced_mg.to_numpy(float)))
        reductions = np.asarray(reductions)
        if not np.isfinite(reductions).all() or (reductions <= 0).any():
            raise ValueError(f"Non-positive cumulative TN reduction for {policy}")
        ratio = np.divide(
            cumulative * 1e6,
            reductions,
        )
        for ax, matrix in ((axes[0], cumulative), (axes[1], ratio)):
            estimates = np.column_stack(run_spread(matrix))
            ax.plot(
                SIM_YEARS,
                estimates[:, 0],
                color=COLORS[policy],
                linestyle={"BAU": "-", "Cap_Trade": "--", "Hybrid": ":"}[policy],
                marker={"BAU": "o", "Cap_Trade": "x", "Hybrid": "s"}[policy],
                markersize=3.5,
                label=LABELS[policy],
            )
            ax.fill_between(
                SIM_YEARS,
                estimates[:, 1],
                estimates[:, 2],
                color=COLORS[policy],
                alpha=0.18,
                linewidth=0,
            )
    axes[0].set_ylabel("Cumulative resource cost ($ million)")
    axes[1].set_ylabel(
        "Cumulative resource cost per\nMg TN reduced ($/Mg TN; log scale)"
    )
    axes[1].set_yscale("log")
    for index, ax in enumerate(axes):
        if index == 0:
            ax.set_ylim(bottom=0)
        ax.legend(
            loc="upper left" if index == 0 else "upper right",
            framealpha=0.95,
            edgecolor="black",
        )
        panel_label(ax, f"({chr(ord('a') + index)})")
        style_axis(ax)
        ax.set_xlabel("Simulation year")
    save_figure(fig, figure_dir, "FigS8_30seed_Resource_Cost")


def compliance_category(status):
    """Group each agent-year's compliance status after market clearing, as
    in the submitted Fig. 5 and Tables S4-S5: Abate = the agent chose to
    install BMPs (Abated, including the corrected model's Abated_* and
    No_BMP_Capacity_* variants that also settled a residual deficit);
    Buy = Bought or Partial_Buy (received at least some credits);
    Penalty = Penalized (chose Penalty, or chose Buy and received no
    credits); Sell = Sold; "" = no action (BAU non-adoption)."""
    status = np.asarray(status, dtype=str)
    category = np.full(status.shape, "", dtype=object)
    abate = np.char.startswith(status, "Abated")
    category[abate] = "Abate"
    category[np.isin(status, ("Bought", "Partial_Buy"))] = "Buy"
    category[status == "Penalized"] = "Penalty"
    category[status == "Sold"] = "Sell"
    known = abate | np.isin(
        status, ("Bought", "Partial_Buy", "Penalized", "Sold", "Non_Compliant")
    )
    if not known.all():
        raise ValueError(f"Unmapped compliance status: {set(status[~known])}")
    return category.astype(str)


def reference_agent_records(output_dir):
    """Each agent's compliance category (compliance_category) for every
    reference seed: array of shape (seeds, 330 agents, 12 years)."""
    records = {}
    for policy in POLICIES:
        matrices = []
        for seed in SEEDS:
            path = (
                output_dir / f"reference_{policy}" / f"seed_{seed}" / "collector.pkl.gz"
            )
            dc = load_pickle(path)
            status = dc.get_field("compliance_status")
            if status.shape != (330, 12) or list(status.index) != list(range(1, 331)):
                raise ValueError(f"Invalid status matrix in {path}")
            matrices.append(compliance_category(status.to_numpy()))
        records[policy] = np.stack(matrices)
    return records


def action_counts(selected, action):
    return (selected == action).sum(axis=2).mean(axis=0)


def plot_agent_map(ax, map_obj, values, *, cmap, vmin, vmax):
    geodf = map_obj.agt_gpd.copy()
    ids = pd.to_numeric(geodf.Agt_ID, errors="coerce")
    series = pd.Series(np.asarray(values, dtype=float), index=np.arange(1, 331))
    geodf["plot_value"] = ids.map(series)
    geodf.plot(
        ax=ax,
        column="plot_value",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        linewidth=0,
        rasterized=True,
    )
    map_obj.ro_bound.boundary.plot(ax=ax, color="black", linewidth=0.5, rasterized=True)
    ax.set_axis_off()
    ax.set_xlabel("")
    ax.set_ylabel("")


def figure_5(statuses, figure_dir):
    from matplotlib.gridspec import GridSpec
    from util import Map

    actions = ("Abate", "Buy", "Penalty")
    columns = {
        policy: {action: action_counts(statuses[policy], action) for action in actions}
        for policy in POLICIES
    }
    maxvals = {
        action: max(columns[policy][action].max() for policy in POLICIES)
        for action in actions
    }
    limits = {action: max(1, int(np.ceil(value))) for action, value in maxvals.items()}
    cmaps = {"Abate": "Greens", "Buy": "Blues", "Penalty": "Reds"}
    fig = plt.figure(figsize=(FULL_PAGE, 7.4))
    # Fixed margins: the canvas is the printed size, so nothing is cropped.
    grid = GridSpec(
        3,
        4,
        figure=fig,
        width_ratios=[0.06, 1, 1, 1],
        height_ratios=[1, 1, 1],
        hspace=0.06,
        wspace=0.05,
        left=0.005,
        right=0.995,
        top=0.99,
        bottom=0.085,
    )
    map_obj = Map()
    for row, label in enumerate(("BAU", "C&T", "HYB")):
        labax = fig.add_subplot(grid[row, 0])
        labax.text(
            0.5,
            0.5,
            label,
            rotation=90,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
        )
        labax.set_axis_off()
    map_axes = {}
    for row, policy in enumerate(POLICIES):
        for col, action in enumerate(actions):
            if row == 0 and col > 0:
                continue
            ax = fig.add_subplot(grid[row, col + 1])
            plot_agent_map(
                ax,
                map_obj,
                columns[policy][action],
                cmap=cmaps[action],
                vmin=0,
                vmax=limits[action],
            )
            ax.text(
                0.02,
                0.98,
                {
                    0: ("(a)", "", ""),
                    1: ("(c)", "(d)", "(e)"),
                    2: ("(f)", "(g)", "(h)"),
                }[row][col],
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=11,
                fontweight="bold",
            )
            map_axes[(row, col)] = ax
    # Keep the original BAU map plus grouped total-action bars in its first row.
    axbar = fig.add_subplot(grid[0, 2:4])
    # Inset from the left so the y-axis labels clear map (a).
    pos = axbar.get_position()
    axbar.set_position(
        [pos.x0 + 0.075, pos.y0 + 0.012, pos.width - 0.075, pos.height - 0.012]
    )
    bar_colors = {"Abate": "#60b96e", "Buy": "#63a9d2", "Penalty": "#fa6046"}
    centers = [0, 0.8, 1.85]
    width = 0.27
    for row, policy in enumerate(POLICIES):
        for col, action in enumerate(actions):
            if policy == "BAU" and action != "Abate":
                continue
            xpos = centers[row] + (col - 1) * width if row else centers[row]
            # Total agent-years with this action in each run (330 agents x
            # 12 years); bar = 30-run mean, whisker = 5th-95th percentile.
            totals = (statuses[policy] == action).sum(axis=(1, 2))
            value = float(totals.mean())
            if not np.isclose(value, columns[policy][action].sum()):
                raise ValueError(f"Bar total differs from map sum: {policy}, {action}")
            low, high = np.percentile(totals, [5, 95])
            axbar.bar(
                xpos,
                value,
                width,
                color=bar_colors[action],
                edgecolor="black",
                linewidth=0.5,
                label=ACTION_LABELS[action] if row == 1 else None,
            )
            axbar.errorbar(xpos, value, yerr=[[value - low], [high - value]], **WHISKER)
            axbar.text(
                xpos,
                high + 12,
                f"{value:.0f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    axbar.set_xlim(-0.4, 2.5)
    axbar.set_ylim(0, axbar.get_ylim()[1] * 1.25)
    axbar.set_xticks(centers, ("BAU", "C&T", "HYB"))
    axbar.set_ylabel("Total compliance actions\n(agent-years, mean of 30 runs)")
    axbar.legend(loc="upper right", ncol=3, framealpha=0.95, edgecolor="black")
    axbar.text(
        0.02,
        0.98,
        "(b)",
        transform=axbar.transAxes,
        va="top",
        fontweight="bold",
        fontsize=11,
    )
    for col, action in enumerate(actions):
        ax = map_axes[(2, col)]
        bbox = ax.get_position()
        cax = fig.add_axes(
            [bbox.x0 + bbox.width * 0.09, bbox.y0 - 0.022, bbox.width * 0.82, 0.016]
        )
        norm = Normalize(vmin=0, vmax=limits[action])
        bar = fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cmaps[action]),
            cax=cax,
            orientation="horizontal",
        )
        bar.locator = MaxNLocator(integer=True, nbins=7)
        bar.update_ticks()
        bar.set_label(
            f"{ACTION_LABELS[action]} (mean years out of 12)", fontweight="bold"
        )
    save_figure(fig, figure_dir, "Fig5_30seed_Spatial_Actions")


def seed_efficiency_and_mac(seed, tn_load, area):
    """Replay one seed's agent-initialization draws: BMP efficiency and MAC."""
    from scipy.stats import truncnorm

    unit_cost = (22.73 * 2.47105) * 1000
    seedgen = np.random.default_rng(seed).bit_generator._seed_seq.spawn
    seedgen(1)  # Scheduler is initialized before the agents.
    draws = np.array(
        [
            truncnorm.rvs(
                -1,
                1,
                loc=0.4,
                scale=0.1,
                random_state=np.random.default_rng(seedgen(1)[0]),
            )
            for _ in range(len(area))
        ]
    )
    return draws, unit_cost / ((tn_load / (area / 1000)) * draws)


def spatial_arrays(output_dir, cropland):
    """Agent ids, cropland (ha), and fixed 2009 baseline TN load (Mg)."""
    baseline = load_pickle(output_dir / "baseline.pkl.gz")
    loads = baseline.Nit_Y_agt.loc[baseline.Nit_Y_agt.index.year == 2009]
    if len(loads) != 1:
        raise ValueError("Expected one fixed 2009 baseline year")
    ids = list(cropland)
    area = np.array([cropland[aid] for aid in ids], dtype=float)
    tn_load = loads.iloc[0][ids].to_numpy(float)
    if len(ids) != 330 or np.any(area <= 0) or np.any(tn_load <= 0):
        raise ValueError("Invalid spatial inputs")
    return ids, area, tn_load


def validated_seed_mac(output_dir, seed, tn_load, area):
    """One seed's BMP efficiency draws and agent MAC, checked against the
    penalty price (1.5 x the 75th percentile MAC) saved by that run."""
    draws, costs = seed_efficiency_and_mac(seed, tn_load, area)
    saved = load_pickle(
        output_dir / "reference_Cap_Trade" / f"seed_{seed}" / "collector.pkl.gz"
    )
    if not np.isclose(
        np.percentile(costs, 75) * 1.5, saved.penalty_price[0], rtol=1e-10
    ):
        raise ValueError(f"Spatial reconstruction differs for seed {seed}")
    return draws, costs


def reconstruct_spatial_inputs(output_dir, cropland):
    """Replay the agent initialization RNG for the seed-varying S1 inputs."""
    ids, area, tn_load = spatial_arrays(output_dir, cropland)
    efficiency, mac, penalty = [], [], []
    for seed in SEEDS:
        draws, costs = validated_seed_mac(output_dir, seed, tn_load, area)
        efficiency.append(draws)
        mac.append(costs)
        penalty.append(1.5 * np.percentile(costs, 75))
    spatial = pd.DataFrame(
        {
            "agent_id": ids,
            "bmp_efficiency_pct_mean": np.mean(efficiency, axis=0) * 100,
            "cropland_ha": area,
            "baseline_tn_mg_2009": tn_load,
            "mac_usd_per_mg_mean": np.mean(mac, axis=0),
        }
    )
    # Penalty price of each run (1.5 x its 75th-percentile MAC), for Fig. 4a.
    spatial.attrs["penalty_price_by_seed"] = np.array(penalty)
    return spatial


def figure_s1(spatial, figure_dir):
    from util import Map

    map_obj = Map()
    panels = (
        ("(a) BMP efficiency (%)", "bmp_efficiency_pct_mean", "YlGn", 30, 50),
        ("(b) Cropland area (ha)", "cropland_ha", "YlOrBr", None, None),
        (
            "(c) Baseline (2009) TN load (Mg/yr)",
            "baseline_tn_mg_2009",
            "YlOrRd",
            None,
            None,
        ),
        ("(d) MAC ($/Mg TN)", "mac_usd_per_mg_mean", "RdYlGn_r", None, None),
    )
    # 2 x 2 so each map keeps a legible size at the 190 mm page width.
    fig, axes = plt.subplots(2, 2, figsize=(FULL_PAGE, 6.9), constrained_layout=True)
    for ax, (title, column, cmap, vmin, vmax) in zip(axes.flat, panels):
        values = spatial[column].to_numpy(float)
        vmin = np.percentile(values, 2) if vmin is None else vmin
        vmax = np.percentile(values, 95) if vmax is None else vmax
        plot_agent_map(ax, map_obj, values, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontweight="bold")
        fig.colorbar(
            plt.cm.ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=cmap),
            ax=ax,
            orientation="vertical",
            fraction=0.044,
            pad=0.02,
        )
    save_figure(fig, figure_dir, "FigS1_30seed_MAC_Decomposition")


def figure_4(spatial, figure_dir):
    """(a) MAC supply curve and (b) MAC map, drawn as in the submitted Fig. 4
    from each agent's 30-seed mean inputs (the values of SI Fig. S1d)."""
    from matplotlib.collections import LineCollection
    from util import Map

    mac = spatial.mac_usd_per_mg_mean.to_numpy(float)
    # Full-cropland TN reduction potential: baseline load x BMP efficiency.
    capacity = (
        spatial.baseline_tn_mg_2009 * spatial.bmp_efficiency_pct_mean / 100
    ).to_numpy(float)
    order = np.argsort(mac)
    cost, cumulative = mac[order], np.cumsum(capacity[order])
    # As submitted: the curve omits agents above 1.5 x the 95th percentile MAC.
    keep = cost <= np.quantile(cost, 0.95) * 1.5
    cost, cumulative = cost[keep], cumulative[keep]
    # Step-post curve: each agent's block at its MAC, then a vertical rise.
    xs = np.concatenate(([0.0], np.repeat(cumulative, 2)[:-1]))
    ys = np.repeat(cost, 2)
    points = np.column_stack([xs, ys]).reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    norm = Normalize(vmin=0, vmax=np.percentile(mac, 95))
    cmap = "RdYlGn_r"

    fig, axes = plt.subplots(1, 2, figsize=(FULL_PAGE, 3.6), constrained_layout=True)
    curve = axes[0]
    lines = LineCollection(segments, cmap=cmap, norm=norm, linewidth=1.8)
    lines.set_array(segments[:, :, 1].mean(axis=1))
    curve.add_collection(lines)
    curve.set_xlim(0, cumulative[-1] * 1.02)
    curve.set_ylim(0, cost[-1] * 1.05)
    curve.set_xlabel("Cumulative TN reduction potential (Mg)")
    curve.set_ylabel("Reduction cost ($/Mg TN)")
    curve.set_title("(a) MAC supply curve", fontweight="bold")
    curve.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)
    curve.spines["top"].set_visible(False)
    curve.spines["right"].set_visible(False)
    curve.tick_params(axis="both", which="both", length=0)
    # Penalty price: mean over the 30 runs (it varies slightly by run because
    # the BMP efficiency draws change the MAC distribution).
    penalty = float(np.mean(spatial.attrs["penalty_price_by_seed"]))
    curve.axhline(penalty, color="black", linestyle="--", linewidth=1.0)
    curve.text(
        0.02 * cumulative[-1],
        penalty,
        f"Penalty price (${penalty:,.0f}/Mg)",
        va="bottom",
        ha="left",
    )

    plot_agent_map(
        axes[1],
        Map(),
        spatial.mac_usd_per_mg_mean.to_numpy(float),
        cmap=cmap,
        vmin=norm.vmin,
        vmax=norm.vmax,
    )
    axes[1].set_title("(b) Spatial distribution of MAC", fontweight="bold")
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=axes[1],
        orientation="vertical",
        fraction=0.044,
        pad=0.02,
    )
    bar.set_label("MAC ($/Mg TN)", fontweight="bold")
    save_figure(fig, figure_dir, "Fig4_30seed_MAC_Curve_Spatial")


def figure_s2(output_dir, figure_dir):
    baseline = pd.read_csv(
        output_dir / "reference_BAU" / "seed_42" / "annual.csv"
    ).baseline_tn_mg.to_numpy(float)
    baseline_dc = load_pickle(output_dir / "baseline.pkl.gz")
    initial = float(np.asarray(baseline_dc.Nit_Y["Sb6_2"])[4])
    fig, ax = plt.subplots(figsize=(FULL_PAGE, 4.0), constrained_layout=True)
    ax.plot(SIM_YEARS, baseline, color="black", linestyle="--", label="Baseline")
    styles = {
        policy: (COLORS[policy], style)
        for policy, style in (("BAU", "-."), ("Cap_Trade", "-"), ("Hybrid", "-"))
    }
    for policy in POLICIES:
        series = []
        for seed in SEEDS:
            annual = pd.read_csv(
                output_dir / f"reference_{policy}" / f"seed_{seed}" / "annual.csv"
            )
            if list(annual.year) != list(YEARS):
                raise ValueError(f"Incomplete TN series: {policy}, {seed}")
            series.append(annual.policy_tn_mg.to_numpy(float))
        matrix = np.stack(series)
        mean, low, high = run_spread(matrix)
        color, linestyle = styles[policy]
        ax.plot(SIM_YEARS, mean, color=color, linestyle=linestyle, label=LABELS[policy])
        ax.fill_between(SIM_YEARS, low, high, color=color, alpha=0.18, linewidth=0)
    target = initial * (1 - 0.26 * (SIM_YEARS + 1) / 12)
    ax.plot(
        SIM_YEARS,
        target,
        color="purple",
        linestyle=":",
        linewidth=1.8,
        label="Cap: 2009 outlet load declining to 74% by Year 12",
    )
    # No in-figure title: the caption is the title.
    ax.set_ylabel("TN load (Mg/yr)")
    ax.set_xlabel("Simulation year")
    style_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(
        plt.Rectangle((0, 0), 1, 1, facecolor="#999999", alpha=0.35, edgecolor="none")
    )
    labels.append("5th-95th percentile of 30 runs")
    ax.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.22, 1.0),
        framealpha=0.95,
        edgecolor="black",
    )
    save_figure(fig, figure_dir, "FigS3_30seed_Outlet_TN")


def figure_strategy(statuses, figure_dir):
    # Same status grouping as Fig. 5 (compliance_category).
    categories = (
        (ACTION_LABELS["Abate"], ("Abate",), "#2ca02c"),
        ("Buy", ("Buy",), "#258cbe"),
        ("Penalty", ("Penalty",), "#e63f35"),
        ("Compliant", ("Sell",), "#929292"),
    )
    fig, axes = plt.subplots(
        2, 1, figsize=(FULL_PAGE, 6.2), constrained_layout=True, sharex=True
    )
    for ax, policy, title in zip(axes, ("Cap_Trade", "Hybrid"), ("(a) C&T", "(b) HYB")):
        selected = statuses[policy]
        means = {
            name: np.isin(selected, values).sum(axis=1).mean(axis=0)
            for name, values, _ in categories
        }
        if not np.allclose(sum(means.values()), 330):
            raise ValueError(f"Compliance actions do not partition agents: {policy}")
        lower = np.zeros(12)
        for name, _, color in categories:
            ax.bar(
                SIM_YEARS, means[name], width=0.8, bottom=lower, color=color, label=name
            )
            lower += means[name]
        ax.set_title(title, loc="left", fontweight="bold")
        ax.set_ylabel("Number of agents\n(mean of 30 runs)")
        ax.set_xticks(SIM_YEARS, SIM_YEARS + 1)
        ax.set_xlim(-0.65, 11.65)
        ax.set_ylim(0, 345)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5, alpha=0.5)
        ax.set_axisbelow(True)
    axes[-1].set_xlabel("Simulation year")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    save_figure(fig, figure_dir, "FigS6_30seed_CT_HYB_Actions")


SUMMARY_PANELS = (
    ("mean_annual_tn_reduction_pct", 1.0, "Mean annual TN reduction (%)"),
    ("mean_adoption_rate", 100.0, "Mean BMP adoption rate (% of agents)"),
)


def summary_estimate(case_summary, case, metric, scale=1.0):
    """Mean and 95% bootstrap interval across 30 seeds for one case."""
    match = case_summary[(case_summary.case == case) & (case_summary.metric == metric)]
    if len(match) != 1 or match.iloc[0].n_valid != 30:
        raise ValueError(f"Incomplete 30-seed summary: {case}, {metric}")
    row = match.iloc[0]
    return (row["mean"] * scale, row["ci95_low"] * scale, row["ci95_high"] * scale)


FINAL_YEAR_PANELS = (
    ("final_year_tn_reduction_pct", 1.0, "Year-12 TN reduction (%)"),
    ("final_adoption_rate", 100.0, "Year-12 BMP adoption rate (% of agents)"),
)


def figure_lag(case_summary, output_dir, panels, stem, legend_loc):
    fig, axes = plt.subplots(1, 2, figsize=(FULL_PAGE, 3.4), constrained_layout=True)
    markers = {"BAU": "s", "Cap_Trade": "^", "Hybrid": "D"}
    for ax, (metric, scale, ylabel), label in zip(axes, panels, "ab"):
        for policy in POLICIES:
            cases = [
                f"reference_{policy}" if lag == 0 else f"lag_{lag}_{policy}"
                for lag in range(4)
            ]
            est = np.array(
                [summary_estimate(case_summary, case, metric, scale) for case in cases]
            )
            ax.errorbar(
                range(4),
                est[:, 0],
                yerr=[est[:, 0] - est[:, 1], est[:, 2] - est[:, 0]],
                color=COLORS[policy],
                label=LABELS[policy],
                marker=markers[policy],
                markersize=5,
                capsize=2.5,
                elinewidth=1,
            )
        ax.set_xticks(range(4), ["0\n(reference)", "1", "2", "3"])
        ax.set_xlabel("BMP response delay (years)")
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
        panel_label(ax, f"({label})")
    axes[0].legend(loc=legend_loc, framealpha=0.95, edgecolor="black")
    save_figure(fig, output_dir, stem)


# (group, policy, case, row label); the first row of each pair or triple
# that reads "reference" is the matched reference configuration.
ALTERNATIVE_ROWS = (
    ("Q-learning state grid", None, None, None),
    (None, "Cap_Trade", "grid_3x3_Cap_Trade", "C&T, 3x3"),
    (None, "Cap_Trade", "reference_Cap_Trade", "C&T, 4x4 (reference)"),
    (None, "Cap_Trade", "grid_5x5_Cap_Trade", "C&T, 5x5"),
    (None, "Hybrid", "grid_3x3_Hybrid", "HYB, 3x3"),
    (None, "Hybrid", "reference_Hybrid", "HYB, 4x4 (reference)"),
    (None, "Hybrid", "grid_5x5_Hybrid", "HYB, 5x5"),
    ("Credit banking", None, None, None),
    (None, "Cap_Trade", "reference_Cap_Trade", "C&T, no banking (reference)"),
    (None, "Cap_Trade", "bank_1_Cap_Trade", "C&T, one-year banking"),
    (None, "Hybrid", "reference_Hybrid", "HYB, no banking (reference)"),
    (None, "Hybrid", "bank_1_Hybrid", "HYB, one-year banking"),
    ("Social network", None, None, None),
    (None, "BAU", "reference_BAU", "BAU, spatial adjacency (reference)"),
    (None, "BAU", "network_6_BAU", "BAU, six-neighbor network"),
    (None, "Hybrid", "reference_Hybrid", "HYB, spatial adjacency (reference)"),
    (None, "Hybrid", "network_6_Hybrid", "HYB, six-neighbor network"),
)


def figure_other_alternatives(case_summary, output_dir, panels, stem):
    fig, axes = plt.subplots(
        1, 2, figsize=(FULL_PAGE, 5.6), sharey=True, constrained_layout=True
    )
    positions = np.arange(len(ALTERNATIVE_ROWS))
    for ax, (metric, scale, xlabel), label in zip(axes, panels, "ab"):
        for y, (group, policy, case, _) in zip(positions, ALTERNATIVE_ROWS):
            if group is not None:
                continue
            mean, low, high = summary_estimate(case_summary, case, metric, scale)
            reference = case.startswith("reference_")
            ax.errorbar(
                mean,
                y,
                xerr=[[mean - low], [high - mean]],
                marker="o",
                markersize=5,
                capsize=2.5,
                elinewidth=1,
                color=COLORS[policy],
                markerfacecolor="white" if reference else COLORS[policy],
                markeredgewidth=1.2,
            )
        for y, (group, *_rest) in zip(positions, ALTERNATIVE_ROWS):
            if group is not None and y > 0:
                ax.axhline(y - 0.5, color="#999999", linewidth=0.6)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
        panel_label(ax, f"({label})")
    axes[0].set_yticks(
        positions,
        [group if group else text for group, _p, _c, text in ALTERNATIVE_ROWS],
    )
    for tick, (group, *_rest) in zip(axes[0].get_yticklabels(), ALTERNATIVE_ROWS):
        if group is not None:
            tick.set_fontweight("bold")
    axes[0].invert_yaxis()
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=COLORS[p],
            label=LABELS[p],
            markersize=5,
        )
        for p in POLICIES
    ]
    handles += [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color="#555555",
            markerfacecolor="white",
            markeredgewidth=1.2,
            markersize=5,
            label="Reference",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color="#555555",
            markersize=5,
            label="Alternative",
        ),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=5, frameon=False)
    save_figure(fig, output_dir, stem)


# File stem for each ALTERNATIVE_ROWS group drawn as its own figure.
GROUP_STEMS = {
    "Q-learning state grid": "StateGrid",
    "Credit banking": "Banking",
    "Social network": "SocialNetwork",
}


def alternative_groups():
    """ALTERNATIVE_ROWS split into (group, [(policy, case, label), ...]),
    with the policy prefix dropped from each row label."""
    groups = []
    for group, policy, case, label in ALTERNATIVE_ROWS:
        if group is not None:
            groups.append((group, []))
        else:
            text = label.split(", ", 1)[1]
            groups[-1][1].append((policy, case, text[0].upper() + text[1:]))
    return groups


def run_values(runs, case, metric, scale=1.0):
    """The 30 seed values of one case and metric."""
    values = runs.loc[runs.case == case, metric].to_numpy(float) * scale
    if len(values) != len(SEEDS) or np.isnan(values).any():
        raise ValueError(f"Incomplete 30-seed runs: {case}, {metric}")
    return values


def config_box(ax, xpos, values, policy, reference):
    """Box (interquartile range, median, 5th-95th percentile whiskers) and
    mean circle of one configuration's 30 runs; hollow for the reference."""
    from matplotlib.colors import to_rgba

    color = COLORS[policy]
    line = dict(color=color, linewidth=0.8)
    ax.boxplot(
        values,
        positions=[xpos],
        widths=0.45,
        whis=(5, 95),
        showfliers=False,
        patch_artist=True,
        boxprops=dict(
            facecolor="white" if reference else to_rgba(color, 0.3),
            edgecolor=color,
            linewidth=0.8,
        ),
        medianprops=line,
        whiskerprops=line,
        capprops=line,
    )
    ax.plot(
        xpos,
        values.mean(),
        marker="o",
        markersize=5,
        color=color,
        markeredgewidth=1.2,
        zorder=4,
        markerfacecolor="white" if reference else color,
    )


def figure_alternative_by_policy(runs, rows, output_dir, panels, stem):
    """One alternative group with one column per policy, each panel on its
    own y-axis, so a policy with little run-to-run spread stays readable."""
    import textwrap

    policies = list(dict.fromkeys(policy for policy, _c, _l in rows))
    fig, axes = plt.subplots(
        len(panels),
        len(policies),
        figsize=(FULL_PAGE, 5.4),
        sharex=True,
        constrained_layout=True,
    )
    for row, (metric, scale, ylabel) in enumerate(panels):
        for col, policy in enumerate(policies):
            ax = axes[row, col]
            selected = [(case, text) for p, case, text in rows if p == policy]
            for xpos, (case, _text) in enumerate(selected):
                config_box(
                    ax,
                    xpos,
                    run_values(runs, case, metric, scale),
                    policy,
                    case.startswith("reference_"),
                )
            ax.set_xlim(-0.6, len(selected) - 0.4)
            ax.set_xticks(
                range(len(selected)),
                [
                    textwrap.fill(text, 18, break_on_hyphens=False)
                    for _case, text in selected
                ],
            )
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(LABELS[policy], fontweight="bold")
            ax.grid(axis="y", color="#dddddd", linewidth=0.5)
            ax.set_axisbelow(True)
            panel_label(ax, f"({chr(ord('a') + row * len(policies) + col)})")
    gray = "#555555"
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=gray,
            markerfacecolor="white",
            markeredgewidth=1.2,
            markersize=5,
            label="Reference",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=gray,
            markeredgewidth=1.2,
            markersize=5,
            label="Alternative",
        ),
    ]
    fig.legend(
        handles=handles, loc="outside upper center", ncol=len(handles), frameon=False
    )
    save_figure(fig, output_dir, stem)


def figure_alternative_group(runs, rows, output_dir, panels, stem):
    """One alternative group: the 30-run spread of each configuration
    (box = interquartile range, line = median, whiskers = 5th-95th
    percentile, circle = 30-run mean)."""
    import textwrap
    from matplotlib.transforms import blended_transform_factory

    fig, axes = plt.subplots(1, 2, figsize=(FULL_PAGE, 3.6), constrained_layout=True)
    # Configurations side by side, one cluster per policy.
    positions, x = [], 0.0
    for index, (policy, _case, _label) in enumerate(rows):
        if index and policy != rows[index - 1][0]:
            x += 0.6
        positions.append(x)
        x += 1.0
    positions = np.array(positions)
    policies = list(dict.fromkeys(policy for policy, _c, _l in rows))
    clusters = [positions[[p == policy for p, _c, _l in rows]] for policy in policies]
    for ax, (metric, scale, ylabel), label in zip(axes, panels, "ab"):
        for xpos, (policy, case, _label) in zip(positions, rows):
            config_box(
                ax,
                xpos,
                run_values(runs, case, metric, scale),
                policy,
                case.startswith("reference_"),
            )
        # Policy names above each cluster, level with the panel label.
        label_at = blended_transform_factory(ax.transData, ax.transAxes)
        for policy, xs in zip(policies, clusters):
            ax.text(
                xs.mean(),
                1.02,
                SHORT_LABELS[policy],
                transform=label_at,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        for left, right in zip(clusters[:-1], clusters[1:]):
            ax.axvline((left[-1] + right[0]) / 2, color="#999999", linewidth=0.6)
        ax.set_xlim(positions[0] - 0.6, positions[-1] + 0.6)
        ax.set_xticks(
            positions,
            [textwrap.fill(text, 12, break_on_hyphens=False) for _p, _c, text in rows],
        )
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.set_axisbelow(True)
        panel_label(ax, f"({label})")
    save_figure(fig, output_dir, stem)


def figure_network(trajectories, output_dir):
    """Spatial adjacency vs random six-regular network, one panel per policy.

    Bars show the BMP adoption rate (left axis) and lines the TN reduction
    (right axis), with the policy colors and markers of Fig. 3; whiskers and
    bands are the 5th-95th percentile range of the 30 runs.
    """
    fig, axes = plt.subplots(1, 2, figsize=(FULL_PAGE, 4.0))
    fig.subplots_adjust(left=0.10, right=0.90, bottom=0.24, top=0.92, wspace=0.35)
    markers = {"BAU": "s", "Hybrid": "D"}
    for ax, policy, label in zip(axes, ("BAU", "Hybrid"), "ab"):
        color = COLORS[policy]
        twin = ax.twinx()
        for index, prefix in enumerate(("reference", "network_6")):
            spatial = prefix == "reference"
            case = f"{prefix}_{policy}"
            adoption, a_low, a_high = annual_metric(
                trajectories, case, "adoption_rate", band="pct"
            )
            x = SIM_YEARS + (index - 0.5) * 0.38
            ax.bar(
                x,
                adoption * 100,
                width=0.38,
                color=color if spatial else "white",
                alpha=0.45 if spatial else 1.0,
                edgecolor=color,
                hatch=None if spatial else "//",
                linewidth=0.5,
            )
            ax.errorbar(
                x,
                adoption * 100,
                yerr=[(adoption - a_low) * 100, (a_high - adoption) * 100],
                zorder=3,
                **WHISKER,
            )
            reduced, low, high = annual_metric(
                trajectories, case, "tn_reduction_pct", band="pct"
            )
            if spatial:
                twin.fill_between(
                    SIM_YEARS, low, high, color=color, alpha=0.20, linewidth=0, zorder=2
                )
            else:
                for edge in (low, high):
                    twin.plot(SIM_YEARS, edge, color=color, zorder=3, **EDGE)
            twin.plot(
                SIM_YEARS,
                reduced,
                linestyle="-" if spatial else "--",
                marker=markers[policy],
                color=color,
                markerfacecolor=color if spatial else "white",
                markeredgewidth=1.0,
                zorder=4,
            )
        ax.set_ylabel("BMP adoption rate (%)")
        ax.set_xlabel("Simulation year")
        ax.set_ylim(0, 110)
        twin.set_ylabel("TN reduction (%)")
        twin.set_ylim(bottom=0)
        style_axis(ax)
        panel_label(ax, f"({label}) {LABELS[policy]}")
    # One shared legend in neutral gray; each panel's color is its policy.
    gray = "#555555"
    handles = [
        plt.Rectangle(
            (0, 0), 1, 1, facecolor=gray, alpha=0.45, edgecolor=gray, linewidth=0.5
        ),
        Line2D([0], [0], color=gray, marker="o"),
        plt.Rectangle((0, 0), 1, 1, facecolor=gray, alpha=0.20, edgecolor="none"),
        plt.Rectangle(
            (0, 0), 1, 1, facecolor="white", edgecolor=gray, hatch="//", linewidth=0.5
        ),
        Line2D(
            [0],
            [0],
            color=gray,
            linestyle="--",
            marker="o",
            markerfacecolor="white",
            markeredgewidth=1.0,
        ),
        Line2D([0], [0], color=gray, **EDGE),
    ]
    labels = [
        f"{name}: {kind}"
        for name in ("Spatial adjacency", "Six-neighbor network")
        for kind in ("adoption", "TN reduction", "5th-95th percentile")
    ]
    # Legend columns fill top to bottom: one row per network, one column
    # per series kind.
    order = (0, 3, 1, 4, 2, 5)
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=2,
        frameon=False,
    )
    save_figure(fig, output_dir, "FigS_30seed_Network")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_figures(output_dir, figure_dir=None):
    output_dir = Path(output_dir)
    validation = json.loads((output_dir / "validation.json").read_text())
    if validation.get("checked_runs") != 600 or validation.get("problem_count") != 0:
        raise ValueError("Figures require a validated complete 600-run matrix")
    tables = output_dir / "tables"
    trajectories = pd.read_csv(tables / "annual_trajectories.csv")
    case_summary = pd.read_csv(tables / "case_summary.csv")
    from util import load_pkl

    agent_input = Path(__file__).resolve().parents[1] / "exp7_abm" / "abm_agt_attr.pkl"
    cropland = load_pkl(agent_input)[3]
    total_bmp_capacity = sum(cropland.values()) / 1000.0
    if len(cropland) != 330 or total_bmp_capacity <= 0:
        raise ValueError("Invalid 330-agent cropland input")
    figure_dir = (
        Path(figure_dir) if figure_dir is not None else output_dir / "revision_figures"
    )
    figure_dir.mkdir(parents=True, exist_ok=True)
    set_style()
    figure_3(trajectories, figure_dir)
    statuses = reference_agent_records(output_dir)
    figure_5(statuses, figure_dir)
    figure_6(market_panel(output_dir), figure_dir)
    spatial = reconstruct_spatial_inputs(output_dir, cropland)
    spatial.to_csv(figure_dir / "FigS1_spatial_inputs.csv", index=False)
    figure_s1(spatial, figure_dir)
    figure_4(spatial, figure_dir)
    figure_s2(output_dir, figure_dir)
    figure_strategy(statuses, figure_dir)
    figure_s5(output_dir, figure_dir)
    # Main lag figure uses the final policy year (2021); the mean annual
    # version is retained as supporting SI.
    figure_lag(
        case_summary,
        figure_dir,
        FINAL_YEAR_PANELS,
        "FigS5_30seed_BMP_Lag_Year12",
        "upper right",
    )
    figure_lag(
        case_summary,
        figure_dir,
        SUMMARY_PANELS,
        "FigS4_30seed_BMP_Lag_MeanAnnual",
        "lower left",
    )
    figure_other_alternatives(
        case_summary, figure_dir, FINAL_YEAR_PANELS, "FigS_30seed_Other_Alternatives"
    )
    figure_other_alternatives(
        case_summary,
        figure_dir,
        SUMMARY_PANELS,
        "FigS10_30seed_Structural_Alternatives",
    )
    # Each alternative group again on its own, at both summary scales.
    runs = pd.read_csv(tables / "individual_runs.csv")
    for group, rows in alternative_groups():
        # BAU and Hybrid differ too much in level to share one y-axis.
        draw = (
            figure_alternative_by_policy
            if group == "Social network"
            else figure_alternative_group
        )
        for panels, suffix in (
            (FINAL_YEAR_PANELS, ""),
            (SUMMARY_PANELS, "_MeanAnnual"),
        ):
            draw(
                runs,
                rows,
                figure_dir,
                panels,
                f"FigS_30seed_Alt_{GROUP_STEMS[group]}{suffix}",
            )
    figure_network(trajectories, figure_dir)
    manifest = {
        "run_validation": str(output_dir / "validation.json"),
        "minimum_font_size_pt": FONT_MIN,
        "interval": (
            "Time series (Figs. 3, 6, S2, S5, Sz) and Fig. 5b bars: "
            "5th-95th percentile of 30 runs; dot plots (lag, "
            "alternatives): 95% bootstrap interval of the 30-run mean"
        ),
        "cropland_capacity_bmp_units": total_bmp_capacity,
        "input_sha256": {
            path.name: sha256_file(path)
            for path in (
                tables / "annual_trajectories.csv",
                tables / "individual_runs.csv",
                tables / "case_summary.csv",
                tables / "paired_differences.csv",
                agent_input,
                output_dir / "baseline.pkl.gz",
            )
        },
        "output_format": (
            "PNG only at 300 dpi drawn at the Journal of Hydrology "
            "printed width (190 mm = 2244 px)"
        ),
        "files": sorted(path.name for path in figure_dir.glob("*.png")),
    }
    (figure_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return figure_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIGURE_OUTPUT)
    args = parser.parse_args(argv)
    print(make_figures(args.output_dir))


if __name__ == "__main__":
    main()
