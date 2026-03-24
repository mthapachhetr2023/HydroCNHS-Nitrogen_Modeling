#!/usr/bin/env python3
"""
publication_figures.py

Publication-Quality Figures for Nitrogen Cap-and-Trade Analysis.

Figures:
    11. MAC Spatial Distribution + Baseline TN Load
    14. BMP Adoption Rate & Nitrogen Reduction (Dual Y-Axis)
    15. Market Dynamics – Dual-Axis Combined Panel
    17. Combined MAC Supply Curve + Spatial MAC Distribution
    18. Spatial Agent Actions (3×3 Grid)
    S1. MAC Decomposition – Spatial Maps of Contributing Factors
"""

import os
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
from matplotlib.collections import LineCollection
from matplotlib import cm

# Import Map class for spatial visualization
try:
    from util import Map, load_pkl
    MAP_AVAILABLE = True
except ImportError:
    MAP_AVAILABLE = False
    print("Warning: Map class not available. Spatial figures will be skipped.")

# Publication settings
plt.rcParams.update(
    {
        "font.size": 14,
        "axes.labelsize": 14,
        "axes.titlesize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "figure.titlesize": 15,
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
    }
)

# Color scheme (colorblind-friendly)
COLORS = {
    "BAU": "#808080",  # Gray
    "Social_Only": "#0173B2",  # Blue
    "Economic_Only": "#DE8F05",  # Orange
    "Social+Economic": "#029E73",  # Green
}

# ============================================================================
# FIGURE 11: MAC + BASELINE TN SPATIAL MAPS
# ============================================================================

def fig11_mac_and_baseline_tn(
    agts, dc_baseline, output_dir, agt_ids=None, start_year=2005, warmup_years=5
):
    """
    Figure 11: MAC Spatial Distribution + Baseline TN Load (1×2 panels)

    Parameters
    ----------
    agts : dict
        Agent dictionary from any scenario (MAC is identical across scenarios)
    dc_baseline : Data_collector
        Data collector from the pure biophysical baseline run
    output_dir : str
        Output directory for saving figures
    agt_ids : list, optional
        List of agent IDs (default: 1 to 330)
    start_year : int
        Simulation start year
    warmup_years : int
        Number of warmup years (baseline year = start_year + warmup_years - 1)
    """
    if not MAP_AVAILABLE:
        print("⚠ Skipping Figure 11: Map class not available")
        return

    print("Generating MAC + Baseline TN Spatial Maps...")

    if agt_ids is None:
        agt_ids = list(range(1, 331))

    n_agents = len(agt_ids)

    # --- Extract MAC per agent ---
    mac_values = pd.Series(index=agt_ids, dtype=float)
    for aid in agt_ids:
        if aid in agts and agts[aid].mac_per_mg != float("inf"):
            mac_values[aid] = agts[aid].mac_per_mg
        else:
            mac_values[aid] = np.nan

    # --- Extract Baseline TN per agent (2009 = last warmup year) ---
    baseline_year_idx = warmup_years - 1  # Index 4 for 2009
    baseline_tn = pd.Series(index=agt_ids, dtype=float)

    if hasattr(dc_baseline, "Nit_Y_agt"):
        nit_agt = dc_baseline.Nit_Y_agt
        for aid in agt_ids:
            if aid in nit_agt.columns:
                baseline_tn[aid] = nit_agt[aid].iloc[baseline_year_idx]
            else:
                baseline_tn[aid] = np.nan
    else:
        print("⚠ Baseline Nit_Y_agt not available")
        return

    # --- Create 1×2 figure ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    panels = [
        (0, "(a) Marginal Abatement Cost", mac_values, "RdYlGn_r", "MAC ($/Mg)"),
        (1, "(b) Baseline TN Load (2009)", baseline_tn, "YlOrRd", "TN Load (Mg/yr)"),
    ]

    for col_idx, title, data, cmap, label in panels:
        ax = axes[col_idx]
        vmin = 0
        vmax = np.nanpercentile(data.values, 95)  # Use 95th percentile to avoid outlier stretching

        try:
            map_obj = Map()
            n_fill = len(map_obj.agt_gpd) - n_agents
            map_obj.agt_gpd["value"] = list(data.values) + [np.nan] * n_fill

            map_obj.add_agt_bound(lw=0.1, fixed=False)
            map_obj.add_ro_bound(lw=1, fixed=False)
            map_obj.add_gpd_col(
                "value",
                legend=True,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
                fixed=False,
            )
            map_obj.plot(ax=ax, show=False)
            ax.set_title(title, fontsize=14, fontweight="bold")

        except Exception as e:
            print(f"⚠ Error creating map for {title}: {e}")
            ax.bar(range(len(data)), data.values, alpha=0.7)
            ax.set_xlabel("Agent ID")
            ax.set_ylabel(label)
            ax.set_title(title, fontsize=14, fontweight="bold")

    fig.suptitle(
        "Marginal Abatement Cost and Baseline Nitrogen Load",
        fontsize=15,
        fontweight="bold",
        y=1.02,
    )

    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "Fig11_MAC_Baseline_TN.png"),
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()
    print("✓ Figure 11 saved: MAC + Baseline TN")


# ============================================================================
# FIGURE 14: BMP ADOPTION RATE & NITROGEN REDUCTION
# ============================================================================

def fig14_bmp_and_nitrogen_reduction(
    dc_social, dc_economic, dc_social_econ, dc_baseline,
    years_array, output_dir, outlet="Sb6_2", start_year=2005, warmup_years=5
):
    """
    Figure 14: BMP Adoption Rate & Nitrogen Reduction (Dual Y-Axis)

    Single panel with:
      - Left y-axis:  BMP Adoption Rate (%) as grouped bars
      - Right y-axis: Nitrogen Reduction (%) as lines with markers

    Parameters
    ----------
    dc_social : Data_collector
        BAU scenario data collector
    dc_economic : Data_collector
        Cap-and-Trade scenario data collector
    dc_social_econ : Data_collector
        Hybrid scenario data collector
    dc_baseline : Data_collector
        Baseline (no-policy) scenario data collector
    years_array : array-like
        Array of simulation years (policy period only)
    output_dir : str
        Output directory for saving the figure
    outlet : str
        Outlet subbasin for nitrogen load (default: "Sb6_2")
    start_year : int
        First year of the full simulation (default: 2005)
    warmup_years : int
        Number of warmup years before policy starts (default: 5)
    """
    fig, ax1 = plt.subplots(figsize=(12, 7))

    # Scenario configs
    scenario_cfg = [
        ("BAU", dc_social, COLORS["Social_Only"], "s"),
        ("Cap-and-Trade", dc_economic, COLORS["Economic_Only"], "^"),
        ("Hybrid", dc_social_econ, COLORS["Social+Economic"], "D"),
    ]

    years = np.array(years_array)
    n_scenarios = len(scenario_cfg)
    bar_width = 0.25
    offsets = np.arange(n_scenarios) - (n_scenarios - 1) / 2  # center bars

    # =============================================
    # Left y-axis: BMP Adoption Rate (%) — Bars
    # =============================================
    bar_handles = []
    for i, (label, dc, color, marker) in enumerate(scenario_cfg):
        adoption = np.array(dc.adoption_rate) * 100
        x_positions = years + offsets[i] * bar_width
        bars = ax1.bar(
            x_positions, adoption,
            width=bar_width, color=color, alpha=0.45,
            edgecolor=color, linewidth=0.8,
            label=f"{label} (Adoption)",
        )
        bar_handles.append(bars)

    ax1.set_xlabel("Years of Simulation", fontweight="bold", fontsize=12)
    ax1.set_ylabel("BMP Adoption Rate (%)", fontweight="bold", fontsize=12)
    ax1.set_ylim(0, 110)
    ax1.tick_params(axis="y")
    ax1.grid(True, alpha=0.2, linestyle="--", linewidth=0.5, zorder=0)

    # =============================================
    # Right y-axis: Nitrogen Reduction (%) — Lines
    # =============================================
    ax2 = ax1.twinx()

    nit_baseline = pd.DataFrame(dc_baseline.get_field("Nit_Y"))
    policy_start_idx = warmup_years
    baseline_loads = nit_baseline[outlet].iloc[policy_start_idx:].values

    line_handles = []
    for label, dc, color, marker in scenario_cfg:
        nit_scenario = pd.DataFrame(dc.get_field("Nit_Y"))
        scenario_loads = nit_scenario[outlet].iloc[policy_start_idx:].values
        reduction_pct = ((baseline_loads - scenario_loads) / baseline_loads) * 100

        line, = ax2.plot(
            years, reduction_pct,
            marker=marker, linestyle="-", color=color,
            linewidth=2.5, markersize=7, label=f"{label} (TN Reduction)",
            zorder=5,
        )
        line_handles.append(line)

    ax2.set_ylabel("TN Reduction (%)", fontweight="bold", fontsize=14)
    ax2.tick_params(axis="y")

    # =============================================
    # Combined legend
    # =============================================
    all_handles = list(bar_handles) + line_handles
    all_labels = [h.get_label() for h in all_handles]
    ax1.legend(all_handles, all_labels, loc="upper left",
               framealpha=0.95, edgecolor="black", fontsize=10)

    ax1.set_xlim(years[0] - 0.8, years[-1] + 0.8)
    ax1.set_xticks(years)

    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "Fig14_BMP_and_Nitrogen_Reduction.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    print("✓ Figure 14 saved: BMP Adoption Rate & Nitrogen Reduction (Dual Y-Axis)")


# ============================================================================
# FIGURE 15: MARKET DYNAMICS – DUAL-AXIS
# ============================================================================

def fig15_market_dynamics_dual_axis(
    dc_economic, dc_social_econ, years_array, output_dir
):
    """
    Figure 15: Market Dynamics – Dual-Axis Combined Panel (2 panels)

    Panel (a): Credit price (line, left axis) + Volume traded (bars, right axis)
    Panel (b): Market liquidity (total active participants = Buyers + Sellers)

    Uses colorblind-friendly palette consistent with other publication figures.

    Parameters
    ----------
    dc_economic : Data_collector
        Data collector from Cap-and-Trade (Economic Only) scenario
    dc_social_econ : Data_collector
        Data collector from Hybrid (Social + Economic) scenario
    years_array : array-like
        Array of simulation years (relative, e.g. 0–11)
    output_dir : str
        Output directory for saving figures
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 10), sharex=True)

    # ---- Extract data ----
    econ_prices = np.array(dc_economic.credit_price)
    hybrid_prices = np.array(dc_social_econ.credit_price)
    econ_volumes = np.array(dc_economic.market_volume)
    hybrid_volumes = np.array(dc_social_econ.market_volume)
    econ_buyers = np.array(dc_economic.num_buyers)
    econ_sellers = np.array(dc_economic.num_sellers)
    hybrid_buyers = np.array(dc_social_econ.num_buyers)
    hybrid_sellers = np.array(dc_social_econ.num_sellers)

    # Truncate to match years_array length
    n = len(years_array)
    econ_prices = econ_prices[:n]
    hybrid_prices = hybrid_prices[:n]
    econ_volumes = econ_volumes[:n]
    hybrid_volumes = hybrid_volumes[:n]
    econ_buyers = econ_buyers[:n]
    econ_sellers = econ_sellers[:n]
    hybrid_buyers = hybrid_buyers[:n]
    hybrid_sellers = hybrid_sellers[:n]

    years = np.array(years_array)
    bar_width = 0.35

    # ================================================================
    # Panel (a): Credit Price (line) + Volume Traded (bars) — Dual Axis
    # ================================================================
    ax1 = axes[0]
    ax1_twin = ax1.twinx()

    # Bars: Volume traded (on secondary axis, drawn first so lines are on top)
    bars_econ = ax1_twin.bar(
        years - bar_width / 2,
        econ_volumes,
        width=bar_width,
        color=COLORS["Economic_Only"],
        alpha=0.35,
        label="Cap-and-Trade Volume",
        edgecolor=COLORS["Economic_Only"],
        linewidth=0.8,
    )
    bars_hybrid = ax1_twin.bar(
        years + bar_width / 2,
        hybrid_volumes,
        width=bar_width,
        color=COLORS["Social+Economic"],
        alpha=0.35,
        label="Hybrid Volume",
        edgecolor=COLORS["Social+Economic"],
        linewidth=0.8,
    )

    # Lines: Credit price (on primary axis, drawn on top)
    # Use different linestyles + markers so overlapping lines are distinguishable
    ax1.plot(
        years,
        econ_prices,
        marker="^",
        linestyle="-",
        color=COLORS["Economic_Only"],
        linewidth=2.5,
        markersize=8,
        label="Cap-and-Trade Price",
        zorder=5,
    )
    ax1.plot(
        years,
        hybrid_prices,
        marker="D",
        linestyle="--",
        color=COLORS["Social+Economic"],
        linewidth=2.5,
        markersize=7,
        label="Hybrid Price",
        zorder=6,
    )

    # Axis labels and formatting
    ax1.set_ylabel("Credit Price ($/Mg TN)", fontweight="bold")
    ax1_twin.set_ylabel("Volume Traded (Mg)", fontweight="bold")
    ax1.set_title(
        "Credit Price and Trading Volume", fontweight="bold", pad=12
    )
    ax1.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

    # Combined legend (gather handles from both axes)
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(
        lines_1 + lines_2,
        labels_1 + labels_2,
        loc="upper center",
        framealpha=0.95,
        edgecolor="black",
        fontsize=12,
        ncol=2,
    )

    # Sub-figure label
    ax1.text(
        -0.08, 1.05, "(a)", transform=ax1.transAxes,
        fontsize=14, fontweight="bold", va="top",
    )

    # ================================================================
    # Panel (b): Market Liquidity — Active Participants (Buyers+Sellers)
    # ================================================================
    ax2 = axes[1]

    # Combined active participants per scenario
    econ_active = econ_buyers + econ_sellers
    hybrid_active = hybrid_buyers + hybrid_sellers

    ax2.plot(
        years,
        econ_active,
        marker="^",
        linestyle="-",
        color=COLORS["Economic_Only"],
        linewidth=2.5,
        markersize=7,
        label="Cap-and-Trade",
    )
    ax2.plot(
        years,
        hybrid_active,
        marker="D",
        linestyle="--",
        color=COLORS["Social+Economic"],
        linewidth=2.5,
        markersize=7,
        label="Hybrid",
    )

    ax2.set_xlabel("Years of Simulation", fontweight="bold")
    ax2.set_ylabel("Number of Active Traders", fontweight="bold")
    ax2.set_title(
        "Market Liquidity (Active Participants)", fontweight="bold", pad=12
    )
    ax2.legend(
        loc="best", framealpha=0.95, edgecolor="black", fontsize=12
    )
    ax2.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

    # Sub-figure label
    ax2.text(
        -0.08, 1.05, "(b)", transform=ax2.transAxes,
        fontsize=14, fontweight="bold", va="top",
    )

    # ---- Final layout ----
    ax2.set_xlim(years[0] - 0.5, years[-1] + 0.5)
    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "Fig15_Market_Dynamics_DualAxis.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    print("✓ Figure 15 saved: Market Dynamics (Dual-Axis)")


# ============================================================================
# FIGURE 17: MAC SUPPLY CURVE + SPATIAL MAP
# ============================================================================

def fig17_mac_curve_and_spatial(agts, output_dir, agt_ids=None):
    """
    Figure 17: Combined MAC Supply Curve + Spatial MAC Distribution (1×2).

    Panel (a): MAC supply curve with color-graded line (RdYlGn_r).
               No market price, penalty price, or profit zone overlays.
    Panel (b): Spatial MAC map using the same colormap.

    Parameters
    ----------
    agts : dict
        Agent dictionary (MAC is identical across scenarios)
    output_dir : str
        Output directory for saving figures
    agt_ids : list, optional
        List of agent IDs (default: 1 to 330)
    """
    print("Generating Combined MAC Curve + Spatial Map...")

    if agt_ids is None:
        agt_ids = list(range(1, 331))

    n_agents = len(agt_ids)

    # ================================================================
    # Extract data from agents
    # ================================================================
    curve_data = []
    for agt in agts.values():
        if agt.mac_per_mg != float("inf") and agt.bmp_capcity > 0:
            capacity_mg = agt.bmp_capcity * agt.potential_reduction_mg_per_unit
            curve_data.append({"mac": agt.mac_per_mg, "capacity": capacity_mg})

    if not curve_data:
        print("Warning: No valid data for MAC curve.")
        return

    df = pd.DataFrame(curve_data).sort_values("mac")
    df["cumulative_abatement"] = df["capacity"].cumsum()

    # Spatial MAC values per agent
    mac_spatial = pd.Series(index=agt_ids, dtype=float)
    for aid in agt_ids:
        if aid in agts and agts[aid].mac_per_mg != float("inf"):
            mac_spatial[aid] = agts[aid].mac_per_mg
        else:
            mac_spatial[aid] = np.nan

    # ================================================================
    # Shared colormap normalization
    # ================================================================
    cmap_name = "RdYlGn_r"
    cmap = plt.get_cmap(cmap_name)
    vmax = np.nanpercentile(mac_spatial.values, 95)
    norm = Normalize(vmin=0, vmax=vmax)

    # ================================================================
    # Create 1×2 figure
    # ================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ----------------------------------------------------------------
    # Panel (a): Color-mapped MAC Supply Curve
    # ----------------------------------------------------------------
    ax = axes[0]

    # Filter outliers (Q95 × 1.5, consistent with spatial heterogeneity)
    q95 = df["mac"].quantile(0.95)
    df_plot = df[df["mac"] <= q95 * 1.5].copy()
    x = df_plot["cumulative_abatement"].values
    y = df_plot["mac"].values

    # Build step-wise segments: for each agent block, draw horizontal
    # then vertical lines (step-post style)
    points_x = []
    points_y = []
    for i in range(len(x)):
        if i == 0:
            points_x.append(0)
            points_y.append(y[0])
        points_x.append(x[i])
        points_y.append(y[i])
        if i < len(x) - 1:
            points_x.append(x[i])
            points_y.append(y[i + 1])

    # Create segments for LineCollection
    pts = np.array([points_x, points_y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([pts[:-1], pts[1:]], axis=1)

    # Color each segment by its y-value (MAC)
    seg_colors = [(s[0, 1] + s[1, 1]) / 2.0 for s in segments]  # midpoint MAC

    lc = LineCollection(segments, cmap=cmap, norm=norm, linewidth=2.5)
    lc.set_array(np.array(seg_colors))
    ax.add_collection(lc)

    # Set axis limits
    ax.set_xlim(0, x[-1] * 1.02)
    ax.set_ylim(0, y[-1] * 1.05)

    ax.set_xlabel("Cumulative TN Abatement Potential (Mg)", fontsize=12)
    ax.set_ylabel("Abatement Cost ($/Mg)", fontsize=12)
    ax.set_title("(a) MAC Supply Curve", fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.5)

    # Remove top/right spines and tick marks for cleaner look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0)

    # ----------------------------------------------------------------
    # Panel (b): Spatial MAC Map
    # ----------------------------------------------------------------
    ax2 = axes[1]

    if MAP_AVAILABLE:
        try:
            map_obj = Map()
            n_fill = len(map_obj.agt_gpd) - n_agents
            map_obj.agt_gpd["value"] = list(mac_spatial.values) + [np.nan] * n_fill

            map_obj.add_agt_bound(lw=0.1, fixed=False)
            map_obj.add_ro_bound(lw=1, fixed=False)
            map_obj.add_gpd_col(
                "value",
                legend=True,
                vmin=0,
                vmax=vmax,
                cmap=cmap_name,
                fixed=False,
            )
            map_obj.plot(ax=ax2, show=False)
            ax2.set_title(
                "(b) Spatial MAC Distribution", fontsize=13, fontweight="bold"
            )
        except Exception as e:
            print(f"⚠ Error creating spatial map: {e}")
            ax2.bar(range(len(mac_spatial)), mac_spatial.values, alpha=0.7)
            ax2.set_xlabel("Agent ID")
            ax2.set_ylabel("MAC ($/Mg)")
            ax2.set_title(
                "(b) Spatial MAC Distribution", fontsize=12, fontweight="bold"
            )
    else:
        print("⚠ Skipping spatial panel: Map class not available")
        ax2.text(
            0.5, 0.5, "Map class not available",
            ha="center", va="center", transform=ax2.transAxes,
        )
        ax2.set_title(
            "(b) Spatial MAC Distribution", fontsize=12, fontweight="bold"
        )

    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "Fig17_MAC_Curve_Spatial.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    print("✓ Figure 17 saved: MAC Curve + Spatial Map")


# ============================================================================
# FIGURE 18: SPATIAL AGENT ACTIONS (3×3 GRID)
# ============================================================================

def fig18_spatial_actions_only(
    dc_social, dc_economic, dc_social_econ,
    output_dir, agt_ids=None
):
    """
    Figure 18: Spatial Agent Actions (3×3 Grid)
    Parameters
    ----------
    dc_social : Data_collector
        BAU scenario data collector
    dc_economic : Data_collector
        Cap-and-Trade scenario data collector
    dc_social_econ : Data_collector
        Hybrid scenario data collector
    output_dir : str
        Output directory for saving figures
    agt_ids : list, optional
        List of agent IDs (default: 1 to 330)
    """
    if not MAP_AVAILABLE:
        print("⚠ Skipping Figure 18: Map class not available")
        return

    print("Generating Spatial Actions Grid (3×3)...")

    if agt_ids is None:
        agt_ids = list(range(1, 331))

    n_agents = len(agt_ids)

    # --- Helper: count years each agent had a given compliance status ---
    def count_action(dc, action_values):
        cs = dc.get_field("compliance_status")
        counts = pd.Series(0, index=agt_ids, dtype=float)
        for col in cs.columns:
            for aid in agt_ids:
                if cs.loc[aid, col] in action_values:
                    counts[aid] += 1
        return counts

    # =============================================
    # Pre-compute action counts
    # =============================================
    abate_bau = count_action(dc_social, {"Abated"})
    abate_ct  = count_action(dc_economic, {"Abated"})
    abate_hyb = count_action(dc_social_econ, {"Abated"})

    buy_ct  = count_action(dc_economic, {"Bought", "Partial_Buy"})
    buy_hyb = count_action(dc_social_econ, {"Bought", "Partial_Buy"})

    pen_ct  = count_action(dc_economic, {"Penalized"})
    pen_hyb = count_action(dc_social_econ, {"Penalized"})

    # =============================================
    # Consistent color scales per row (action)
    # =============================================
    abate_vmax = max(abate_bau.max(), abate_ct.max(), abate_hyb.max(), 1)
    buy_vmax   = max(buy_ct.max(), buy_hyb.max(), 1)
    pen_vmax   = max(pen_ct.max(), pen_hyb.max(), 1)

    # =============================================
    # Layout: Rows = Scenarios, Columns = Actions
    # =============================================
    row_labels = ["BAU", "C&T", "HYB"]
    col_labels = ["Abate", "Buy", "Penalty"]

    n_rows, n_cols = 3, 3

    from matplotlib.gridspec import GridSpec
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    fig = plt.figure(figsize=(20, 17))
    gs = GridSpec(
        n_rows, n_cols + 1, figure=fig,
        height_ratios=[1] * n_rows,
        width_ratios=[0.04, 1, 1, 1],
        hspace=0.10, wspace=0.04,
    )

    # --- Row labels (BAU, C&T, HYB) ---
    for r, label in enumerate(row_labels):
        ax_lbl = fig.add_subplot(gs[r, 0])
        ax_lbl.set_facecolor("white")
        ax_lbl.text(
            0.5, 0.5, label,
            ha="center", va="center",
            fontsize=16, fontweight="bold",
            rotation=90,
            transform=ax_lbl.transAxes,
        )
        ax_lbl.set_xticks([])
        ax_lbl.set_yticks([])
        for spine in ax_lbl.spines.values():
            spine.set_visible(False)

    # =============================================
    # BAU row: Abate map (col 1) + bar chart (cols 2-3 merged)
    # =============================================

    # --- BAU Abate map ---
    ax_bau_map = fig.add_subplot(gs[0, 1])
    try:
        map_obj = Map()
        n_fill = len(map_obj.agt_gpd) - n_agents
        map_obj.agt_gpd["value"] = list(abate_bau.values) + [np.nan] * n_fill
        map_obj.add_agt_bound(lw=0.05, fixed=False)
        map_obj.add_ro_bound(lw=0.8, fixed=False)
        map_obj.add_gpd_col(
            "value", legend=False, vmin=0,
            vmax=abate_vmax if abate_vmax > 0 else 1,
            cmap="Greens", fixed=False,
        )
        map_obj.plot(ax=ax_bau_map, show=False)
    except Exception as e:
        print(f"⚠ Error creating BAU Abate map: {e}")
    for spine in ax_bau_map.spines.values():
        spine.set_edgecolor("#cccccc")
        spine.set_linewidth(0.8)
    ax_bau_map.text(
        0.02, 0.98, "(a)", transform=ax_bau_map.transAxes,
        fontsize=14, fontweight="bold", va="top", ha="left",
    )

    # --- Compact grouped bar chart (spans cols 2-3 in BAU row) ---
    green_mid = plt.get_cmap("Greens")(0.55)
    blue_mid  = plt.get_cmap("Blues")(0.55)
    red_mid   = plt.get_cmap("Reds")(0.55)

    total_abate_bau = abate_bau.sum()
    total_abate_ct  = abate_ct.sum()
    total_abate_hyb = abate_hyb.sum()
    total_buy_ct    = buy_ct.sum()
    total_buy_hyb   = buy_hyb.sum()
    total_pen_ct    = pen_ct.sum()
    total_pen_hyb   = pen_hyb.sum()

    ax_bar = fig.add_subplot(gs[0, 2:4])  # Span Buy + Penalty columns

    # Custom x-positions: BAU has 1 bar, C&T and HYB have 3 grouped bars each
    bw = 0.28  # bar width
    x_bau = 0.0
    x_ct = 0.75
    x_hyb = 1.78

    # Abate bars (all 3 scenarios)
    bars_a1 = ax_bar.bar(x_bau, total_abate_bau, bw,
                         color=green_mid, edgecolor="black", linewidth=0.8,
                         label="Abate")
    bars_a2 = ax_bar.bar(x_ct - bw, total_abate_ct, bw,
                         color=green_mid, edgecolor="black", linewidth=0.8)
    bars_a3 = ax_bar.bar(x_hyb - bw, total_abate_hyb, bw,
                         color=green_mid, edgecolor="black", linewidth=0.8)

    # Buy bars (C&T and HYB only)
    bars_b2 = ax_bar.bar(x_ct, total_buy_ct, bw,
                         color=blue_mid, edgecolor="black", linewidth=0.8,
                         label="Buy")
    bars_b3 = ax_bar.bar(x_hyb, total_buy_hyb, bw,
                         color=blue_mid, edgecolor="black", linewidth=0.8)

    # Penalty bars (C&T and HYB only)
    bars_p2 = ax_bar.bar(x_ct + bw, total_pen_ct, bw,
                         color=red_mid, edgecolor="black", linewidth=0.8,
                         label="Penalty")
    bars_p3 = ax_bar.bar(x_hyb + bw, total_pen_hyb, bw,
                         color=red_mid, edgecolor="black", linewidth=0.8)

    # Value labels on each bar
    all_bars = [bars_a1, bars_a2, bars_a3, bars_b2, bars_b3, bars_p2, bars_p3]
    for bars in all_bars:
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax_bar.text(
                    bar.get_x() + bar.get_width() / 2, h + 8,
                    f"{int(h)}", ha="center", va="bottom",
                    fontsize=10, fontweight="bold",
                )

    ax_bar.set_xticks([x_bau, x_ct, x_hyb])
    ax_bar.set_xticklabels(["BAU", "C&T", "HYB"], fontsize=12, fontweight="bold")
    ax_bar.set_ylabel("Total Compliance Actions", fontsize=12)
    #ax_bar.set_title("Cumulative Compliance Actions", fontsize=12, fontweight="bold")
    ax_bar.tick_params(axis="y", labelsize=12)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["bottom"].set_edgecolor("black")
    ax_bar.spines["bottom"].set_linewidth(1.5)
    ax_bar.spines["left"].set_edgecolor("black")
    ax_bar.spines["left"].set_linewidth(1.5)
    ax_bar.legend(fontsize=12, loc="upper center", framealpha=0.9)
    ax_bar.set_xlim(-0.4, x_hyb + bw + 0.4)
    ax_bar.text(
        0.02, 0.98, "(b)", transform=ax_bar.transAxes,
        fontsize=14, fontweight="bold", va="top", ha="left",
    )

    # =============================================
    # C&T and HYB rows: 3 maps each (Abate, Buy, Penalty)
    # =============================================
    row_data = {
        1: ([abate_ct,  buy_ct,  pen_ct],   ["Greens", "Blues", "Reds"],
            [abate_vmax, buy_vmax, pen_vmax]),
        2: ([abate_hyb, buy_hyb, pen_hyb],  ["Greens", "Blues", "Reds"],
            [abate_vmax, buy_vmax, pen_vmax]),
    }

    # Panel labels for C&T row (r=1) and HYB row (r=2)
    panel_labels = {
        (1, 0): "(c)", (1, 1): "(d)", (1, 2): "(e)",
        (2, 0): "(f)", (2, 1): "(g)", (2, 2): "(h)",
    }

    for r, (data_list, cmap_list, vmax_list) in row_data.items():
        for c in range(3):
            ax = fig.add_subplot(gs[r, c + 1])
            try:
                map_obj = Map()
                n_fill = len(map_obj.agt_gpd) - n_agents
                map_obj.agt_gpd["value"] = list(data_list[c].values) + [np.nan] * n_fill
                map_obj.add_agt_bound(lw=0.05, fixed=False)
                map_obj.add_ro_bound(lw=0.8, fixed=False)
                map_obj.add_gpd_col(
                    "value", legend=False, vmin=0,
                    vmax=vmax_list[c] if vmax_list[c] > 0 else 1,
                    cmap=cmap_list[c], fixed=False,
                )
                map_obj.plot(ax=ax, show=False)

                # Horizontal colorbar below each HYB (last row) map
                if r == n_rows - 1:
                    cax = inset_axes(
                        ax, width="80%", height="5%",
                        loc="lower center",
                        bbox_to_anchor=(0, -0.10, 1, 1),
                        bbox_transform=ax.transAxes,
                        borderpad=0,
                    )
                    sm = plt.cm.ScalarMappable(
                        cmap=plt.get_cmap(cmap_list[c]),
                        norm=Normalize(vmin=0, vmax=vmax_list[c] if vmax_list[c] > 0 else 1),
                    )
                    sm.set_array([])
                    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
                    cbar.ax.tick_params(labelsize=10)
                    cbar.set_label(
                        col_labels[c], fontsize=14, fontweight="bold",
                        labelpad=6,
                    )

            except Exception as e:
                print(f"⚠ Error creating map at [{r},{c}]: {e}")
            for spine in ax.spines.values():
                spine.set_edgecolor("#cccccc")
                spine.set_linewidth(0.8)
            # Add panel label
            lbl = panel_labels.get((r, c), "")
            if lbl:
                ax.text(
                    0.02, 0.98, lbl, transform=ax.transAxes,
                    fontsize=14, fontweight="bold", va="top", ha="left",
                )

    fig.savefig(
        os.path.join(output_dir, "Fig18_Spatial_Actions_Only.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    print("✓ Figure 18 saved: Spatial Actions Grid (3×3)")


# ============================================================================
# SUPPLEMENTARY: MAC DECOMPOSITION FIGURE
# ============================================================================

def fig_S1_mac_decomposition(agts, dc_baseline, output_dir, agt_ids=None,
                              start_year=2005, warmup_years=5):
    """
    Supplementary Figure S1: MAC Decomposition — Spatial Maps of Contributing Factors.

    Creates a 1×4 panel figure showing:
        (a) BMP Efficiency (%) — drawn from truncated normal [30%, 50%]
        (b) Cropland Area (ha) — determines BMP capacity
        (c) Baseline TN Load (Mg/yr) — per-agent baseline nitrogen load
        (d) Marginal Abatement Cost ($/Mg) — the resulting MAC

    MAC formula: MAC = BMP_unit_cost / (load_per_unit × efficiency)
    This figure shows how each factor contributes to MAC heterogeneity.

    Parameters
    ----------
    agts : dict
        Agent dictionary from any scenario (MAC is identical across scenarios)
    dc_baseline : Data_collector
        Baseline scenario data collector (for baseline TN load)
    output_dir : str
        Output directory for saving figures
    agt_ids : list, optional
        List of agent IDs (default: 1 to 330)
    start_year : int
        Simulation start year
    warmup_years : int
        Number of warmup years (baseline year = start_year + warmup_years - 1)
    """
    print("Generating MAC Decomposition Figure (Supplementary)...")

    if not MAP_AVAILABLE:
        print("⚠ Map class not available — skipping MAC decomposition figure.")
        return

    if agt_ids is None:
        agt_ids = list(range(1, 331))

    n_agents = len(agt_ids)

    # ================================================================
    # Extract per-agent data
    # ================================================================
    efficiency = pd.Series(index=agt_ids, dtype=float)
    cropland = pd.Series(index=agt_ids, dtype=float)
    mac_vals = pd.Series(index=agt_ids, dtype=float)

    for aid in agt_ids:
        if aid in agts:
            agt = agts[aid]
            efficiency[aid] = agt.potential_efficiency * 100  # Convert to %
            cropland[aid] = agt.cropland_area
            if agt.mac_per_mg != float("inf"):
                mac_vals[aid] = agt.mac_per_mg
            else:
                mac_vals[aid] = np.nan
        else:
            efficiency[aid] = np.nan
            cropland[aid] = np.nan
            mac_vals[aid] = np.nan

    # Baseline TN load per agent (from baseline simulation)
    # Use dc_baseline.Nit_Y_agt directly with iloc indexing (consistent with fig11)
    baseline_year_idx = warmup_years - 1  # Index 4 for 2009
    baseline_tn = pd.Series(index=agt_ids, dtype=float)

    if hasattr(dc_baseline, "Nit_Y_agt") and not dc_baseline.Nit_Y_agt.empty:
        nit_agt = dc_baseline.Nit_Y_agt
        for aid in agt_ids:
            if aid in nit_agt.columns:
                baseline_tn[aid] = nit_agt[aid].iloc[baseline_year_idx]
            else:
                baseline_tn[aid] = np.nan
    else:
        print("⚠ Baseline Nit_Y_agt not available for MAC Decomposition")
        for aid in agt_ids:
            baseline_tn[aid] = np.nan

    # ================================================================
    # Panel configuration
    # ================================================================
    panels = [
        ("(a) BMP Efficiency (%)", efficiency, "YlGn", 30, 50, "BMP Efficiency (%)"),
        ("(b) Cropland Area (ha)", cropland, "YlOrBr", None, None, "Area (ha)"),
        ("(c) Baseline TN Load (Mg/yr)", baseline_tn, "YlOrRd", None, None, "TN Load (Mg/yr)"),
        ("(d) MAC ($/Mg TN)", mac_vals, "RdYlGn_r", None, None, "MAC ($/Mg)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(22, 5.5))

    for idx, (title, data, cmap_name, vmin, vmax, cbar_label) in enumerate(panels):
        ax = axes[idx]

        if vmin is None:
            vmin = np.nanpercentile(data.values, 2)
        if vmax is None:
            vmax = np.nanpercentile(data.values, 95)

        try:
            map_obj = Map()
            n_fill = len(map_obj.agt_gpd) - n_agents
            map_obj.agt_gpd["value"] = list(data.values) + [np.nan] * n_fill

            map_obj.add_agt_bound(lw=0.1, fixed=False)
            map_obj.add_ro_bound(lw=1, fixed=False)
            map_obj.add_gpd_col(
                "value",
                legend=True,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap_name,
                fixed=False,
            )
            map_obj.plot(ax=ax, show=False)
            ax.set_title(title, fontsize=12, fontweight="bold")

            # Update colorbar label
            for child in ax.get_children():
                if hasattr(child, 'colorbar') and child.colorbar is not None:
                    child.colorbar.set_label(cbar_label, fontsize=10)

        except Exception as e:
            ax.text(0.5, 0.5, f"Map Error:\n{e}",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=9, color="red")
            ax.set_title(title, fontsize=12, fontweight="bold")

    plt.tight_layout()
    fig.savefig(
        os.path.join(output_dir, "FigS1_MAC_Decomposition.png"),
        dpi=300, bbox_inches="tight",
    )
    plt.close()
    print("✓ Supplementary Figure S1 saved: MAC Decomposition (BMP Efficiency, Cropland, TN Load, MAC)")


if __name__ == "__main__":
    print("This module provides publication-quality figure generation functions.")
    print(
        "Import and use the individual figure functions in your main simulation script."
    )
