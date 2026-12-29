"""
sobol_sensitivity_analysis.py

GLOBAL SENSITIVITY ANALYSIS FOR ABM USING SOBOL METHOD
=======================================================

Implements Sobol-based sensitivity analysis using SALib for:
- BAU: Social influence (a), Final reduction
- Cap_Trade: Discount factor, Learning rate, Final reduction, Epsilon
- Hybrid: All 5 parameters

Author: Madan Thapa Chhetri
Date: December 25, 2025

Revised for the Round 1 revision (November 2026):
- the revised decision model and the settings of the 600-run ensemble are used
  (no cost inflation, unlimited subsidy budget, annual BMP cost);
- parameters that are not varied take the paper's values (learning rate 0.725,
  discount factor 0.725, exploration rate 0.175);
- outputs come from revision_experiments.metrics.summarize_run, so TN reduction
  is the mean of the yearly percentages against the same-year baseline, and
  penalties and subsidies are reported separately from resource cost;
- runs are checkpointed so a long analysis can resume.

Fig. 7 of the revised paper uses sobol_sensitivity_fixed_target_penalty.py.
"""

import contextlib
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
from SALib.sample import saltelli
from SALib.analyze import sobol
import warnings

warnings.filterwarnings("ignore")

# Setup paths: local model code first, then the HydroCNHS package.
PROJ_PATH = Path(__file__).resolve().parent
HY_PATH = PROJ_PATH.parent
sys.path.insert(0, str(HY_PATH))
sys.path.insert(0, str(PROJ_PATH))

import hydrocnhs as hy
from abm_sim_integrated import run_baseline_scenario, run_integrated_abm_scenario
from util import load_pkl
from revision_experiments.config import Q_LEARNING
from revision_experiments.metrics import summarize_run

# ============================================================================
# CONFIGURATION
# ============================================================================

# Number of base samples (total = N * (D + 2) without second-order indices)
N_SAMPLES = 512
DEFAULT_OUTPUT_DIR = PROJ_PATH / "sensitivity_results_total_cost"
CHUNK_SIZE = 256  # runs per checkpoint
STRICT_SOBOL = False  # New analyses may require complete, finite paired samples.

# Fixed settings, matching the corrected reviewer ensemble
FIXED_PARAMS = {
    "epsilon_decay": Q_LEARNING["epsilon_decay"],
    "seed": 42,  # common random numbers across all parameter samples
    "subsidy_budget": None,
    "annual_max_budget": None,
    "inflation_rate": 0.0,
}

# Reference values for parameters a scenario does not vary
REFERENCE_PARAMS = {
    "a": 0.25,
    "final_target_reduction": 0.26,
    "penalty_multiplier": 1.5,
    "learning_rate": 0.725,
    "discount_factor": 0.725,
    "epsilon": 0.175,
}
REFERENCE_SUBSIDY = {
    "bau_subsidy_rate": 0.75,
    "ct_subsidy_rate": 0.25,
    "hybrid_social_rate": 0.50,
    "hybrid_economic_rate": 0.25,
}

# Outputs analyzed (all from summarize_run)
OUTPUTS = [
    "mean_annual_tn_reduction_pct",
    "final_year_tn_reduction_pct",
    "mean_adoption_pct",
    "resource_cost_musd",
    "resource_cost_per_pct_point_musd",
    "penalties_musd",
    "subsidies_musd",
]
PRIMARY_OUTPUT = "mean_annual_tn_reduction_pct"

# Scenario-specific parameter definitions
# Subsidy rate ranges:
#   - BAU: 0-85% (traditional cost-sharing programs)
#   - Cap_Trade: 0-50% (market-based incentives)
#   - Hybrid: 0-75% (combined approach)
PARAM_DEFINITIONS = {
    "BAU": {
        "num_vars": 3,
        "names": ["a", "final_target_reduction", "subsidy_rate"],
        "bounds": [[0.0, 0.4], [0.10, 0.40], [0.0, 0.85]],
    },
    "Cap_Trade": {
        "num_vars": 6,
        "names": ["discount_factor", "learning_rate", "final_target_reduction", "epsilon", "subsidy_rate", "penalty_multiplier"],
        "bounds": [[0.50, 0.95], [0.50, 0.95], [0.10, 0.40], [0.05, 0.30], [0.0, 0.50], [1.0, 5.0]],
    },
    "Hybrid": {
        "num_vars": 7,
        "names": ["a", "discount_factor", "learning_rate", "final_target_reduction", "epsilon", "subsidy_rate", "penalty_multiplier"],
        "bounds": [[0.0, 0.4], [0.50, 0.95], [0.50, 0.95], [0.10, 0.40], [0.05, 0.30], [0.0, 0.75], [1.0, 5.0]],
    },
}


# ============================================================================
# DATA LOADING
# ============================================================================


def load_model_data():
    """Load all necessary model data (same inputs as the reviewer ensemble)."""
    wd = PROJ_PATH / "exp7_abm"

    # Load data files (matching abm_sim_integrated.py structure)
    (model_dict, prec_nit, biomass_nit, Q_frac) = load_pkl(
        wd / "his_nit_sim_data.pkl"
    )
    (n_adj, n_sb, n_sb_ordered, cropland, beta_ab, id2sb) = load_pkl(
        wd / "abm_agt_attr.pkl"
    )

    return model_dict, prec_nit, biomass_nit, Q_frac, n_adj, cropland, beta_ab, id2sb



# ============================================================================
# SIMULATION WRAPPER
# ============================================================================


def run_single_simulation(
    param_values,
    param_names,
    policy_scenario,
    model_dict,
    prec_nit,
    biomass_nit,
    Q_frac,
    n_adj,
    cropland,
    beta_ab,
    id2sb,
    dc_baseline,
    run_id=0,
    seed=FIXED_PARAMS["seed"],
    bmp_cost_mode="annual",
):
    """
    Run a single ABM simulation with given parameter values.

    Parameters not varied in this scenario take the reference values of the
    corrected reviewer ensemble. Returns a dict with the output metrics.
    """
    params = dict(REFERENCE_PARAMS)
    params.update(zip(param_names, param_values))

    # The varied subsidy rate replaces the scenario's own rate(s); in Hybrid
    # it sets both stages, as in the submitted design.
    rates = dict(REFERENCE_SUBSIDY)
    if "subsidy_rate" in params:
        rate = params["subsidy_rate"]
        if policy_scenario == "BAU":
            rates["bau_subsidy_rate"] = rate
        elif policy_scenario == "Cap_Trade":
            rates["ct_subsidy_rate"] = rate
        elif policy_scenario == "Hybrid":
            rates["hybrid_social_rate"] = rate
            rates["hybrid_economic_rate"] = rate

    try:
        with open(os.devnull, "w") as devnull, \
                contextlib.redirect_stdout(devnull), \
                contextlib.redirect_stderr(devnull):
            dc, _agts = run_integrated_abm_scenario(
                model_dict=model_dict,
                prec_nit=prec_nit,
                biomass_nit=biomass_nit,
                Q_frac=Q_frac,
                n_adj=n_adj,
                cropland=cropland,
                beta_ab=beta_ab,
                id2sb=id2sb,
                dc_baseline=dc_baseline,
                policy_scenario=policy_scenario,
                subsidy_budget=FIXED_PARAMS["subsidy_budget"],
                annual_max_budget=FIXED_PARAMS["annual_max_budget"],
                final_target_reduction=params["final_target_reduction"],
                penalty_multiplier=params["penalty_multiplier"],
                inflation_rate=FIXED_PARAMS["inflation_rate"],
                a=params["a"],
                seed=seed,
                console=False,
                learning_rate=params["learning_rate"],
                discount_factor=params["discount_factor"],
                epsilon=params["epsilon"],
                epsilon_decay=FIXED_PARAMS["epsilon_decay"],
                bmp_cost_mode=bmp_cost_mode,
                q_init_mode="immediate_cost",
                **rates,
            )
        summary, _annual = summarize_run(dc_baseline, dc)
        tn = summary["mean_annual_tn_reduction_pct"]
        resource = summary["resource_cost_usd"]
        # Preserve primary decisions separately from realized market outcomes:
        # an adoption or purchase can also leave a residual penalty.
        actions = dc.selected_action.to_numpy(object)
        bought = dc.credit_bought_mg.to_numpy(float)
        penalty = dc.penalty_volume_mg.to_numpy(float)
        return {
            "run_id": run_id,
            "mean_annual_tn_reduction_pct": tn,
            "final_year_tn_reduction_pct": summary["final_year_tn_reduction_pct"],
            "mean_adoption_pct": 100.0 * summary["mean_adoption_rate"],
            "final_adoption_pct": 100.0 * summary["final_adoption_rate"],
            "resource_cost_musd": resource / 1e6,
            "resource_cost_per_pct_point_musd": (
                resource / 1e6 / tn if tn > 0 else np.nan
            ),
            "penalties_musd": summary["penalties_usd"] / 1e6,
            "subsidies_musd": summary["subsidies_usd"] / 1e6,
            "credit_traded_mg": summary["credit_traded_mg"],
            "resource_cost_per_mg_tn_reduced_usd": summary["resource_cost_per_mg_tn_reduced_usd"],
            "adopt_primary_agent_years": int(np.sum(actions == "Abate")),
            "buy_primary_agent_years": int(np.sum(actions == "Buy")),
            "penalty_primary_agent_years": int(np.sum(actions == "Penalty")),
            "purchased_credit_agent_years": int(np.sum(bought > 1e-9)),
            "paid_penalty_agent_years": int(np.sum(penalty > 1e-9)),
            "unfulfilled_demand_mg": summary["unfulfilled_demand_mg"],
            "success": True,
        }

    except Exception as e:
        print(f"Run {run_id} failed: {e}")
        failed = {name: np.nan for name in OUTPUTS}
        failed.update({"run_id": run_id, "success": False})
        return failed


# ============================================================================
# SENSITIVITY ANALYSIS
# ============================================================================


def run_sensitivity_analysis(policy_scenario, n_jobs=-1, output_dir=None,
                             n_samples=N_SAMPLES, seed=FIXED_PARAMS["seed"],
                             analyze_only=False, bmp_cost_mode="annual"):
    """
    Run Sobol sensitivity analysis for a given policy scenario.

    Simulations are run in chunks and appended to raw_results.csv, so an
    interrupted analysis resumes from the last completed chunk.

    Returns
    -------
    sobol_results : dict
        Sobol indices from SALib, keyed by output
    results_df : pd.DataFrame
        Raw results from all simulations
    """
    print(f"\n{'='*60}")
    print(f"SOBOL SENSITIVITY ANALYSIS: {policy_scenario}")
    print(f"{'='*60}")

    output_dir = (
        Path(output_dir or DEFAULT_OUTPUT_DIR) / bmp_cost_mode / policy_scenario
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    problem = PARAM_DEFINITIONS[policy_scenario]
    print(f"Parameters: {problem['names']}")
    print(f"Bounds: {problem['bounds']}")

    # Generate (or reload) the Saltelli sample
    sample_path = output_dir / "samples.npy"
    param_values = saltelli.sample(problem, n_samples, calc_second_order=False)
    if sample_path.exists():
        saved = np.load(sample_path)
        if saved.shape != param_values.shape or not np.allclose(saved, param_values):
            raise RuntimeError(
                f"{sample_path} does not match N={n_samples}. "
                "Use a new output directory."
            )
    else:
        np.save(sample_path, param_values)
    n_runs = len(param_values)
    print(f"Base samples: {n_samples}; total simulation runs: {n_runs}; seed: {seed}")

    raw_path = output_dir / "raw_results.csv"
    done = pd.read_csv(raw_path) if raw_path.exists() else pd.DataFrame()
    done_ids = set(done["run_id"]) if len(done) else set()
    todo = [i for i in range(n_runs) if i not in done_ids]
    print(f"Completed runs found: {len(done_ids)}; remaining: {len(todo)}")

    if todo and not analyze_only:
        print("\nLoading model data...")
        model_dict, prec_nit, biomass_nit, Q_frac, n_adj, cropland, beta_ab, id2sb = (
            load_model_data()
        )
        print("Running baseline scenario...")
        with open(os.devnull, "w") as devnull, contextlib.redirect_stdout(devnull):
            dc_baseline = run_baseline_scenario(model_dict, prec_nit, biomass_nit, Q_frac)

        for start in range(0, len(todo), CHUNK_SIZE):
            chunk = todo[start:start + CHUNK_SIZE]
            results = Parallel(n_jobs=n_jobs)(
                delayed(run_single_simulation)(
                    param_values[i], problem["names"], policy_scenario,
                    model_dict, prec_nit, biomass_nit, Q_frac, n_adj,
                    cropland, beta_ab, id2sb, dc_baseline,
                    run_id=i, seed=seed,
                    bmp_cost_mode=bmp_cost_mode,
                )
                for i in chunk
            )
            chunk_df = pd.DataFrame(results)
            for j, name in enumerate(problem["names"]):
                chunk_df[name] = param_values[chunk, j]
            chunk_df.to_csv(raw_path, mode="a", header=not raw_path.exists(),
                            index=False)
            print(f"  {start + len(chunk)}/{len(todo)} remaining runs complete")

    results_df = pd.read_csv(raw_path).sort_values("run_id").reset_index(drop=True)
    if len(results_df) != n_runs:
        print(f"Only {len(results_df)}/{n_runs} runs available; indices not computed.")
        return {}, results_df
    if STRICT_SOBOL:
        if results_df.run_id.tolist() != list(range(n_runs)):
            raise ValueError("Duplicate or missing Sobol run IDs")
        if not results_df.success.all():
            raise ValueError("A simulation failed; Sobol samples must not be imputed")
        for name in OUTPUTS:
            if not np.isfinite(results_df[name].to_numpy(dtype=float)).all():
                raise ValueError(f"Non-finite {name}; Sobol samples must not be imputed")
    print(f"\nRaw results: {raw_path}")

    sobol_results = {}
    for output_name in OUTPUTS:
        print(f"\nCalculating Sobol indices for: {output_name}")
        Y = results_df[output_name].values.astype(float)
        valid_mask = np.isfinite(Y)
        valid_pct = valid_mask.sum() / len(Y) * 100
        print(f"  Valid samples: {valid_mask.sum()}/{len(Y)} ({valid_pct:.1f}%)")

        if valid_pct < 50:
            print(f"  ERROR: <50% valid values, skipping {output_name}")
            continue
        elif valid_pct < 100:
            print(f"  WARNING: {100-valid_pct:.1f}% invalid values replaced by the median")

        Y_clean = Y.copy()
        Y_clean[~valid_mask] = np.nanmedian(Y)
        if np.nanvar(Y_clean) == 0:
            print(f"  Output is constant across samples; skipping {output_name}")
            continue

        try:
            si = sobol.analyze(problem, Y_clean, calc_second_order=False,
                               print_to_console=False)
            sobol_results[output_name] = si
            for i, name in enumerate(problem["names"]):
                print(f"    {name}: S1={si['S1'][i]:.4f} ± {si['S1_conf'][i]:.4f}, "
                      f"ST={si['ST'][i]:.4f} ± {si['ST_conf'][i]:.4f}")
        except Exception as e:
            print(f"  Error calculating indices: {e}")

    save_sobol_indices(sobol_results, problem["names"], output_dir)
    run_convergence_analysis(results_df, problem, output_dir, sobol_results)

    return sobol_results, results_df


def save_sobol_indices(sobol_results, param_names, output_dir):
    """Save Sobol indices to CSV with significance flags and interaction estimates."""
    rows = []
    for output_name, si in sobol_results.items():
        for i, param in enumerate(param_names):
            s1_val = si["S1"][i]
            s1_conf = si["S1_conf"][i]
            st_val = si["ST"][i]
            st_conf = si["ST_conf"][i]
            
            # Statistical significance (95% CI doesn't include 0)
            s1_significant = (s1_val - s1_conf) > 0
            st_significant = (st_val - st_conf) > 0
            
            # Interaction effect estimate
            interaction_effect = st_val - s1_val
            
            rows.append({
                "output": output_name,
                "parameter": param,
                "S1": s1_val,
                "S1_conf": s1_conf,
                "S1_significant": s1_significant,
                "ST": st_val,
                "ST_conf": st_conf,
                "ST_significant": st_significant,
                "interaction_effect": interaction_effect,
            })

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "sobol_indices.csv", index=False)
    print(f"\nSobol indices saved to {output_dir / 'sobol_indices.csv'}")


def plot_sobol_indices(sobol_results, param_names, scenario_name, output_dir):
    """Generate bar plots of Sobol indices."""
    for output_name, si in sobol_results.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # First-order indices
        ax = axes[0]
        x = np.arange(len(param_names))
        bars = ax.bar(x, si["S1"], yerr=si["S1_conf"], capsize=5, color="steelblue", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(param_names, rotation=45, ha="right")
        ax.set_ylabel("First-order Index (S1)")
        ax.set_title(f"First-order Sobol Indices\n{output_name}")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_ylim(-0.1, 1.1)

        # Total-order indices
        ax = axes[1]
        bars = ax.bar(x, si["ST"], yerr=si["ST_conf"], capsize=5, color="coral", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(param_names, rotation=45, ha="right")
        ax.set_ylabel("Total-order Index (ST)")
        ax.set_title(f"Total-order Sobol Indices\n{output_name}")
        ax.axhline(0, color="black", linewidth=0.5)
        ax.set_ylim(-0.1, 1.1)

        plt.suptitle(f"{scenario_name} Sensitivity Analysis", fontsize=14, fontweight="bold")
        plt.tight_layout()

        # Save
        safe_name = output_name.replace("/", "_").replace(" ", "_")
        plt.savefig(output_dir / f"sobol_{safe_name}.png", dpi=300, bbox_inches="tight")
        plt.close()

    print(f"Plots saved to {output_dir}")


# ============================================================================
# CONVERGENCE DIAGNOSTICS
# ============================================================================


def run_convergence_analysis(results_df, problem, output_dir, sobol_results=None):
    """
    Run convergence diagnostics to assess the stability of Sobol indices.
    
    This function uses the confidence intervals from the SALib analysis to 
    assess whether indices are stable. Narrow confidence intervals relative
    to the index value indicate convergence.
    
    Parameters
    ----------
    results_df : pd.DataFrame
        Raw simulation results with outputs and parameter values
    problem : dict
        SALib problem definition
    output_dir : Path
        Output directory for plots
    sobol_results : dict, optional
        Pre-computed Sobol results (if available)
    """
    from SALib.analyze import sobol
    
    print(f"\n{'='*60}")
    print("CONVERGENCE DIAGNOSTICS")
    print(f"{'='*60}")
    
    total_runs = len(results_df)
    n_params = problem["num_vars"]
    
    outputs = OUTPUTS
    
    # If sobol_results not passed, compute them
    if sobol_results is None:
        sobol_results = {}
        for output_name in outputs:
            Y = results_df[output_name].values
            valid_mask = np.isfinite(Y)
            
            if valid_mask.sum() < len(Y) * 0.5:
                continue
            
            Y_clean = Y.copy()
            Y_clean[~valid_mask] = np.nanmedian(Y)
            
            try:
                si = sobol.analyze(problem, Y_clean, calc_second_order=False, print_to_console=False)
                sobol_results[output_name] = si
            except Exception as e:
                print(f"  Error computing indices for {output_name}: {e}")
    
    # Analyze stability using confidence intervals
    print(f"\n  Assessing index stability using confidence intervals...")
    print(f"  Sample size: N = {total_runs} runs")
    print(f"  Parameters: {n_params}")
    
    # Primary output analysis
    primary_output = PRIMARY_OUTPUT
    if primary_output not in sobol_results:
        print("  ERROR: Primary output not available for convergence analysis.")
        return
    
    si = sobol_results[primary_output]
    
    print(f"\n  STABILITY ANALYSIS (mean annual TN reduction %):")
    print(f"  {'Parameter':<25} {'S1':<10} {'S1 CI':<10} {'CV S1':<10} {'ST':<10} {'ST CI':<10} {'CV ST':<10} {'Stable?':<10}")
    print(f"  {'-'*95}")
    
    stability_data = []
    for i, param in enumerate(problem["names"]):
        s1_val = si["S1"][i]
        s1_conf = si["S1_conf"][i]
        st_val = si["ST"][i]
        st_conf = si["ST_conf"][i]
        
        # Coefficient of variation: CI relative to value
        # Lower CV indicates more stable estimates
        s1_cv = s1_conf / max(abs(s1_val), 0.01)
        st_cv = st_conf / max(abs(st_val), 0.01)
        
        # Stability criteria:
        # 1. CV < 0.5 (confidence interval less than 50% of value)
        # 2. Or if value is very small (<0.05), CI must be < 0.1
        s1_stable = (s1_cv < 0.5) or (abs(s1_val) < 0.05 and s1_conf < 0.1)
        st_stable = (st_cv < 0.5) or (abs(st_val) < 0.05 and st_conf < 0.1)
        
        is_stable = s1_stable and st_stable
        stable_str = "✓" if is_stable else "✗"
        
        print(f"  {param:<25} {s1_val:>8.4f}   {s1_conf:>8.4f}   {s1_cv:>8.2f}   {st_val:>8.4f}   {st_conf:>8.4f}   {st_cv:>8.2f}   {stable_str:<10}")
        
        stability_data.append({
            "parameter": param,
            "S1": s1_val,
            "S1_conf": s1_conf,
            "S1_cv": s1_cv,
            "S1_stable": s1_stable,
            "ST": st_val,
            "ST_conf": st_conf,
            "ST_cv": st_cv,
            "ST_stable": st_stable,
            "stable": is_stable
        })
    
    # Save stability analysis
    stability_df = pd.DataFrame(stability_data)
    stability_df.to_csv(output_dir / "convergence_stability.csv", index=False)
    print(f"\n  Stability analysis saved to {output_dir / 'convergence_stability.csv'}")
    
    # Plot confidence intervals
    plot_stability_bars(sobol_results[primary_output], problem["names"], output_dir)
    
    # Overall assessment
    n_stable = sum(1 for row in stability_data if row["stable"])
    n_total = len(stability_data)
    
    print(f"\n  OVERALL ASSESSMENT: {n_stable}/{n_total} parameters have stable indices")
    if n_stable == n_total:
        print("  ✓ All indices appear well-converged at this sample size.")
    elif n_stable >= n_total * 0.8:
        print("  ◐ Most indices are stable. Results are generally reliable.")
    else:
        print("  ⚠ Many indices have wide confidence intervals. Consider increasing N.")


def plot_stability_bars(si, param_names, output_dir):
    """Plot Sobol indices with error bars to visualize stability."""
    
    n_params = len(param_names)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    x = np.arange(n_params)
    width = 0.6
    
    # S1 plot
    ax = axes[0]
    colors_s1 = ['green' if (si["S1"][i] - si["S1_conf"][i]) > 0 else 'gray' for i in range(n_params)]
    bars = ax.bar(x, si["S1"], width, yerr=si["S1_conf"], capsize=5, color=colors_s1, alpha=0.8, edgecolor='black')
    ax.set_xticks(x)
    ax.set_xticklabels(param_names, rotation=45, ha="right")
    ax.set_ylabel("First-order Index (S1)")
    ax.set_title("First-order Sobol Indices with 95% CI\n(Green = Significant)")
    ax.axhline(0, color="black", linewidth=0.5, linestyle='--')
    ax.set_ylim(-0.2, 1.2)
    ax.grid(True, alpha=0.3, axis='y')
    
    # ST plot
    ax = axes[1]
    colors_st = ['coral' if (si["ST"][i] - si["ST_conf"][i]) > 0 else 'gray' for i in range(n_params)]
    bars = ax.bar(x, si["ST"], width, yerr=si["ST_conf"], capsize=5, color=colors_st, alpha=0.8, edgecolor='black')
    ax.set_xticks(x)
    ax.set_xticklabels(param_names, rotation=45, ha="right")
    ax.set_ylabel("Total-order Index (ST)")
    ax.set_title("Total-order Sobol Indices with 95% CI\n(Coral = Significant)")
    ax.axhline(0, color="black", linewidth=0.5, linestyle='--')
    ax.set_ylim(-0.2, 1.2)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle("Convergence Assessment: Sobol Indices with Confidence Intervals\n(Mean annual TN reduction %)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "convergence_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"  Convergence plot saved to {output_dir / 'convergence_diagnostics.png'}")


# ============================================================================
# COMPARATIVE ANALYSIS
# ============================================================================


def run_combined_analysis(all_results, output_dir):
    """
    Create comparative visualization across all scenarios.

    Parameters
    ----------
    all_results : dict
        Dict of {scenario_name: (sobol_results, results_df)}
    output_dir : Path
        Output directory
    """
    print(f"\n{'='*60}")
    print("COMBINED COMPARATIVE ANALYSIS")
    print(f"{'='*60}")

    output_dir = Path(output_dir) / "Combined"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all unique parameters
    all_params = set()
    for scenario, (sobol_res, _) in all_results.items():
        all_params.update(PARAM_DEFINITIONS[scenario]["names"])

    # Focus on nitrogen reduction for comparative plot
    output_name = PRIMARY_OUTPUT

    fig, ax = plt.subplots(figsize=(12, 6))

    scenarios = list(all_results.keys())
    x_offset = 0
    x_ticks = []
    x_labels = []
    colors = {"BAU": "blue", "Cap_Trade": "red", "Hybrid": "green"}

    for scenario in scenarios:
        sobol_res, _ = all_results[scenario]
        if output_name not in sobol_res:
            continue

        si = sobol_res[output_name]
        params = PARAM_DEFINITIONS[scenario]["names"]

        x = np.arange(len(params)) + x_offset
        bars = ax.bar(
            x,
            si["ST"],
            yerr=si["ST_conf"],
            capsize=3,
            color=colors.get(scenario, "gray"),
            alpha=0.7,
            label=scenario,
            width=0.8,
        )

        x_ticks.extend(x)
        x_labels.extend([f"{p}\n({scenario})" for p in params])
        x_offset += len(params) + 1

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Total-order Sobol Index (ST)")
    ax.set_title("Comparative Parameter Importance Across Scenarios\n(Mean annual TN reduction %)", fontweight="bold")
    ax.legend(loc="upper right")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_ylim(-0.1, 1.1)

    plt.tight_layout()
    plt.savefig(output_dir / "comparative_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Summary table
    rows = []
    for scenario in scenarios:
        sobol_res, results_df = all_results[scenario]
        params = PARAM_DEFINITIONS[scenario]["names"]

        for output_metric in sobol_res.keys():
            si = sobol_res[output_metric]
            for i, param in enumerate(params):
                rows.append({
                    "Scenario": scenario,
                    "Output": output_metric,
                    "Parameter": param,
                    "S1": si["S1"][i],
                    "S1_conf": si["S1_conf"][i],
                    "ST": si["ST"][i],
                    "ST_conf": si["ST_conf"][i],
                })

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(output_dir / "combined_sobol_summary.csv", index=False)
    print(f"\nCombined summary saved to {output_dir / 'combined_sobol_summary.csv'}")

    # Create ranking table
    create_importance_ranking(summary_df, output_dir)


def create_importance_ranking(summary_df, output_dir):
    """Create importance ranking table."""
    if summary_df.empty:
        print("  ⚠ No Sobol results available for ranking.")
        return
    # For each scenario and output, rank parameters by ST
    rankings = []

    for scenario in summary_df["Scenario"].unique():
        for output in summary_df["Output"].unique():
            subset = summary_df[(summary_df["Scenario"] == scenario) & (summary_df["Output"] == output)]
            subset = subset.sort_values("ST", ascending=False)

            for rank, (_, row) in enumerate(subset.iterrows(), 1):
                rankings.append({
                    "Scenario": scenario,
                    "Output": output,
                    "Rank": rank,
                    "Parameter": row["Parameter"],
                    "ST": row["ST"],
                    "Significance": "High" if row["ST"] > 0.2 else ("Medium" if row["ST"] > 0.05 else "Low"),
                })

    ranking_df = pd.DataFrame(rankings)
    ranking_df.to_csv(output_dir / "parameter_ranking.csv", index=False)

    # Pretty print
    print("\n" + "="*60)
    print("PARAMETER IMPORTANCE RANKING")
    print("="*60)

    for scenario in ranking_df["Scenario"].unique():
        print(f"\n{scenario}:")
        subset = ranking_df[(ranking_df["Scenario"] == scenario) & (ranking_df["Output"] == PRIMARY_OUTPUT)]
        for _, row in subset.iterrows():
            print(f"  {row['Rank']}. {row['Parameter']}: ST={row['ST']:.3f} ({row['Significance']})")


# ============================================================================
# MAIN EXECUTION
# ============================================================================


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Sobol Sensitivity Analysis for ABM")
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=["BAU", "Cap_Trade", "Hybrid"],
        help="Scenarios to analyze",
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=-1,
        help="Number of parallel jobs (-1 = all cores)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for results (default: sensitivity_results_total_cost)",
    )
    parser.add_argument(
        "--n_samples",
        type=int,
        default=N_SAMPLES,
        help="Saltelli base sample size N",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=FIXED_PARAMS["seed"],
        help="Model seed shared by all parameter samples",
    )
    parser.add_argument(
        "--analyze_only",
        action="store_true",
        help="Compute indices from saved raw results without new runs",
    )
    parser.add_argument(
        "--bmp_cost_mode",
        choices=("annual", "contract_start"),
        default="annual",
        help="BMP accounting mode for this Sobol analysis",
    )

    args = parser.parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUTPUT_DIR

    # Run analysis for each scenario
    all_results = {}

    for scenario in args.scenarios:
        sobol_res, results_df = run_sensitivity_analysis(
            scenario, n_jobs=args.n_jobs, output_dir=output_dir,
            n_samples=args.n_samples, seed=args.seed,
            analyze_only=args.analyze_only,
            bmp_cost_mode=args.bmp_cost_mode,
        )
        all_results[scenario] = (sobol_res, results_df)

    # Combined analysis
    if len(all_results) > 1 and all(res for res, _ in all_results.values()):
        run_combined_analysis(all_results, output_dir)

    print("\n" + "="*60)
    print("SENSITIVITY ANALYSIS COMPLETE")
    print("="*60)
    print(f"Results saved to: {output_dir}")
