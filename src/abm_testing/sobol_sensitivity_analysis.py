"""
GLOBAL SENSITIVITY ANALYSIS FOR ABM USING SOBOL METHOD
Implements Sobol-based sensitivity analysis using SALib for:
- BAU: Social influence (a), Final reduction
- Cap_Trade: Discount factor, Learning rate, Final reduction, Epsilon, penalty_multiplier
- Hybrid: All 6 parameters

Author: Madan Thapa Chhetri
Date: December 25, 2025
"""
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from SALib.sample import saltelli
from SALib.analyze import sobol
import warnings

warnings.filterwarnings("ignore")

# Setup paths
HY_PATH = Path(
    "/Users/madanthapachhetri/Lehigh University Dropbox/Madan Thapa Chhetri/Project1/PhD Research/Github_upload/HydroCNHS/src"
)
sys.path.insert(0, str(HY_PATH))

import hydrocnhs as hy
from abm_sim_integrated import run_baseline_scenario, run_integrated_abm_scenario
from util import load_pkl

# CONFIGURATION
# Number of base samples (total = N * (2D + 2) where D = num parameters)
N_SAMPLES = 512

# Fixed parameters (not varied in sensitivity analysis)
FIXED_PARAMS = {
    "epsilon_decay": 0.90,
    # penalty_multiplier: varied for Cap_Trade/Hybrid [1.0, 5.0]; BAU doesn't use it
    "bau_subsidy_rate": 0.75,
    "ct_subsidy_rate": 0.25,
    "hybrid_social_rate": 0.50,
    "hybrid_economic_rate": 0.25,
    "seed": 42,
    "subsidy_budget": 10_000_000,
    "annual_max_budget": 1_000_000,
    "inflation_rate": 0.02,
}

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
        "bounds": [[0.85, 0.99], [0.05, 0.30], [0.10, 0.40], [0.1, 1.0], [0.0, 0.50], [1.0, 5.0]],
    },
    "Hybrid": {
        "num_vars": 7,
        "names": ["a", "discount_factor", "learning_rate", "final_target_reduction", "epsilon", "subsidy_rate", "penalty_multiplier"],
        "bounds": [[0.0, 0.4], [0.85, 0.99], [0.05, 0.30], [0.10, 0.40], [0.1, 1.0], [0.0, 0.75], [1.0, 5.0]],
    },
}

# DATA LOADING
def load_model_data():
    """Load all necessary model data."""
    proj_path = HY_PATH / "abm_testing"
    wd = proj_path / "exp7_abm"

    # Load data files (matching abm_sim_integrated.py structure)
    (model_dict, prec_nit, biomass_nit, Q_frac) = load_pkl(
        wd / "his_nit_sim_data.pkl"
    )
    (n_adj, n_sb, n_sb_ordered, cropland, beta_ab, id2sb) = load_pkl(
        wd / "abm_agt_attr.pkl"
    )

    return model_dict, prec_nit, biomass_nit, Q_frac, n_adj, cropland, beta_ab, id2sb

# SIMULATION WRAPPER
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
):
    """
    Run a single ABM simulation with given parameter values.

    Returns dict with output metrics.
    """
    # Build parameter dict from varied parameters
    params = {}
    for name, value in zip(param_names, param_values):
        params[name] = value

    # Fill in fixed parameters
    for key, val in FIXED_PARAMS.items():
        if key not in params:
            params[key] = val

    # Set defaults for parameters not in this scenario
    if "a" not in params:
        params["a"] = 0.25
    if "discount_factor" not in params:
        params["discount_factor"] = 0.95
    if "learning_rate" not in params:
        params["learning_rate"] = 0.1
    if "epsilon" not in params:
        params["epsilon"] = 0.8
    if "penalty_multiplier" not in params:
        params["penalty_multiplier"] = 1.5  # Default for BAU (not used but needed by PolicyManager)
    if "subsidy_rate" not in params:
        params["subsidy_rate"] = 0.50  # Default 50% if not varied

    # Map the subsidy_rate to scenario-specific subsidy parameter
    subsidy_rate = params.get("subsidy_rate", 0.50)

    try:
        # Run simulation (suppressing console output)
        dc, agts = run_integrated_abm_scenario(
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
            subsidy_budget=params["subsidy_budget"],
            annual_max_budget=params["annual_max_budget"],
            final_target_reduction=params["final_target_reduction"],
            penalty_multiplier=params["penalty_multiplier"],
            inflation_rate=params["inflation_rate"],
            a=params["a"],
            # Use a fixed seed (no stochastic variation)
            seed=params["seed"],
            #seed=params["seed"] + run_id,  # Vary seed for stochasticity
            console=False,
            learning_rate=params["learning_rate"],
            discount_factor=params["discount_factor"],
            epsilon=params["epsilon"],
            epsilon_decay=params["epsilon_decay"],
            # Use the varied subsidy_rate for the appropriate scenario
            bau_subsidy_rate=subsidy_rate if policy_scenario == "BAU" else params["bau_subsidy_rate"],
            ct_subsidy_rate=subsidy_rate if policy_scenario == "Cap_Trade" else params["ct_subsidy_rate"],
            hybrid_social_rate=subsidy_rate if policy_scenario == "Hybrid" else params["hybrid_social_rate"],
            hybrid_economic_rate=subsidy_rate if policy_scenario == "Hybrid" else params["hybrid_economic_rate"],
        )

        # Extract output metrics
        # 1. Nitrogen Reduction (%) — mean across all policy years
        #    Compares each year's policy load to the counterfactual baseline
        #    load for that same year, then averages across the full period.
        nit_Y = pd.DataFrame(dc.get_field("Nit_Y"))
        baseline_nit = pd.DataFrame(dc_baseline.get_field("Nit_Y"))

        outlet = "Sb6_2"
        # Exclude warmup years (2005–2009 = first 5 years, index 0–4)
        # Only use policy-active years (2010–2021 = index 5 onward)
        warmup_years = 5
        policy_loads = nit_Y[outlet].values[warmup_years:]
        baseline_loads = baseline_nit[outlet].values[warmup_years:]
        # Compute year-by-year reduction, then take the mean
        annual_reductions = []
        for bl, pl in zip(baseline_loads, policy_loads):
            if bl > 0:
                annual_reductions.append(((bl - pl) / bl) * 100)
            else:
                annual_reductions.append(0.0)
        nitrogen_reduction_pct = np.mean(annual_reductions)

        # 2. BMP Adoption Rate (%)
        # Safer handling: check if list exists and is non-empty
        if hasattr(dc, 'adoption_rate') and dc.adoption_rate and len(dc.adoption_rate) > 0:
            adoption_rate = dc.adoption_rate[-1] * 100
        else:
            adoption_rate = 0.0

        # 3. Total Policy Cost ($)
        total_cost = dc.subsidy_spent_total[-1] if dc.subsidy_spent_total else 0
        total_penalties = sum(dc.total_penalties) if hasattr(dc, "total_penalties") and dc.total_penalties else 0
        total_policy_cost = total_cost + total_penalties

        # 4. Cost-Effectiveness ($/Mg reduced)
        # Use final-year loads for cost-effectiveness (total cost / total Mg reduced)
        final_baseline = baseline_loads[-1]
        final_policy = policy_loads[-1]
        total_reduction_mg = final_baseline - final_policy
        if total_reduction_mg > 0:
            cost_effectiveness = total_policy_cost / total_reduction_mg
        else:
            cost_effectiveness = np.nan  # Use NaN instead of inf for Sobol analysis

        return {
            "run_id": run_id,
            "nitrogen_reduction_pct": nitrogen_reduction_pct,
            "adoption_rate": adoption_rate,
            "total_policy_cost": total_policy_cost,
            "cost_effectiveness": cost_effectiveness,
            "success": True,
        }

    except Exception as e:
        print(f"Run {run_id} failed: {e}")
        return {
            "run_id": run_id,
            "nitrogen_reduction_pct": np.nan,
            "adoption_rate": np.nan,
            "total_policy_cost": np.nan,
            "cost_effectiveness": np.nan,
            "success": False,
        }


# SENSITIVITY ANALYSIS
def run_sensitivity_analysis(policy_scenario, n_jobs=-1, output_dir=None):
    """
    Run Sobol sensitivity analysis for a given policy scenario.

    Parameters
    ----------
    policy_scenario : str
        One of "BAU", "Cap_Trade", "Hybrid"
    n_jobs : int
        Number of parallel jobs (-1 = all cores)
    output_dir : str
        Directory for output files

    Returns
    -------
    si : dict
        Sobol indices from SALib
    results_df : pd.DataFrame
        Raw results from all simulations
    """
    print(f"\n{'='*60}")
    print(f"SOBOL SENSITIVITY ANALYSIS: {policy_scenario}")
    print(f"{'='*60}")

    # Create output directory
    if output_dir is None:
        output_dir = HY_PATH / "abm_testing" / "sensitivity_results" / policy_scenario
    else:
        output_dir = Path(output_dir) / policy_scenario
    output_dir.mkdir(parents=True, exist_ok=True)

    # Define problem
    problem = PARAM_DEFINITIONS[policy_scenario]
    print(f"Parameters: {problem['names']}")
    print(f"Bounds: {problem['bounds']}")

    # Generate Saltelli samples
    print(f"\nGenerating {N_SAMPLES} base samples...")
    param_values = saltelli.sample(problem, N_SAMPLES, calc_second_order=False)
    n_runs = len(param_values)
    print(f"Total simulation runs: {n_runs}")

    # Load model data
    print("\nLoading model data...")
    model_dict, prec_nit, biomass_nit, Q_frac, n_adj, cropland, beta_ab, id2sb = (
        load_model_data()
    )

    # Run baseline
    print("Running baseline scenario...")
    dc_baseline = run_baseline_scenario(model_dict, prec_nit, biomass_nit, Q_frac)

    # Run simulations in parallel
    print(f"\nRunning {n_runs} simulations in parallel (n_jobs={n_jobs})...")

    results = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(run_single_simulation)(
            param_values[i],
            problem["names"],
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
            run_id=i,
        )
        for i in range(n_runs)
    )

    # Convert to DataFrame
    results_df = pd.DataFrame(results)

    # Add parameter values to results
    for i, name in enumerate(problem["names"]):
        results_df[name] = param_values[:, i]

    # Save raw results
    results_df.to_csv(output_dir / "raw_results.csv", index=False)
    print(f"\nRaw results saved to {output_dir / 'raw_results.csv'}")

    # Calculate Sobol indices for each output
    outputs = ["nitrogen_reduction_pct", "adoption_rate", "cost_effectiveness", "total_policy_cost"]
    sobol_results = {}

    for output_name in outputs:
        print(f"\nCalculating Sobol indices for: {output_name}")

        # Get output values (handle NaN/inf)
        Y = results_df[output_name].values
        valid_mask = np.isfinite(Y)
        valid_pct = valid_mask.sum() / len(Y) * 100

        # Log the percentage of valid values
        print(f"  Valid samples: {valid_mask.sum()}/{len(Y)} ({valid_pct:.1f}%)")

        if valid_pct < 50:
            print(f"  ERROR: <50% valid values, skipping {output_name}")
            print(f"  Consider checking model convergence or parameter bounds.")
            continue
        elif valid_pct < 80:
            print(f"  WARNING: {100-valid_pct:.1f}% invalid values - results may be less reliable")

        # Replace inf/nan with median for analysis
        Y_clean = Y.copy()
        Y_clean[~valid_mask] = np.nanmedian(Y)

        # Calculate Sobol indices
        try:
            si = sobol.analyze(problem, Y_clean, calc_second_order=False, print_to_console=False)
            sobol_results[output_name] = si

            # Print results with confidence interval interpretation
            print(f"\n  First-order indices (S1) - Direct parameter effects:")
            for i, name in enumerate(problem["names"]):
                s1_val = si['S1'][i]
                s1_conf = si['S1_conf'][i]
                # Statistical significance: CI doesn't cross zero
                is_significant = (s1_val - s1_conf) > 0
                sig_flag = "*" if is_significant else " "
                print(f"    {sig_flag} {name}: {s1_val:.4f} ± {s1_conf:.4f}")

            print(f"\n  Total-order indices (ST) - Including interactions:")
            for i, name in enumerate(problem["names"]):
                st_val = si['ST'][i]
                st_conf = si['ST_conf'][i]
                s1_val = si['S1'][i]
                # Statistical significance: CI doesn't cross zero
                is_significant = (st_val - st_conf) > 0
                sig_flag = "*" if is_significant else " "
                # Interaction assessment: ST - S1 indicates interaction effects
                interaction = st_val - s1_val
                interaction_note = f" [Interaction: {interaction:.4f}]" if interaction > 0.05 else ""
                print(f"    {sig_flag} {name}: {st_val:.4f} ± {st_conf:.4f}{interaction_note}")

            print(f"\n  Legend: * = statistically significant (95% CI > 0)")

        except Exception as e:
            print(f"  Error calculating indices: {e}")

    # Save Sobol indices
    save_sobol_indices(sobol_results, problem["names"], output_dir)

    # Generate plots
    plot_sobol_indices(sobol_results, problem["names"], policy_scenario, output_dir)

    # Run convergence diagnostics
    run_convergence_analysis(results_df, problem, output_dir)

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


# CONVERGENCE DIAGNOSTICS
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
    
    outputs = ["nitrogen_reduction_pct", "adoption_rate", "cost_effectiveness", "total_policy_cost"]
    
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
    primary_output = "nitrogen_reduction_pct"
    if primary_output not in sobol_results:
        print("  ERROR: Primary output not available for convergence analysis.")
        return
    
    si = sobol_results[primary_output]
    
    print(f"\n  STABILITY ANALYSIS (Nitrogen Reduction %):")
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
        print("  ✓ All indices appear well-converged. N=512 is sufficient.")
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
    
    plt.suptitle("Convergence Assessment: Sobol Indices with Confidence Intervals\n(Nitrogen Reduction %)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "convergence_diagnostics.png", dpi=300, bbox_inches="tight")
    plt.close()
    
    print(f"  Convergence plot saved to {output_dir / 'convergence_diagnostics.png'}")

# COMPARATIVE ANALYSIS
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
    output_name = "nitrogen_reduction_pct"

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
    ax.set_title("Comparative Parameter Importance Across Scenarios\n(Nitrogen Reduction %)", fontweight="bold")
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
        subset = ranking_df[(ranking_df["Scenario"] == scenario) & (ranking_df["Output"] == "nitrogen_reduction_pct")]
        for _, row in subset.iterrows():
            print(f"  {row['Rank']}. {row['Parameter']}: ST={row['ST']:.3f} ({row['Significance']})")


# MAIN EXECUTION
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
        help="Output directory for results",
    )

    args = parser.parse_args()

    # Setup output directory
    if args.output_dir is None:
        output_dir = HY_PATH / "abm_testing" / "sensitivity_results"
    else:
        output_dir = Path(args.output_dir)

    # Run analysis for each scenario
    all_results = {}

    for scenario in args.scenarios:
        sobol_res, results_df = run_sensitivity_analysis(
            scenario, n_jobs=args.n_jobs, output_dir=output_dir
        )
        all_results[scenario] = (sobol_res, results_df)

    # Combined analysis
    if len(all_results) > 1:
        run_combined_analysis(all_results, output_dir)

    print("\n" + "="*60)
    print("SENSITIVITY ANALYSIS COMPLETE")
    print("="*60)
    print(f"Results saved to: {output_dir}")
