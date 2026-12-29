import os
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
import seaborn as sns
from copy import deepcopy
import sys
from pathlib import Path

# Use the same local package as util.py, independent of the working directory.
HY_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HY_PATH))

import hydrocnhs as hy

# Import classes from the abm module
from abm_integrated import (
    Env,
    Data_collector,
    Farmer_agt,
    PolicyManager,
    Scheduler,
    BMP,
)
from util import load_pkl
from revision_experiments.timing import BMPResponseQueue
from revision_experiments.banking import OneYearCreditBank

# Import spatial BMP visualization function
from publication_figures import (
    fig11_mac_and_baseline_tn,
    fig14_bmp_and_nitrogen_reduction,
    fig15_market_dynamics_dual_axis,
    fig17_mac_curve_and_spatial,
    fig_S1_mac_decomposition,
    fig18_spatial_actions_only,
)

# ============================================================================
# SIMULATION RUNNERS
# ============================================================================


def run_baseline_scenario(model_dict, prec_nit, biomass_nit, Q_frac):
    """
    Run pure biophysical baseline (no agents, no BMPs).
    This establishes the reference nitrogen loads.
    """
    print("\n" + "=" * 60)
    print("RUNNING BASELINE SCENARIO (No Policy)")
    print("=" * 60)

    dc_base = Data_collector()
    env_base = Env(model_dict, prec_nit, biomass_nit, Q_frac, dc=dc_base)

    for i in tqdm(range(env_base.num_year), desc="Baseline Simulation"):
        env_base.sim_yr()

    print(f"✓ Baseline complete: {env_base.num_year} years simulated")
    return dc_base


def run_integrated_abm_scenario(
    model_dict,
    prec_nit,
    biomass_nit,
    Q_frac,
    n_adj,
    cropland,
    beta_ab,
    id2sb,
    dc_baseline,
    policy_scenario="BAU",
    #subsidy_budget=10_000_0000,
    #annual_max_budget=1_000_000,
    subsidy_budget=None,
    annual_max_budget=None,
    final_target_reduction=0.26,
    penalty_multiplier=1.5,
    inflation_rate=0.0,
    a=0.25,
    #a = 0.33,
    bmp_type="Annual",
    seed=1,
    start_year=2005,
    warmup_years=5,
    console=True,
    # RL parameters (for sensitivity analysis)
    learning_rate=0.725,
    discount_factor=0.725,
    epsilon=0.175,
    epsilon_decay=0.90,
    q_init_mode="immediate_cost",
    # Subsidy rates (for sensitivity analysis)
    bau_subsidy_rate=0.75,
    ct_subsidy_rate=0.25,
    hybrid_social_rate=0.50,
    hybrid_economic_rate=0.25,
    response_delay_years=0,
    state_bins=4,
    credit_banking=False,
    bmp_cost_mode="annual",
    decision_mode="q_learning",
):
    """
    Run integrated ABM scenario with full coupling between agents and biophysical model.

    Parameters
    ----------
    policy_scenario : str
        One of: "Simulated_Baseline", "BAU", "Cap_Trade", "Hybrid"
    subsidy_budget : float
        Total subsidy budget over simulation period ($)
    annual_max_budget : float
        Maximum annual subsidy spending ($)
    final_target_reduction : float
        Target nitrogen reduction by end of simulation (0.2625   = 26.25%)
    penalty_multiplier : float
        Penalty price as multiple of MAC (for Cap_Trade/Hybrid)
    inflation_rate : float
        Annual cost inflation rate
    a : float
        Social influence weight parameter
    bmp_type : str
        BMP contract type (e.g., "Annual")
    seed : int
        Random seed for reproducibility
    start_year : int
        Simulation start year
    warmup_years : int
        Years to run without agent decisions (spinup)
    console : bool
        Print progress to console
    """

    print("\n" + "=" * 60)
    print(f"RUNNING {policy_scenario.upper()} SCENARIO")
    print("=" * 60)
    if state_bins not in (3, 4, 5):
        raise ValueError("state_bins must be 3, 4, or 5")
    if credit_banking and policy_scenario not in ("Cap_Trade", "Hybrid"):
        raise ValueError("Credit banking applies only to market policies")

    # Setup
    master_seed = seed
    agt_ids = list(cropland.keys())
    n_agents = len(agt_ids)

    seedgen = np.random.default_rng(master_seed).bit_generator._seed_seq.spawn

    # Initialize data collector with comprehensive tracking
    dc = Data_collector()
    dc.add_field(
        "has_bmp", pd.DataFrame(index=agt_ids), "Binary BMP adoption flag per agent"
    )
    dc.add_field(
        "num_bmp_units", pd.DataFrame(index=agt_ids), "Active BMP units per agent"
    )
    dc.add_field(
        "new_bmp_units", pd.DataFrame(index=agt_ids), "New BMP units adopted per year"
    )
    dc.add_field(
        "cost_share", pd.DataFrame(index=agt_ids), "Annual subsidy received per agent"
    )
    dc.add_field(
        "total_cost_share", pd.DataFrame(index=agt_ids), "Cumulative subsidy per agent"
    )
    dc.add_field("c_threshold", pd.DataFrame(index=agt_ids), "Social norm threshold c")
    dc.add_field(
        "compliance_status", pd.DataFrame(index=agt_ids), "Compliance status per agent"
    )
    dc.add_field(
        "market_choice", pd.DataFrame(index=agt_ids), "Market action (Buy/Sell/None)"
    )
    for field, description in (
        ("selected_action", "Primary farmer decision before market clearing"),
        ("gross_accounting_load_mg", "Prior-year modeled farm TN load (Mg)"),
        ("active_bmp_credit_mg", "Bridge credit for active BMPs awaiting physical effect (Mg)"),
        ("compliance_deficit_mg", "Deficit requiring settlement (Mg)"),
        ("abate_credit_mg", "Estimated BMP credit used for compliance (Mg)"),
        ("credit_bought_mg", "Credits purchased for compliance (Mg)"),
        ("penalty_volume_mg", "Uncovered deficit paid as a penalty (Mg)"),
        ("q_choice_source", "Q-learning or benchmark choice source"),
        ("current_cost_action", "Feasible action with the lowest current cost"),
        ("greedy_matches_current_cost",
         "Greedy Q-choice matched the current-cost least-cost action"),
        ("q_action_was_untried", "Chosen action had zero Q before choice"),
        ("q_action_was_tied", "Greedy choice had tied minimum Q values"),
        ("physical_bmp_reduction_fraction",
         "Physical source-reduction fraction from active BMP contracts"),
        ("potential_bmp_reduction_fraction",
         "Potential-efficiency reduction fraction used for accounting"),
    ):
        dc.add_field(field, pd.DataFrame(index=agt_ids), description)

    # Aggregate metrics
    dc.add_field("adoption_rate", [], "Fraction of agents with active BMPs")
    dc.add_field("total_bmp_units", [], "Total active BMP units across all agents")
    dc.add_field("subsidy_spent_annual", [], "Annual subsidy spending ($)")
    dc.add_field("subsidy_spent_total", [], "Cumulative subsidy spending ($)")
    dc.add_field("credit_price", [], "Market credit price ($/Mg)")
    dc.add_field("penalty_price", [], "Penalty price ($/Mg)")
    dc.add_field("market_volume", [], "Volume traded (Mg)")
    dc.add_field("bmp_deficit_boundaries", [], "Annual deficit-state boundaries (Mg)")
    dc.add_field("mean_abs_td_error", [], "Annual mean absolute TD error")
    dc.add_field("q_state_visits", [], "Annual Q-state visit counts")
    dc.add_field("q_greedy_revisit_count", [], "Revisited agent-states per year")
    dc.add_field("q_greedy_stable_count", [], "Revisited agent-states with unchanged preferred action")
    dc.add_field("pending_bmp_effect_agent_years", 0, "Effects pending after 2021")

    # Market diagnostics (Cap_Trade/Hybrid only)
    dc.add_field("num_buyers", [], "Number of agents wanting to buy credits")
    dc.add_field("num_sellers", [], "Number of agents wanting to sell credits")
    dc.add_field("total_demand", [], "Total credit demand (Mg)")
    dc.add_field("total_supply", [], "Total credit supply (Mg)")
    dc.add_field("unfulfilled_demand", [], "Demand not met by market (Mg)")
    dc.add_field("num_penalized", [], "Number of agents choosing penalty over market")
    dc.add_field("total_penalties", [], "Total penalty payments ($)")
    dc.add_field("annual_transaction_cost", [], "Buyer and seller market fees ($)")
    dc.add_field("annual_credit_payment", [], "Gross credit purchases ($)")
    dc.add_field("annual_credit_revenue", [], "Gross credit sales ($)")
    dc.add_field("annual_resource_cost", [], "BMP, 10% administration, and fees ($)")
    for field in (
        "bank_open", "credits_generated", "bank_used_by_holder",
        "credits_sold", "bank_expired", "bank_close",
    ):
        dc.add_field(field, [], f"Annual credit ledger: {field} (Mg)")
    
    # NEW: Comprehensive cost tracking for policy comparison
    dc.add_field("annual_bmp_cost", [], "Annual BMP investment cost - real resource cost ($)")
    dc.add_field("cumulative_bmp_cost", [], "Cumulative BMP investment cost ($)")
    dc.add_field("annual_policy_cost", [], "Legacy BMP + penalty accounting ($); not social resource cost")
    dc.add_field("cumulative_policy_cost", [], "Legacy cumulative BMP + penalty accounting ($)")
    
    dc.add_field("avg_allowance", [], "Average allowance per agent (Mg)")
    dc.add_field("avg_emissions", [], "Average emissions per agent (Mg)")
    dc.add_field(
        "q_learning_actions",
        pd.DataFrame(index=agt_ids, columns=["Abate", "Buy", "Penalty"]),
        "Count of Q-learning actions taken",
    )
    # Q-value convergence diagnostics
    dc.add_field("q_value_snapshots", {}, "Per-agent Q-value snapshots each year")

    # Initialize environment and policy manager
    env = Env(model_dict, prec_nit, biomass_nit, Q_frac, inflation_rate, dc=dc)
    policy_mgr = PolicyManager(
        policy_scenario=policy_scenario,
        subsidy_budget=subsidy_budget,
        annual_max_budget=annual_max_budget,
        final_target_reduction=final_target_reduction,
        penalty_multiplier=penalty_multiplier,
        inflation_rate=inflation_rate,
        bau_subsidy_rate=bau_subsidy_rate,
        ct_subsidy_rate=ct_subsidy_rate,
        hybrid_social_rate=hybrid_social_rate,
        hybrid_economic_rate=hybrid_economic_rate,
        dc=dc,
    )

    scheduler = Scheduler(np.random.default_rng(seedgen(1)[0]))

    # Calculate baseline loads per agent using 2009 reference year (grandfathering approach)
    # 2009 is the last warmup year before policy starts in 2010
    baseline_year_idx = 2009 - start_year  # Index 4 for 2009 when start_year=2005

    baseline_loads_per_agent = {}
    if dc_baseline and hasattr(dc_baseline, "Nit_Y_agt"):
        baseline_nit_agt = dc_baseline.Nit_Y_agt
        for agt_id in agt_ids:
            if agt_id in baseline_nit_agt.columns:
                # Use 2009 load as baseline reference (not multi-year mean)
                baseline_loads_per_agent[agt_id] = baseline_nit_agt[agt_id].iloc[baseline_year_idx]
            else:
                baseline_loads_per_agent[agt_id] = 100.0  # Default fallback
    else:
        # Fallback: estimate from cropland area
        for agt_id in agt_ids:
            baseline_loads_per_agent[agt_id] = cropland[agt_id] * 0.05  # ~50 kg/ha

    # Initialize agents
    print(f"Initializing {n_agents} farmer agents...")
    agts = {}
    for agt_id in agt_ids:
        rngen = np.random.default_rng(seedgen(1)[0])

        # Assign Beta distribution parameters based on farm size
        if cropland[agt_id] < 1103.65:  # Median threshold
            alpha, beta = beta_ab[bmp_type]["low"]
        else:
            alpha, beta = beta_ab[bmp_type]["high"]

        agts[agt_id] = Farmer_agt(
            id=agt_id,
            cropland_area=cropland[agt_id],
            baseline_load_mg=baseline_loads_per_agent[agt_id],
            alpha=alpha,
            beta=beta,
            neighbors_adj=n_adj[agt_id],
            rngen=rngen,
            a=a,
            policy_scenario=policy_scenario,
            learning_rate=learning_rate,
            discount_factor=discount_factor,
            epsilon=epsilon,
            epsilon_decay=epsilon_decay,
            q_init_mode=q_init_mode,
            state_bins=state_bins,
            bmp_cost_mode=bmp_cost_mode,
            decision_mode=decision_mode,
        )

    # Set dynamic penalties based on agent MACs
    policy_mgr.calculate_dynamic_penalty(agts)

    print(f"✓ Agents initialized")
    print(f"  Policy: {policy_scenario}")
    print(f"  Subsidy budget: {'Unlimited' if subsidy_budget is None else f'${subsidy_budget:,.0f}'}")
    print(
        f"  Price floor: ${policy_mgr.price_floor:.2f}/Mg"
        if policy_mgr.price_floor
        else "  No market"
    )
    print(
        f"  Penalty price: ${policy_mgr.penalty_price:.2f}/Mg"
        if policy_mgr.penalty_price
        else "  No penalties"
    )

    # Warmup period (no agent decisions)
    print(f"\nRunning {warmup_years}-year warmup period...")
    for i in tqdm(range(warmup_years), desc="Warmup", disable=not console):
        env.sim_yr()

    # Initialize agent emissions with 2009 baseline loads
    # This allows agents to make informed decisions from Year 0 (2010)
    print("\nInitializing agent emissions with 2009 baseline loads...")
    for agt_id in agt_ids:
        agts[agt_id].emissions = baseline_loads_per_agent[agt_id]

    # Main simulation loop
    sim_years = env.num_year - warmup_years
    print(f"\nRunning {sim_years}-year policy simulation...")

    # Track costs for Q-learning update in next iteration
    previous_year_costs = {}
    response_queue = BMPResponseQueue(response_delay_years)
    credit_bank = OneYearCreditBank(agt_ids) if credit_banking else None
    previous_deficit_edges = None
    previous_greedy_action = {}

    for yr_idx in tqdm(
        range(sim_years), desc=f"{policy_scenario} Simulation", disable=not console
    ):
        actual_year = start_year + warmup_years + yr_idx

        # Expire contracts from prior years before capacity and social norms
        # are considered for this year's decisions. Newly adopted BMPs remain
        # active for their full contract year, including the adoption year.
        if yr_idx > 0:
            for agt in agts.values():
                agt.advance_year()

        # Annual reset
        policy_mgr.annual_reset()

        # Set allowances for Cap_Trade/Hybrid
        if policy_scenario in ["Cap_Trade", "Hybrid"]:
            policy_mgr.set_allowances(
                agts,
                baseline_loads_per_agent,
                actual_year,
                start_year + warmup_years,
                sim_years,
            )

        # Compliance uses the previous modeled farm TN load. During a physical
        # response delay, an active BMP receives estimated bridge credit until
        # its effect has entered the prior-year modeled load. Once present,
        # that load already reflects the BMP and no bridge credit is subtracted.
        for agt_id in agt_ids:
            if yr_idx == 0:
                modeled_load = float(baseline_loads_per_agent[agt_id])
            else:
                modeled_load = float(dc.Nit_Y_agt[agt_id].iloc[-1])
            agts[agt_id].set_accounting_load(
                modeled_load, yr_idx - 1, response_delay_years
            )
        if credit_bank is not None:
            credit_bank.begin_year(agts)

        # ===== Q-LEARNING UPDATE FROM PREVIOUS YEAR =====
        # This is the proper (s, a, r, s') update:
        # We now know s' (next_state) because emissions have been updated
        if yr_idx > 0 and policy_scenario in ["Cap_Trade", "Hybrid"]:
            td_errors_this_year = []
            for agt_id in agt_ids:
                if agt_id in previous_year_costs and agts[agt_id].last_state:
                    # Capture next_state using the new method
                    next_state = agts[agt_id].get_current_rl_state(
                        credit_price=policy_mgr.credit_price,
                        penalty_price=policy_mgr.penalty_price,
                        price_floor=policy_mgr.price_floor,
                        deficit_q1=deficit_q1,  # Use previous year's quartiles
                        deficit_q2=deficit_q2,
                        deficit_q3=deficit_q3,
                        deficit_edges=previous_deficit_edges,
                    )

                    # Update Q-table with proper (s, a, r, s') tuple
                    agts[agt_id].learn_from_experience(
                        previous_year_costs[agt_id], next_state=next_state,
                        next_credit_price=policy_mgr.credit_price,
                        next_penalty_price=policy_mgr.penalty_price,
                        next_subsidy_rate=(policy_mgr.ct_subsidy_rate
                                           if policy_scenario == "Cap_Trade"
                                           else policy_mgr.hybrid_economic_rate),
                    )
                    if agts[agt_id].q_value_history:
                        td_errors_this_year.append(abs(
                            agts[agt_id].q_value_history[-1]["td_error"]
                        ))
        else:
            td_errors_this_year = []
        dc.mean_abs_td_error.append(
            float(np.mean(td_errors_this_year)) if td_errors_this_year else np.nan
        )

        # Randomize agent order
        shuffled_ids = scheduler.shuffle(agt_ids)

        # ===== AGENT DECISION PHASE =====

        # Step 1: Update social norms (for BAU and Hybrid)
        if policy_scenario in ["BAU", "Hybrid"]:
            for agt_id in shuffled_ids:
                agts[agt_id].update_c(agts)

        # Step 2: Calculate deficit quartiles for state discretization (Cap_Trade/Hybrid only)
        deficit_values = []
        for agt_id in shuffled_ids:
            balance = (agts[agt_id].allowance
                       + agts[agt_id].banked_allowances
                       - agts[agt_id].emissions)
            if balance < 0:
                deficit_values.append(abs(balance))

        # Calculate deficit quartiles for Q-learning state discretization
        if deficit_values:
            deficit_q1 = np.percentile(deficit_values, 25)
            deficit_q2 = np.percentile(deficit_values, 50)
            deficit_q3 = np.percentile(deficit_values, 75)
        else:
            deficit_q1, deficit_q2, deficit_q3 = 1.0, 5.0, 10.0
        if state_bins == 4:
            deficit_edges = (deficit_q1, deficit_q2, deficit_q3)
        elif deficit_values:
            deficit_edges = tuple(np.percentile(
                deficit_values, np.arange(1, state_bins) * 100 / state_bins
            ))
        else:
            deficit_edges = (0.0,) * (state_bins - 1)
        previous_deficit_edges = deficit_edges
        dc.bmp_deficit_boundaries.append(deficit_edges)

        # Step 3: Pre-market decisions (agents choose actions for current year)
        for agt_id in shuffled_ids:
            agts[agt_id].pre_market_decision(
                credit_price=policy_mgr.credit_price,
                penalty_price=policy_mgr.penalty_price,
                price_floor=policy_mgr.price_floor,
                deficit_q1=deficit_q1,
                deficit_q2=deficit_q2,
                deficit_q3=deficit_q3,
                agts=agts,
                policy_manager=policy_mgr,
                deficit_edges=deficit_edges,
            )

        # Step 4: Market clearing (for Cap_Trade/Hybrid)
        requested_demand = sum(
            agt.market_volume for agt in agts.values()
            if agt.market_choice == "Buy"
        )
        offered_supply = sum(
            agt.market_volume for agt in agts.values()
            if agt.market_choice == "Sell"
        )
        if policy_scenario in ["Cap_Trade", "Hybrid"]:
            policy_mgr.clear_market(agts)
        bank_totals = credit_bank.settle_year(agts) if credit_bank else {}
        for field in (
            "bank_open", "credits_generated", "bank_used_by_holder",
            "credits_sold", "bank_expired", "bank_close",
        ):
            getattr(dc, field).append(bank_totals.get(field, 0.0))

        # Step 5: Finalize compliance and calculate costs (save for next year's learning)
        previous_year_costs = {}  # Reset for current year
        for agt_id in shuffled_ids:
            cost = agts[agt_id].finalize_compliance(
                credit_price=policy_mgr.credit_price,
                penalty_price=policy_mgr.penalty_price,
                transaction_cost=0.05,  # CHANGED: 0.10 → 0.05 (10% → 5%) to reduce buying cost (Issue #2)
                policy_manager=policy_mgr,
            )

            # Store cost for next year's Q-learning update
            previous_year_costs[agt_id] = cost

        # ===== COMPREHENSIVE COST TRACKING (before act() resets new_bmp_units) =====
        # Calculate annual BMP investment cost (the "real" resource cost)
        # This is the full BMP cost, regardless of who pays (government or farmer)
        annual_bmp_cost = 0.0
        newly_adopted_units = {}
        for aid in agt_ids:
            newly_adopted_units[aid] = agts[aid].new_bmp_units
            if bmp_cost_mode == "contract_start" and agts[aid].new_bmp_units > 0:
                # BMP cost = units × base_cost_per_unit × inflation
                # Match the inflation year used for the agent's gross BMP cost.
                inflation_factor = (1 + inflation_rate) ** policy_mgr.num_years_active
                unit_cost = (22.73 * 2.47105) * 1000  # Base $/unit ($56,163/1000ha)
                annual_bmp_cost += agts[aid].new_bmp_units * unit_cost * inflation_factor

        # Step 6: Install this year's BMPs before simulating their effects
        for agt_id in shuffled_ids:
            agts[agt_id].act(bmp_ty=bmp_type, year_index=yr_idx)
        if bmp_cost_mode == "annual":
            for aid in agt_ids:
                previous_year_costs[aid] += agts[aid].settle_annual_bmp_cost(
                    policy_mgr
                )
                annual_bmp_cost += agts[aid].annual_bmp_cost
        response_queue.record(yr_idx, agts)
        effective_ratio = response_queue.for_year(yr_idx, agt_ids)

        # ===== BIOPHYSICAL MODEL PHASE =====

        # Build nitrogen discount dictionary (BMP effects)
        nit_discount_dict = {}
        subbasin_ids = model_dict["WaterSystem"]["Outlets"]

        for sb in subbasin_ids:
            # Get agent IDs in this subbasin
            sb_agent_ids = model_dict["Nitrogen"][sb]["Inputs"]["IDs"]
            nit_discount_dict[sb] = [
                effective_ratio[aid] for aid in sb_agent_ids if aid in agts
            ]

        # Run annual biophysical simulation
        env.sim_yr(nit_discount_dict=nit_discount_dict)

        # ===== RECORD KEEPING =====

        # Agent-level records
        dc.has_bmp[yr_idx] = [agts[aid].has_bmp for aid in agt_ids]
        dc.num_bmp_units[yr_idx] = [agts[aid].num_bmp_units for aid in agt_ids]
        dc.new_bmp_units[yr_idx] = [newly_adopted_units[aid] for aid in agt_ids]
        dc.cost_share[yr_idx] = [agts[aid].cost_share for aid in agt_ids]
        dc.total_cost_share[yr_idx] = [agts[aid].total_cost_share for aid in agt_ids]
        dc.c_threshold[yr_idx] = [agts[aid].c for aid in agt_ids]
        dc.compliance_status[yr_idx] = [agts[aid].compliance_status for aid in agt_ids]
        dc.market_choice[yr_idx] = [agts[aid].market_choice for aid in agt_ids]
        for field in ("selected_action", "gross_accounting_load_mg",
                      "active_bmp_credit_mg", "compliance_deficit_mg",
                      "abate_credit_mg", "credit_bought_mg", "penalty_volume_mg",
                      "q_choice_source", "current_cost_action",
                      "greedy_matches_current_cost", "q_action_was_untried",
                      "q_action_was_tied"):
            getattr(dc, field)[yr_idx] = [getattr(agts[aid], field) for aid in agt_ids]
        dc.physical_bmp_reduction_fraction[yr_idx] = [
            1.0 - agts[aid].erosion_discount_ratio for aid in agt_ids
        ]
        dc.potential_bmp_reduction_fraction[yr_idx] = [
            (
                sum(bmp.units for bmp in agts[aid].bmps)
                * agts[aid].potential_efficiency
                / agts[aid].bmp_capcity
                if agts[aid].bmp_capcity > 0 else 0.0
            )
            for aid in agt_ids
        ]

        # Aggregate metrics
        dc.adoption_rate.append(sum(agts[aid].has_bmp for aid in agt_ids) / n_agents)
        dc.total_bmp_units.append(sum(agts[aid].num_bmp_units for aid in agt_ids))
        dc.subsidy_spent_annual.append(policy_mgr.subsidy_spent_annual)
        dc.subsidy_spent_total.append(policy_mgr.subsidy_spent_total)
        dc.credit_price.append(policy_mgr.credit_price)
        dc.penalty_price.append(policy_mgr.penalty_price)
        dc.market_volume.append(policy_mgr.market_volume_traded)

        # Append BMP cost tracking (annual_bmp_cost was calculated before act())
        dc.annual_bmp_cost.append(annual_bmp_cost)
        prev_cumulative_bmp = dc.cumulative_bmp_cost[-1] if dc.cumulative_bmp_cost else 0
        dc.cumulative_bmp_cost.append(prev_cumulative_bmp + annual_bmp_cost)


        # Market diagnostics (Cap_Trade/Hybrid)
        if policy_scenario in ["Cap_Trade", "Hybrid"]:
            buyers = [a for a in agts.values() if a.market_choice == "Buy"]
            sellers = [a for a in agts.values() if a.market_choice == "Sell"]
            penalized = [a for a in agts.values() if a.penalty_volume_mg > 1e-9]

            total_demand = requested_demand
            total_supply = offered_supply

            dc.num_buyers.append(len(buyers))
            dc.num_sellers.append(len(sellers))
            dc.total_demand.append(total_demand)
            dc.total_supply.append(total_supply)
            dc.unfulfilled_demand.append(sum(
                a.unfulfilled_demand for a in buyers
            ))
            dc.num_penalized.append(len(penalized))
            dc.total_penalties.append(sum(a.penalty_paid for a in agts.values()))
            dc.avg_allowance.append(np.mean([a.allowance for a in agts.values()]))
            dc.avg_emissions.append(np.mean([a.emissions for a in agts.values()]))

            # Track only Q-learning actions actually chosen this year.
            state_visits = {}
            revisit_count = 0
            stable_count = 0
            for aid in agt_ids:
                if agts[aid].last_action_taken:
                    state = agts[aid].last_state
                    state_visits[str(state)] = state_visits.get(str(state), 0) + 1
                    preferred = min(
                        agts[aid].q_table[state],
                        key=agts[aid].q_table[state].get,
                    )
                    visit_key = (aid, state)
                    if visit_key in previous_greedy_action:
                        revisit_count += 1
                        stable_count += int(
                            preferred == previous_greedy_action[visit_key]
                        )
                    previous_greedy_action[visit_key] = preferred
                    if agts[aid].last_action_taken not in dc.q_learning_actions.columns:
                        dc.q_learning_actions[agts[aid].last_action_taken] = 0
                    dc.q_learning_actions.loc[aid, agts[aid].last_action_taken] = (
                        dc.q_learning_actions.loc[aid, agts[aid].last_action_taken] + 1
                        if not pd.isna(
                            dc.q_learning_actions.loc[aid, agts[aid].last_action_taken]
                        )
                        else 1
                    )
            dc.q_state_visits.append(state_visits)
            dc.q_greedy_revisit_count.append(revisit_count)
            dc.q_greedy_stable_count.append(stable_count)

            # Record Q-value snapshots for convergence diagnostics
            for aid in agt_ids:
                if agts[aid].q_table:
                    if aid not in dc.q_value_snapshots:
                        dc.q_value_snapshots[aid] = []
                    dc.q_value_snapshots[aid].append({
                        "year": yr_idx,
                        "q_table": {str(s): dict(v) for s, v in agts[aid].q_table.items()},
                        "epsilon": agts[aid].epsilon,
                    })
        else:
            # Fill with zeros for non-market scenarios
            dc.num_buyers.append(0)
            dc.num_sellers.append(0)
            dc.total_demand.append(0)
            dc.total_supply.append(0)
            dc.unfulfilled_demand.append(0)
            dc.num_penalized.append(0)
            dc.total_penalties.append(0)
            dc.avg_allowance.append(0)
            dc.avg_emissions.append(0)
            dc.q_state_visits.append({})
            dc.q_greedy_revisit_count.append(0)
            dc.q_greedy_stable_count.append(0)

        transaction_cost_total = sum(
            a.transaction_fee_paid for a in agts.values()
        )
        dc.annual_transaction_cost.append(transaction_cost_total)
        dc.annual_credit_payment.append(sum(
            a.credit_payment for a in agts.values()
        ))
        dc.annual_credit_revenue.append(sum(
            a.credit_revenue for a in agts.values()
        ))
        dc.annual_resource_cost.append(
            annual_bmp_cost * 1.10 + transaction_cost_total
        )

        # ===== TOTAL POLICY COST CALCULATION =====
        # Total Policy Cost = BMP Costs + Penalties (the real societal cost)
        annual_penalties = dc.total_penalties[-1] if dc.total_penalties else 0
        annual_policy_cost = annual_bmp_cost + annual_penalties
        dc.annual_policy_cost.append(annual_policy_cost)
        
        # Cumulative policy cost
        prev_cumulative_policy = dc.cumulative_policy_cost[-1] if dc.cumulative_policy_cost else 0
        dc.cumulative_policy_cost.append(prev_cumulative_policy + annual_policy_cost)


        if console and (yr_idx % 5 == 0 or yr_idx == sim_years - 1):
            if policy_scenario in ["Cap_Trade", "Hybrid"]:
                print(
                    f"\nYear {actual_year}: "
                    f"Adoption={dc.adoption_rate[-1]:.1%}, "
                    f"BMPs={dc.total_bmp_units[-1]:.1f}, "
                    f"Buyers={dc.num_buyers[-1]}, Sellers={dc.num_sellers[-1]}, "
                    f"Price=${dc.credit_price[-1]:.2f}/Mg"
                    f"Penalty Price=${dc.penalty_price[-1]:.2f}/Mg"
                )
            else:
                print(
                    f"\nYear {actual_year}: "
                    f"Adoption={dc.adoption_rate[-1]:.1%}, "
                    f"BMPs={dc.total_bmp_units[-1]:.1f}, "
                    f"Subsidy=${dc.subsidy_spent_annual[-1]:,.0f}"
                )

    print(f"\n✓ {policy_scenario} simulation complete")
    print(f"  Final adoption rate: {dc.adoption_rate[-1]:.1%}")
    print(f"  Total BMP units: {dc.total_bmp_units[-1]:.1f}")
    print(f"  Total subsidy spent: ${dc.subsidy_spent_total[-1]:,.0f}")

    # Market summary for Cap_Trade/Hybrid
    if policy_scenario in ["Cap_Trade", "Hybrid"]:
        print(f"\n  MARKET ACTIVITY SUMMARY:")
        print(f"  - Total trades: {sum(dc.market_volume):.1f} Mg")
        print(f"  - Avg buyers per year: {np.mean(dc.num_buyers):.1f}")
        print(f"  - Avg sellers per year: {np.mean(dc.num_sellers):.1f}")
        print(f"  - Final credit price: ${dc.credit_price[-1]:.2f}/Mg")
        print(f"  - Final penalty price: ${dc.penalty_price[-1]:.2f}/Mg")
        print(f"  - Agents penalized: {sum(dc.num_penalized)} agent-years")
        print(f"  - Total penalties paid: ${sum(dc.total_penalties):,.0f}")

        # Check if market is functioning
        if sum(dc.market_volume) < 1.0:
            print(
                f"  ⚠ WARNING: Very low trading volume - market may not be functioning!"
            )
        if np.mean(dc.num_buyers) < 1:
            print(f"  ⚠ WARNING: Almost no buyers - allowances may be too generous!")

    dc.pending_bmp_effect_agent_years = response_queue.pending_effect_years(
        sim_years - 1
    )
    return dc, agts

# ============================================================================
# ANALYSIS & PLOTTING FUNCTIONS
# ============================================================================

def compare_scenarios(dc_baseline, scenario_results, outlet="Sb6_2"):
    """
    Compare nitrogen reduction across policy scenarios.
    """
    # Extract baseline loads
    nit_Y_base = pd.DataFrame(dc_baseline.get_field("Nit_Y"))

    # Build comparison dataframe
    comparison = pd.DataFrame()
    comparison["Baseline"] = nit_Y_base[outlet]

    for scenario_name, dc in scenario_results.items():
        nit_Y_scenario = pd.DataFrame(dc.get_field("Nit_Y"))
        comparison[scenario_name] = nit_Y_scenario[outlet]

    # Calculate reductions
    reductions = pd.DataFrame()
    for col in comparison.columns:
        if col != "Baseline":
            reductions[col] = (
                (comparison["Baseline"] - comparison[col])
                / comparison["Baseline"]
                * 100
            )

    return comparison, reductions


# ----------------------------------------------------------------------------
# 1. NITROGEN REDUCTIONS PLOT
# ----------------------------------------------------------------------------

def plot_nitrogen_reductions(
    dc_baseline, scenario_results, start_year=2005, outlet="Sb6_2", outdir=".",
    final_target_reduction=0.26
):
    """
    Plot (A) Absolute Nitrogen Loads and (B) Percent Reduction over time.
    Generates two separate figures with relative years (Year 0 = 2010).
    
    Includes a target trajectory line showing the path from baseline to final target.
    """
    print("Generating Nitrogen Reduction Plots...")

    colors = {
        "Baseline": "black",
        "BAU": "blue",
        "Cap_Trade": "red",
        "Hybrid": "green",
    }
    styles = {
        "Baseline": "--",
        "BAU": "-.",
        "Cap_Trade": "-",
        "Hybrid": "-",
    }

    # Define Policy Start Year for relative plotting
    POLICY_START = 2010

    # helper to slice and relabel
    def get_relative_data(dc, field):
        df = pd.DataFrame(dc.get_field(field))
        # Simulation assumed to start at start_year (2005)
        # We want index relative to POLICY_START
        # Original indices: 0=2005, 1=2006... 5=2010
        start_idx = POLICY_START - start_year
        if start_idx < 0:
            start_idx = 0

        # Slice from 2010 to end
        sliced_data = df[outlet].iloc[start_idx:].values
        # Relative years: 0, 1, 2...
        rel_years = range(len(sliced_data))
        return rel_years, sliced_data

    # ---------------------------------------------------------
    # Plot A: Absolute Loads
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6))

    # Baseline
    rel_years, values = get_relative_data(dc_baseline, "Nit_Y")
    ax.plot(
        rel_years,
        values,
        color=colors["Baseline"],
        linestyle=styles["Baseline"],
        linewidth=2,
        label="Baseline",
    )

    # Scenarios
    for name, dc in scenario_results.items():
        rel_years, values = get_relative_data(dc, "Nit_Y")
        ax.plot(
            rel_years,
            values,
            color=colors.get(name, "gray"),
            linestyle=styles.get(name, "-"),
            linewidth=2,
            label=name,
        )

    # Add Target Reduction Trajectory Line
    # Use 2009 baseline load (last year of warmup, before policy starts)
    df_baseline_full = pd.DataFrame(dc_baseline.get_field("Nit_Y"))
    
    # 2009 is the baseline year (index = 2009 - start_year = 2009 - 2005 = 4)
    baseline_2009_idx = 2009 - start_year
    baseline_load_2009 = df_baseline_full[outlet].iloc[baseline_2009_idx]
    
    # Target load at final year (26% reduction from 2009 baseline)
    target_load = baseline_load_2009 * (1 - final_target_reduction)
    
    # Get number of years in the plot (from 2010 onwards)
    _, baseline_values = get_relative_data(dc_baseline, "Nit_Y")
    n_years = len(baseline_values)
    
    # Create trajectory from 2009 baseline to final year target
    target_trajectory = np.linspace(baseline_load_2009, target_load, n_years)
    
    ax.plot(
        range(n_years),
        target_trajectory,
        color="purple",
        linestyle=":",
        linewidth=2.5,
        label=f"Target Trajectory (2009 → {final_target_reduction*100:.0f}% reduction)",
    )

    ax.set_title(f"Annual Total Nitrogen Load at {outlet}", fontsize=14, fontweight="bold")
    # ax.set_xlabel(f" Years of Simulation (Year 0 = {POLICY_START})")
    ax.set_xlabel(f" Years of Simulation")
    ax.set_ylabel("Total Nitrogen Load (Mg/yr)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "1a_nitrogen_load.png"), dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # Plot B: Percent Reduction
    # ---------------------------------------------------------
    comp, reds = compare_scenarios(dc_baseline, scenario_results, outlet)

    # Reductions dataframe index is 0..N covering the WHOLE simulation usually?
    # Let's check compare_scenarios output. It uses dc.get_field("Nit_Y") which is full length.
    # So we strictly slice it similarly.

    start_idx = POLICY_START - start_year

    fig, ax = plt.subplots(figsize=(8, 6))

    for col in reds.columns:
        # Slice
        data = reds[col].iloc[start_idx:].values
        rel_years = range(len(data))

        ax.plot(
            rel_years,
            data,
            color=colors.get(col, "gray"),
            marker="o",
            markersize=4,
            linewidth=2,
            label=col,
        )

    ax.set_title(
        "Comparison of TN Reduction at the basin outlet", fontsize=14, fontweight="bold"
    )
    # ax.set_xlabel(f"Years of Simulation\n(Year 0 = {POLICY_START}")
    ax.set_xlabel(f"Years of Simulation")
    ax.set_ylabel("TN reduction (%)")
    ax.axhline(0, color="black", linewidth=1, alpha=0.5)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "1b_nitrogen_reduction.png"), dpi=300)
    plt.close()

# ----------------------------------------------------------------------------
# 2. MARKET MECHANISMS PLOT (COMPARATIVE)
# ----------------------------------------------------------------------------
def plot_market_mechanisms(scenario_results, outdir="."):
    """
    Compare Price, Volume, and Participation between Market scenarios.
    """
    market_scenarios = [s for s in ["Cap_Trade", "Hybrid"] if s in scenario_results]

    if not market_scenarios:
        print("No market scenarios found to plot.")
        return

    print(f"Generating Comparative Market Plots for {market_scenarios}...")
    fig, axes = plt.subplots(3, 1, figsize=(10, 15), sharex=True)

    colors = {"Cap_Trade": "red", "Hybrid": "green"}
    styles = {"Cap_Trade": "-", "Hybrid": "--"}
    markers = {"Cap_Trade": "o", "Hybrid": "s"}

    # 1. Price Comparison
    ax = axes[0]
    for name in market_scenarios:
        dc = scenario_results[name]
        prices = dc.get_field("credit_price")
        # penalty_prices = dc.get_field("penalty_price")
        years = range(len(prices))

        ax.plot(
            years,
            prices,
            color=colors[name],
            linestyle=styles[name],
            marker=markers[name],
            linewidth=2,
            label=f"{name} Price",
        )

        # Plot Penalty Price
        """if penalty_prices:
            ax.plot(
                years,
                #penalty_prices,
                color=colors[name],
                linestyle=":",
                marker="",
                linewidth=1,
                alpha=0.7,
                label=f"{name} Penalty",
            )
"""
    ax.set_ylabel("Price ($/Mg)")
    ax.set_title("Market Credit Price Comparison", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    # Add subfigure label (a)
    ax.text(-0.08, 1.05, "(a)", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")

    # 2. Volume Comparison
    ax = axes[1]
    for name in market_scenarios:
        dc = scenario_results[name]
        volumes = dc.get_field("market_volume")
        years = range(len(volumes))

        ax.plot(
            years,
            volumes,
            color=colors[name],
            linestyle=styles[name],
            marker=markers[name],
            linewidth=2,
            label=name,
        )

    ax.set_ylabel("Volume (Mg)")
    ax.set_title("Annual Market Volume Traded", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    # Add subfigure label (b)
    ax.text(-0.08, 1.05, "(b)", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")

    # 3. Active Participants (Buyers + Sellers)
    ax = axes[2]
    for name in market_scenarios:
        dc = scenario_results[name]
        buyers = np.array(dc.get_field("num_buyers"))
        sellers = np.array(dc.get_field("num_sellers"))
        active = buyers + sellers
        years = range(len(active))

        ax.plot(
            years,
            active,
            color=colors[name],
            linestyle=styles[name],
            marker=markers[name],
            linewidth=2,
            label=f"{name} (Buyers+Sellers)",
        )

    ax.set_ylabel("Number of Active Traders")
    ax.set_xlabel("Simulation Year")
    ax.set_title("Market Liquidity (Active Participants)", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    # Add subfigure label (c)
    ax.text(-0.08, 1.05, "(c)", transform=ax.transAxes, fontsize=14, fontweight="bold", va="top")

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "2_market_mechanisms_comparison.png"), dpi=300)
    plt.close()

# ----------------------------------------------------------------------------
# 3. BMP ADOPTION PLOT
# ----------------------------------------------------------------------------

def plot_bmp_adoptions(scenario_results, outdir="."):
    """
    Compare Adoption Rates and Total Units across scenarios.
    Generates two separate figures: 3a (Rate) and 3b (Units).
    """
    print("Generating BMP Adoption Plots...")

    colors = {"BAU": "blue", "Cap_Trade": "red", "Hybrid": "green"}

    # ---------------------------------------------------------
    # Plot A: Adoption Rate
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, dc in scenario_results.items():
        rate = dc.get_field("adoption_rate")
        years = range(len(rate))
        ax.plot(
            years,
            [r * 100 for r in rate],
            color=colors.get(name, "gray"),
            linewidth=2,
            linestyle="-",
            marker="o",
            markersize=4,
            label=name,
        )

    ax.set_title("BMP Adoption Rate (%)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Years of Simulation")
    ax.set_ylabel("Farmers with Active BMPs (%)")
    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "3a_bmp_adoption_rate.png"), dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # Plot B: Total BMP Units
    # ---------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6))

    for name, dc in scenario_results.items():
        units = dc.get_field("total_bmp_units")
        years = range(len(units))
        ax.plot(
            years,
            units,
            color=colors.get(name, "gray"),
            linewidth=2,
            linestyle="--",
            marker="o",
            markersize=4,
            label=name,
        )

    ax.set_title("Total BMP Units Installed", fontsize=14, fontweight="bold")
    ax.set_xlabel("Years of Simulation")
    ax.set_ylabel("Count of BMP Units")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "3b_bmp_total_units.png"), dpi=300)
    plt.close()


# ----------------------------------------------------------------------------
# 4. MARGINAL ABATEMENT COST (MAC) CURVE
# ----------------------------------------------------------------------------


def plot_mac_curve(agts, market_price=None, penalty_price=None, outdir="."):
    """
    Plot the static MAC curve based on agent heterogeneity.
    """
    print("Generating MAC Curve...")

    # Extract data from agents
    data = []
    for agt in agts.values():
        if agt.mac_per_mg != float("inf") and agt.bmp_capcity > 0:
            # Capacity in Mg of N Reduction
            capacity_mg = agt.bmp_capcity * agt.potential_reduction_mg_per_unit
            data.append({"mac": agt.mac_per_mg, "capacity": capacity_mg})

    if not data:
        print("Warning: No valid data for MAC curve.")
        return

    df = pd.DataFrame(data).sort_values("mac")

    # Cumulative supply of abatement
    df["cumulative_abatement"] = df["capacity"].cumsum()

    # Filter outliers for plotting (e.g. extremely high costs)
    q95 = df["mac"].quantile(0.95)
    df_plot = df[df["mac"] <= q95 * 1.5]

    fig, ax = plt.subplots(figsize=(10, 6))

    # Supply Curve
    ax.step(
        df_plot["cumulative_abatement"],
        df_plot["mac"],
        where="post",
        color="blue",
        linewidth=2,
        label="Marginal Abatement Cost",
    )

    # Zones
    if market_price:
        ax.axhline(
            market_price,
            color="green",
            linestyle="--",
            linewidth=2,
            label=f"Market Price (${market_price:.0f})",
        )
        # "Make" Zone (Cost < Price)
        ax.fill_between(
            df_plot["cumulative_abatement"],
            0,
            market_price,
            where=(df_plot["mac"] < market_price),
            color="green",
            alpha=0.1,
            step="post",
            label="Profit Zone (Abate & Sell)",
        )

    if penalty_price:
        ax.axhline(
            penalty_price,
            color="red",
            linestyle=":",
            linewidth=2,
            label=f"Penalty Price (${penalty_price:.0f})",
        )

    ax.set_title(
        "Marginal Abatement Cost (MAC) Supply Curve", fontsize=14, fontweight="bold"
    )
    ax.set_xlabel("Cumulative Nitrogen Abatement Potential (Mg)")
    ax.set_ylabel("Abatement Cost ($/Mg)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "4_mac_curve.png"), dpi=300)
    plt.close()


# ----------------------------------------------------------------------------
# 5. AGENT DECISION STACKED BAR CHART
# ----------------------------------------------------------------------------


def plot_agent_decisions(dc, scenario_name="Cap_Trade", outdir="."):
    """
    Visualize how agent strategies evolve over time (Abate vs Buy vs Penalty).
    """
    if scenario_name not in ["Cap_Trade", "Hybrid"]:
        return

    print(f"Generating Decision Plot for {scenario_name}...")

    # Data extraction
    # dc.compliance_status is a DataFrame (Index=Agents, Columns=Years)
    df_history = dc.get_field("compliance_status")

    # Check if df_history is empty or not a dataframe
    if df_history.empty:
        print("No compliance data found.")
        return

    # Use actual columns (years)
    years = df_history.columns

    # Aggregate counts per year
    counts = []
    for yr in years:
        # Get the series for this year
        yr_statuses = df_history[yr].tolist()

        counts.append(
            {
                "Abated": yr_statuses.count("Abated"),
                # Only count fully successful purchases as "Bought"
                "Bought": yr_statuses.count("Bought"),
                # Include Partial_Buy and failed buys in Penalized
                "Penalized": (yr_statuses.count("Penalized") 
                             + yr_statuses.count("Partial_Buy")),
                "Compliant": (yr_statuses.count("Compliant")
                             + yr_statuses.count("Pending")
                             + yr_statuses.count("Sold")),
            }
        )

    df = pd.DataFrame(counts, index=years)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))

    colors = {
        "Abated": "#2ca02c",  # Green
        "Bought": "#1f77b4",  # Blue
        "Penalized": "#d62728",  # Red
        "Compliant": "#7f7f7f",  # Gray
    }

    # Ensure columns order matches colors keys for consistency
    cols = ["Abated", "Bought", "Penalized", "Compliant"]
    df = df[cols]  # Reorder

    df.plot(kind="bar", stacked=True, ax=ax, color=[colors[x] for x in cols], width=0.8)

    ax.set_title(
        f"{scenario_name}: Agent Compliance Strategies Over Time",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Simulation Year")
    ax.set_ylabel("Number of Agents")
    ax.legend(title="Strategy/Status", bbox_to_anchor=(1.05, 1), loc="upper left")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, f"5_decisions_{scenario_name}.png"), dpi=300)
    plt.close()


# ----------------------------------------------------------------------------
# 6. SUBSIDY SPENDING ANALYSIS
# ----------------------------------------------------------------------------
def analyze_subsidy_spending(dc_baseline, scenario_results, outlet="Sb6_2"):
    """
    Calculate subsidy spending and cost-effectiveness metrics for all scenarios.

    Returns
    -------
    summary_df : pd.DataFrame
        Summary table with total subsidy, nitrogen reduction, and cost per Mg
    """
    print("\nAnalyzing Subsidy Spending and Cost-Effectiveness...")

    # Get baseline final year load
    baseline_loads = pd.DataFrame(dc_baseline.get_field("Nit_Y"))[outlet]
    baseline_final = baseline_loads.iloc[-1]

    summary_data = []

    for scenario_name, dc in scenario_results.items():
        # Get subsidy spending (government expenditure)
        total_subsidy = (
            dc.get_field("subsidy_spent_total")[-1]
            if dc.get_field("subsidy_spent_total")
            else 0
        )

        # Get final year nitrogen load
        scenario_loads = pd.DataFrame(dc.get_field("Nit_Y"))[outlet]
        scenario_final = scenario_loads.iloc[-1]

        # Calculate reduction
        reduction_mg = baseline_final - scenario_final
        reduction_pct = (reduction_mg / baseline_final) * 100

        # Get Total Policy Cost using NEW comprehensive tracking
        # Total Policy Cost = BMP Costs + Penalties (the true societal cost)
        cumulative_policy_cost = dc.get_field("cumulative_policy_cost")
        if cumulative_policy_cost:
            total_policy_cost = cumulative_policy_cost[-1]
        else:
            # Fall back to old method if new fields not present
            total_policy_cost = total_subsidy
            if scenario_name in ["Cap_Trade", "Hybrid"]:
                total_penalties = (
                    sum(dc.get_field("total_penalties"))
                    if dc.get_field("total_penalties")
                    else 0
                )
                total_policy_cost += total_penalties
        
        # Get BMP abatement cost (real resource cost)
        cumulative_bmp_cost = dc.get_field("cumulative_bmp_cost")
        total_bmp_cost = cumulative_bmp_cost[-1] if cumulative_bmp_cost else 0
        
        # Get total penalties
        total_penalties = (
            sum(dc.get_field("total_penalties"))
            if dc.get_field("total_penalties")
            else 0
        )

        # Calculate cost-effectiveness ($/Mg)
        cost_per_mg = total_policy_cost / reduction_mg if reduction_mg > 0 else float("inf")

        summary_data.append(
            {
                "Scenario": scenario_name,
                "Total BMP Cost ($)": total_bmp_cost,
                "Total Subsidy ($)": total_subsidy,
                "Total Penalties ($)": total_penalties,
                "Total Policy Cost ($)": total_policy_cost,
                "N Reduction (Mg/yr)": reduction_mg,
                "N Reduction (%)": reduction_pct,
                "Cost per Mg Reduced ($/Mg)": cost_per_mg,
                "Final Year Load (Mg/yr)": scenario_final,
            }
        )

    summary_df = pd.DataFrame(summary_data)
    return summary_df


def plot_cumulative_policy_costs(scenario_results, outdir=".", start_year=2010):
    """
    Plot cumulative policy costs over simulation years.
    Similar to the reference figure (a) showing total policy cost evolution.
    """
    print("Generating Cumulative Policy Costs Plot...")

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = {"BAU": "#1f77b4", "Cap_Trade": "#ff7f0e", "Hybrid": "#2ca02c"}
    markers = {"BAU": "o", "Cap_Trade": "s", "Hybrid": "^"}
    labels = {
        # "BAU": "BAU (75% Subsidy)",
        # "Cap_Trade": "Cap-and-Trade (25% Subsidy)",
        # "Hybrid": "Hybrid (50%/25% Subsidy)",
        "BAU": "BAU (Cost-Share Subsidy)",
        "Cap_Trade": "Cap-and-Trade",
        "Hybrid": "Hybrid",
    }

    for scenario_name, dc in scenario_results.items():
        # Get cumulative subsidy spending
        cumulative_subsidy = dc.get_field("subsidy_spent_total")

        # Add penalties for Cap_Trade and Hybrid
        if scenario_name in ["Cap_Trade", "Hybrid"]:
            total_penalties = dc.get_field("total_penalties")
            if total_penalties:
                # Cumulative penalties
                cumulative_penalties = np.cumsum(total_penalties)
                cumulative_cost = [
                    s + p for s, p in zip(cumulative_subsidy, cumulative_penalties)
                ]
            else:
                cumulative_cost = cumulative_subsidy
        else:
            cumulative_cost = cumulative_subsidy

        # Convert to millions
        cumulative_cost_millions = [c / 1e6 for c in cumulative_cost]

        # Simulation years (relative to policy start)
        years = range(len(cumulative_cost))

        # Plot main line
        ax.plot(
            years,
            cumulative_cost_millions,
            color=colors.get(scenario_name, "gray"),
            marker=markers.get(scenario_name, "o"),
            markersize=6,
            linewidth=2.5,
            label=labels.get(scenario_name, scenario_name),
            zorder=3,
        )

    ax.set_title(
        "(a) Cumulative Policy Costs Over Time",
        fontsize=14,
        fontweight="bold",
        loc="left",
    )
    ax.set_xlabel("Years of Simulation", fontsize=12)
    ax.set_ylabel("Total Policy Cost ($ million)", fontsize=12)
    ax.legend(loc="upper left", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.set_xlim(0, max(years))
    ax.set_ylim(0, None)

    plt.tight_layout()
    plt.savefig(
        os.path.join(outdir, "6a_cumulative_policy_costs.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def plot_cost_effectiveness_bar(summary_df, outdir="."):
    """
    Create simple bar chart showing cost per Mg of nitrogen reduced for each scenario.
    Based on overall reductions and overall costs only.
    """
    print("Generating Cost-Effectiveness Bar Chart...")

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = {"BAU": "#1f77b4", "Cap_Trade": "#ff7f0e", "Hybrid": "#2ca02c"}

    scenarios = summary_df["Scenario"].values
    cost_per_mg = summary_df["Cost per Mg Reduced ($/Mg)"].values

    # Create bars
    bars = ax.bar(
        scenarios,
        cost_per_mg,
        color=[colors.get(s, "gray") for s in scenarios],
        alpha=0.8,
        edgecolor="black",
        linewidth=1.5,
        width=0.6,
    )

    # Add value labels on top of bars
    for bar, val in zip(bars, cost_per_mg):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"${val:,.0f}/Mg",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_title(
        "Cost-Effectiveness by Policy Scenario",
        fontsize=14,
        fontweight="bold",
        loc="left",
    )
    ax.set_ylabel("Cost per Mg N Reduced ($/Mg)", fontsize=12)
    ax.set_xlabel("Policy Scenario", fontsize=12)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Add a horizontal line for reference (e.g., median)
    #median_cost = np.median(cost_per_mg)
    #ax.axhline(
    #    median_cost,
    #    color="red",
    #    linestyle="--",
    #    linewidth=1,
    #    alpha=0.5,
    #    label=f"Median: ${median_cost:,.0f}/Mg",
    #)
    #ax.legend(loc="upper right", fontsize=10)

    plt.tight_layout()
    plt.savefig(
        os.path.join(outdir, "6b_cost_effectiveness_bar.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()


def save_summary_table(summary_df, outdir="."):
    """
    Save summary table to CSV and create a formatted text table.
    """
    print("\nSaving Summary Tables...")

    # Save to CSV
    csv_path = os.path.join(outdir, "subsidy_cost_effectiveness_summary.csv")
    summary_df.to_csv(csv_path, index=False)
    print(f"✓ CSV saved to: {csv_path}")

    # Create formatted text table
    txt_path = os.path.join(outdir, "subsidy_cost_effectiveness_summary.txt")
    with open(txt_path, "w") as f:
        f.write("=" * 100 + "\n")
        f.write("SUBSIDY SPENDING AND COST-EFFECTIVENESS SUMMARY\n")
        f.write("=" * 100 + "\n\n")

        f.write(summary_df.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
        f.write("\n\n" + "=" * 100 + "\n")

        # Add interpretation
        f.write("\nKEY FINDINGS:\n")
        f.write("-" * 100 + "\n")

        best_cost_eff = summary_df.loc[
            summary_df["Cost per Mg Reduced ($/Mg)"].idxmin()
        ]
        f.write(f"\n1. Most Cost-Effective Policy: {best_cost_eff['Scenario']}\n")
        f.write(
            f"   - Cost per Mg: ${best_cost_eff['Cost per Mg Reduced ($/Mg)']:,.0f}/Mg\n"
        )
        f.write(
            f"   - Total Reduction: {best_cost_eff['N Reduction (Mg/yr)']:.2f} Mg/yr ({best_cost_eff['N Reduction (%)']:.2f}%)\n"
        )

        highest_reduction = summary_df.loc[summary_df["N Reduction (Mg/yr)"].idxmax()]
        f.write(f"\n2. Highest Nitrogen Reduction: {highest_reduction['Scenario']}\n")
        f.write(
            f"   - Reduction: {highest_reduction['N Reduction (Mg/yr)']:.2f} Mg/yr ({highest_reduction['N Reduction (%)']:.2f}%)\n"
        )
        f.write(
            f"   - Total Cost: ${highest_reduction['Total Policy Cost ($)']:,.0f}\n"
        )

        lowest_cost = summary_df.loc[summary_df["Total Policy Cost ($)"].idxmin()]
        f.write(f"\n3. Lowest Government Spending: {lowest_cost['Scenario']}\n")
        f.write(f"   - Total Cost: ${lowest_cost['Total Policy Cost ($)']:,.0f}\n")
        f.write(f"   - Achieved Reduction: {lowest_cost['N Reduction (%)']:.2f}%\n")

        f.write("\n" + "=" * 100 + "\n")
        f.write("POLICY COST BREAKDOWN BY SCENARIO:\n")
        f.write("-" * 100 + "\n")

        for _, row in summary_df.iterrows():
            f.write(f"\n{row['Scenario']}:\n")
            f.write(f"  - Total Subsidy Spending: ${row['Total Subsidy ($)']:,.0f}\n")
            f.write(
                f"  - Total Policy Cost (incl. penalties): ${row['Total Policy Cost ($)']:,.0f}\n"
            )
            f.write(
                f"  - Nitrogen Reduction Achieved: {row['N Reduction (Mg/yr)']:.2f} Mg/yr ({row['N Reduction (%)']:.2f}%)\n"
            )
            f.write(
                f"  - Cost-Effectiveness: ${row['Cost per Mg Reduced ($/Mg)']:,.0f} per Mg reduced\n"
            )

    print(f"✓ Text summary saved to: {txt_path}")

    # Print to console
    print("\n" + "=" * 100)
    print("SUBSIDY SPENDING AND COST-EFFECTIVENESS SUMMARY")
    print("=" * 100)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print("=" * 100)


def plot_policy_cost_comparison(
    dc_baseline, scenario_results, outlet="Sb6_2", outdir=".", start_year=2010
):
    """
    Generate two-panel figure comparing policy costs across scenarios.
    
    Panel (a): Total Policy Cost ($ million) over years of simulation
    Panel (b): Accumulated Cost per 1% N Reduction ($ billion) over years
    
    This matches the Sediment paper reference figure style.
    
    Parameters
    ----------
    dc_baseline : Data_collector
        Baseline scenario data collector
    scenario_results : dict
        Dictionary of {scenario_name: dc} for each policy scenario
    outlet : str
        Outlet ID for nitrogen load (default: "Sb6_2")
    outdir : str
        Output directory for figures
    start_year : int
        Policy start year for labeling
    """
    print("Generating Policy Cost Comparison Figure...")
    
    # Setup colors and styles (matching reference figure)
    colors = {
        "BAU": "#1f77b4",        # Blue
        "Cap_Trade": "#ff7f0e",  # Orange
        "Hybrid": "#2ca02c",     # Green
    }
    markers = {"BAU": "o", "Cap_Trade": "x", "Hybrid": "s"}
    linestyles = {"BAU": "-", "Cap_Trade": "--", "Hybrid": ":"}
    labels = {
        "BAU": "BAU",
        "Cap_Trade": "Cap-and-Trade",
        "Hybrid": "Hybrid",
    }
    
    # Get baseline nitrogen loads
    baseline_loads = pd.DataFrame(dc_baseline.get_field("Nit_Y"))[outlet]
    
    # Prepare data for each scenario
    scenario_data = {}
    for name, dc in scenario_results.items():
        # Get cumulative policy cost (BMP + Penalties)
        cumulative_policy_cost = dc.get_field("cumulative_policy_cost")
        
        # If new field not available, fall back to old method
        if not cumulative_policy_cost:
            cumulative_subsidy = dc.get_field("subsidy_spent_total")
            cumulative_penalties = np.cumsum(dc.get_field("total_penalties") or [0])
            cumulative_policy_cost = [
                s + p for s, p in zip(cumulative_subsidy, cumulative_penalties)
            ]
        
        # Number of policy years (should be 12)
        n_policy_years = len(cumulative_policy_cost)
        
        # Get scenario nitrogen loads (includes warmup years)
        scenario_loads_all = pd.DataFrame(dc.get_field("Nit_Y"))[outlet]
        
        # Get ONLY the policy years (last n_policy_years entries)
        # scenario_loads_all has warmup + policy years, we only want policy years
        scenario_loads = scenario_loads_all.iloc[-n_policy_years:].reset_index(drop=True)
        
        # Similarly, get baseline loads for the same policy years
        baseline_loads_policy = baseline_loads.iloc[-n_policy_years:].reset_index(drop=True)
        
        # Calculate N reduction percentage for each policy year
        n_reduction_pct = []
        for i in range(n_policy_years):
            baseline_val = baseline_loads_policy.iloc[i]
            scenario_val = scenario_loads.iloc[i]
            if baseline_val > 0:
                reduction = (baseline_val - scenario_val) / baseline_val * 100
            else:
                reduction = 0
            # Use max to avoid negative or zero values that cause issues
            n_reduction_pct.append(max(0.001, reduction))
        
        # Calculate cost per 1% N reduction (in $ million)
        cost_per_pct = []
        for cost, pct in zip(cumulative_policy_cost, n_reduction_pct):
            if pct > 0.001:
                cost_per_pct.append((cost / 1e6) / pct)  # $ million per 1%
            else:
                cost_per_pct.append(np.nan)
        
        scenario_data[name] = {
            "cumulative_cost": [c / 1e6 for c in cumulative_policy_cost],  # Convert to $ million
            "n_reduction_pct": n_reduction_pct,
            "cost_per_pct": cost_per_pct,
            "years": list(range(n_policy_years)),
        }
    
    # Create two-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # ===== Panel (a): Total Policy Cost =====
    ax = axes[0]
    for name, data in scenario_data.items():
        ax.plot(
            data["years"],
            data["cumulative_cost"],
            color=colors.get(name, "gray"),
            marker=markers.get(name, "o"),
            linestyle=linestyles.get(name, "-"),
            markersize=6,
            linewidth=2,
            label=labels.get(name, name),
        )
    

    ax.set_xlabel("Years of Simulation", fontsize=12)
    ax.set_ylabel("Total Policy Cost ($ million)", fontsize=12)
    ax.set_title("(a)", fontsize=14, fontweight="bold", loc="left")
    ax.legend(loc="upper left", fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.set_xlim(0, max(data["years"]))
    ax.set_ylim(0, None)
    
    # ===== Panel (b): Cost per 1% N Reduction =====
    ax = axes[1]
    for name, data in scenario_data.items():
        # Include all years with valid (non-NaN, non-infinite) values
        valid_idx = [i for i, c in enumerate(data["cost_per_pct"]) 
                     if not np.isnan(c) and not np.isinf(c)]
        years_valid = [data["years"][i] for i in valid_idx]
        cost_valid = [data["cost_per_pct"][i] for i in valid_idx]
        
        ax.plot(
            years_valid,
            cost_valid,
            color=colors.get(name, "gray"),
            marker=markers.get(name, "o"),
            linestyle=linestyles.get(name, "-"),
            markersize=6,
            linewidth=2,
            label=labels.get(name, name),
        )
    
    ax.set_xlabel("Years of Simulation", fontsize=12)
    ax.set_ylabel("Accumulated Cost per\n1% N Reduction ($ million)", fontsize=12)
    ax.set_title("(b)", fontsize=14, fontweight="bold", loc="left")
    ax.legend(loc="upper right", fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.set_xlim(0, max(data["years"]))
    ax.set_ylim(0, None)  # Auto-scale to show all data
    
    plt.tight_layout()
    plt.savefig(
        os.path.join(outdir, "7_policy_cost_comparison.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close()
    
    print(f"✓ Policy cost comparison figure saved to: {outdir}/7_policy_cost_comparison.png")
    
    # Also generate individual panels at higher resolution
    for panel_name, (idx, ylabel, title) in enumerate([
        (0, "Total Policy Cost ($ million)", "7a_total_policy_cost.png"),
        (1, "Accumulated Cost per 1% N Reduction ($ billion)", "7b_cost_per_percent_reduction.png"),
    ]):
        fig, ax = plt.subplots(figsize=(8, 6))
        
        for name, data in scenario_data.items():
            if idx == 0:
                ax.plot(
                    data["years"],
                    data["cumulative_cost"],
                    color=colors.get(name, "gray"),
                    marker=markers.get(name, "o"),
                    linestyle=linestyles.get(name, "-"),
                    markersize=6,
                    linewidth=2.5,
                    label=labels.get(name, name),
                )
            else:
                valid_idx = [i for i, c in enumerate(data["cost_per_pct"]) 
                             if not np.isnan(c) and not np.isinf(c)]
                years_valid = [data["years"][i] for i in valid_idx]
                cost_valid = [data["cost_per_pct"][i] for i in valid_idx]
                ax.plot(
                    years_valid,
                    cost_valid,
                    color=colors.get(name, "gray"),
                    marker=markers.get(name, "o"),
                    linestyle=linestyles.get(name, "-"),
                    markersize=6,
                    linewidth=2.5,
                    label=labels.get(name, name),
                )
        
        ax.set_xlabel("Years of Simulation", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.legend(loc="best", fontsize=11, framealpha=0.9)
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.set_xlim(0, None)
        ax.set_ylim(0, None)
        
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, title), dpi=300, bbox_inches="tight")
        plt.close()
    
    return scenario_data


# ============================================================================
# POST-SIMULATION ANALYSIS: MAC-QUARTILE DECISIONS & PENALTY REDUCTION
# ============================================================================

def analyze_mac_quartile_decisions(agts, scenario_results):
    """
    Cross-tabulate agent MAC quartiles with compliance decisions.

    For each market-based scenario (Cap_Trade, Hybrid), computes the percentage
    of decision periods in which agents in each MAC quartile chose Abate, Buy,
    or Penalty.  This fills in the "X%" and "Y%" in the manuscript statement:

        "agents in the lowest MAC quartile selected abatement in X% of
         decision periods on average, compared to only Y% among agents
         in the highest MAC quartile."

    Parameters
    ----------
    agts : dict
        Agent dictionary (any scenario; MAC is identical across scenarios).
    scenario_results : dict
        {scenario_name: dc} for Cap_Trade and Hybrid.
    """
    print("\n" + "=" * 80)
    print("MAC-QUARTILE × COMPLIANCE DECISION ANALYSIS")
    print("=" * 80)

    # --- Build MAC Series (exclude agents with infinite MAC) ---
    agt_ids = list(agts.keys())
    mac_series = pd.Series(
        {aid: agts[aid].mac_per_mg for aid in agt_ids
         if agts[aid].mac_per_mg != float("inf")},
        dtype=float,
    )

    if mac_series.empty:
        print("⚠ No valid MAC data – skipping.")
        return

    # Quartile labels: Q1 = lowest cost, Q4 = highest cost
    mac_quartiles = pd.qcut(mac_series, 4, labels=["Q1 (Low)", "Q2", "Q3", "Q4 (High)"])
    quartile_map = mac_quartiles.to_dict()  # aid → quartile label

    # --- Analyze each market scenario ---
    action_sets = {
        "Abated":   {"Abated"},
        "Bought":   {"Bought", "Partial_Buy"},
        "Penalized": {"Penalized"},
    }

    for scenario_name in ["Cap_Trade", "Hybrid"]:
        if scenario_name not in scenario_results:
            continue
        dc = scenario_results[scenario_name]
        cs = dc.get_field("compliance_status")  # DataFrame: agents × years

        display_name = "Cap-and-Trade" if scenario_name == "Cap_Trade" else "Hybrid"
        print(f"\n--- {display_name} ---")
        print(f"{'Quartile':<14} {'MAC Range ($/Mg)':<24} {'Abate %':>9} {'Buy %':>9} {'Penalty %':>9}  (n agents)")

        for q_label in ["Q1 (Low)", "Q2", "Q3", "Q4 (High)"]:
            q_agents = [aid for aid, q in quartile_map.items() if q == q_label]
            if not q_agents:
                continue

            # MAC range for this quartile
            q_macs = mac_series[q_agents]
            mac_lo, mac_hi = q_macs.min(), q_macs.max()

            # Total decision-periods = n_agents_in_quartile × n_years
            n_years = len(cs.columns)
            total_periods = len(q_agents) * n_years

            pcts = {}
            for action_label, status_values in action_sets.items():
                count = 0
                for aid in q_agents:
                    if aid in cs.index:
                        for col in cs.columns:
                            if cs.loc[aid, col] in status_values:
                                count += 1
                pcts[action_label] = (count / total_periods * 100) if total_periods > 0 else 0.0

            print(
                f"  {q_label:<12} ${mac_lo:>8,.0f} – ${mac_hi:>8,.0f}"
                f"    {pcts['Abated']:>6.1f}%  {pcts['Bought']:>6.1f}%  {pcts['Penalized']:>6.1f}%"
                f"   (n={len(q_agents)})"
            )

    print()


def analyze_penalty_reduction(scenario_results):
    """
    Compute cumulative penalty reduction of Hybrid relative to Cap-and-Trade.

    Prints:
      - Total penalty agent-years for each scenario
      - Percentage reduction: (CT − HYB) / CT × 100
      - Per-agent penalty count comparison (summary statistics)

    This fills in the manuscript statement:
        "HYB reduces cumulative penalty events by approximately X%
         relative to C&T"

    Parameters
    ----------
    scenario_results : dict
        {scenario_name: dc} for Cap_Trade and Hybrid.
    """
    print("=" * 80)
    print("CUMULATIVE PENALTY REDUCTION ANALYSIS (Hybrid vs Cap-and-Trade)")
    print("=" * 80)

    if "Cap_Trade" not in scenario_results or "Hybrid" not in scenario_results:
        print("⚠ Need both Cap_Trade and Hybrid results – skipping.")
        return

    dc_ct = scenario_results["Cap_Trade"]
    dc_hyb = scenario_results["Hybrid"]

    # --- Aggregate penalty events (sum of num_penalized across all years) ---
    ct_penalty_total = sum(dc_ct.get_field("num_penalized"))
    hyb_penalty_total = sum(dc_hyb.get_field("num_penalized"))

    if ct_penalty_total > 0:
        pct_reduction = (ct_penalty_total - hyb_penalty_total) / ct_penalty_total * 100
    else:
        pct_reduction = 0.0

    print(f"\n  Cap-and-Trade cumulative penalty events : {ct_penalty_total:>6d} agent-years")
    print(f"  Hybrid cumulative penalty events        : {hyb_penalty_total:>6d} agent-years")
    print(f"  Reduction                               : {pct_reduction:>6.1f}%")

    # --- Per-agent spatial penalty counts ---
    agt_ids = list(range(1, 331))

    def _count_penalty(dc):
        cs = dc.get_field("compliance_status")
        counts = pd.Series(0, index=agt_ids, dtype=int)
        for col in cs.columns:
            for aid in agt_ids:
                if aid in cs.index and cs.loc[aid, col] == "Penalized":
                    counts[aid] += 1
        return counts

    pen_ct = _count_penalty(dc_ct)
    pen_hyb = _count_penalty(dc_hyb)
    diff = pen_ct - pen_hyb  # positive = HYB improved

    print(f"\n  Per-agent penalty count statistics:")
    print(f"  {'':>30} {'C&T':>8} {'HYB':>8} {'Diff':>8}")
    print(f"  {'Mean':>30} {pen_ct.mean():>8.2f} {pen_hyb.mean():>8.2f} {diff.mean():>+8.2f}")
    print(f"  {'Median':>30} {pen_ct.median():>8.1f} {pen_hyb.median():>8.1f} {diff.median():>+8.1f}")
    print(f"  {'Max':>30} {pen_ct.max():>8d} {pen_hyb.max():>8d} {diff.max():>+8d}")
    print(f"  {'Agents with ≥1 penalty':>30} {(pen_ct > 0).sum():>8d} {(pen_hyb > 0).sum():>8d} {(pen_ct > 0).sum() - (pen_hyb > 0).sum():>+8d}")

    # --- Identify agents where HYB improved most (spatial insight) ---
    top_improved = diff.nlargest(10)
    if not top_improved.empty and top_improved.iloc[0] > 0:
        print(f"\n  Top 10 agents with largest penalty reduction (C&T → HYB):")
        print(f"  {'Agent ID':>10} {'C&T Penalties':>14} {'HYB Penalties':>14} {'Reduction':>10}")
        for aid in top_improved.index:
            print(f"  {aid:>10d} {pen_ct[aid]:>14d} {pen_hyb[aid]:>14d} {diff[aid]:>+10d}")

    print("=" * 80 + "\n")


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":

    # Load data
    print("Loading simulation data...")
    proj_path = str(Path(__file__).resolve().parent)
    wd = os.path.join(proj_path, "exp7_abm")

    (model_dict, prec_nit, biomass_nit, Q_frac) = load_pkl(
        os.path.join(wd, "his_nit_sim_data.pkl")
    )
    (n_adj, n_sb, n_sb_ordered, cropland, beta_ab, id2sb) = load_pkl(
        os.path.join(wd, "abm_agt_attr.pkl")
    )

    print(
        f"✓ Data loaded: {len(cropland)} agents, {len(model_dict['WaterSystem']['Outlets'])} subbasins"
    )

    # Run baseline
    dc_baseline = run_baseline_scenario(model_dict, prec_nit, biomass_nit, Q_frac)

    # Simulation parameters
    sim_config = {
        "subsidy_budget": None,  # Unlimited
        "annual_max_budget": None,  # Unlimited
        "final_target_reduction": 0.26,  # 26% reduction target
        "inflation_rate": 0.0,
        "a": 0.25,
        #"a": 0.33,
        "bmp_type": "Annual",
        "seed": 42,
        "start_year": 2005,
        "warmup_years": 5,
        "console": True,
    }

    # Run policy scenarios
    scenario_results = {}

    # BAU Scenario
    dc_bau, agts_bau = run_integrated_abm_scenario(
        model_dict,
        prec_nit,
        biomass_nit,
        Q_frac,
        n_adj,
        cropland,
        beta_ab,
        id2sb,
        dc_baseline,
        policy_scenario="BAU",
        **sim_config,
    )
    scenario_results["BAU"] = dc_bau

    # Cap-and-Trade Scenario
    dc_cap, agts_cap = run_integrated_abm_scenario(
        model_dict,
        prec_nit,
        biomass_nit,
        Q_frac,
        n_adj,
        cropland,
        beta_ab,
        id2sb,
        dc_baseline,
        policy_scenario="Cap_Trade",
        **sim_config,
    )
    scenario_results["Cap_Trade"] = dc_cap

    # Hybrid Scenario
    dc_hybrid, agts_hybrid = run_integrated_abm_scenario(
        model_dict,
        prec_nit,
        biomass_nit,
        Q_frac,
        n_adj,
        cropland,
        beta_ab,
        id2sb,
        dc_baseline,
        policy_scenario="Hybrid",
        **sim_config,
    )
    scenario_results["Hybrid"] = dc_hybrid

    # Analyze and visualize
    print("\n" + "=" * 60)
    print("ANALYSIS SUMMARY")
    print("=" * 60)

    comparison, reductions = compare_scenarios(
        dc_baseline, scenario_results, outlet="Sb6_2"
    )

    print("\nMean Nitrogen Reduction (%):")
    print(reductions.mean())

    print("\nFinal Year Reduction (%):")
    print(reductions.iloc[-1])

    # Create plots
    wd1 = os.path.join(proj_path, "Outputs", "single_run")
    os.makedirs(wd1, exist_ok=True)

    # 1. Nitrogen Reductions
    plot_nitrogen_reductions(
        dc_baseline, scenario_results, start_year=2005, outlet="Sb6_2", outdir=wd1
    )

    # 2. Market Mechanisms (Comparative)
    plot_market_mechanisms(scenario_results, outdir=wd1)

    # 3. BMP Adoptions
    plot_bmp_adoptions(scenario_results, outdir=wd1)

    # 4. MAC Curve (Using agents from Cap Trade as they have MAC calculated)
    if "Cap_Trade" in scenario_results:
        # Get last year's credit price for reference
        final_price = scenario_results["Cap_Trade"].get_field("credit_price")[-1]
        penalty_price = scenario_results["Cap_Trade"].get_field("penalty_price")[-1]

        # Use simple agents list from the return
        plot_mac_curve(
            agts_cap,
            market_price=final_price,
            penalty_price=penalty_price,  # * 1.5, # Estimate or passing actual if available
            outdir=wd1,
        )

    # 5. Agent Decisions
    if "Cap_Trade" in scenario_results:
        plot_agent_decisions(
            scenario_results["Cap_Trade"], scenario_name="Cap_Trade", outdir=wd1
        )
    if "Hybrid" in scenario_results:
        plot_agent_decisions(
            scenario_results["Hybrid"], scenario_name="Hybrid", outdir=wd1
        )

    # 6. Subsidy Spending Analysis
    summary_df = analyze_subsidy_spending(dc_baseline, scenario_results, outlet="Sb6_2")
    plot_cumulative_policy_costs(scenario_results, outdir=wd1)
    plot_cost_effectiveness_bar(summary_df, outdir=wd1)
    save_summary_table(summary_df, outdir=wd1)
    
    # 7. NEW: Policy Cost Comparison (two-panel figure like Chung-Yi Lin)
    plot_policy_cost_comparison(dc_baseline, scenario_results, outlet="Sb6_2", outdir=wd1)

    # 11. MAC + Baseline TN Spatial Map
    fig11_mac_and_baseline_tn(
        agts=agts_cap,
        dc_baseline=dc_baseline,
        output_dir=wd1
    )

    # 14. Combined BMP Adoption Rate & Nitrogen Reduction (2×1)
    policy_years = list(range(12))  # 12 policy years (relative)
    fig14_bmp_and_nitrogen_reduction(
        dc_social=scenario_results["BAU"],
        dc_economic=scenario_results["Cap_Trade"],
        dc_social_econ=scenario_results["Hybrid"],
        dc_baseline=dc_baseline,
        years_array=policy_years,
        output_dir=wd1,
        outlet="Sb6_2",
        start_year=2005,
        warmup_years=5
    )

    # 15. Market Dynamics – Dual-Axis (Price+Volume & Buyers vs Sellers)
    policy_years_fig15 = list(range(12))  # 12 policy years (relative)
    fig15_market_dynamics_dual_axis(
        dc_economic=scenario_results["Cap_Trade"],
        dc_social_econ=scenario_results["Hybrid"],
        years_array=policy_years_fig15,
        output_dir=wd1,
    )

    # 17. Combined MAC Curve + Spatial Map
    fig17_mac_curve_and_spatial(
        agts=agts_cap,
        output_dir=wd1,
    )

    # S1. MAC Decomposition (Supplementary: BMP Efficiency, Cropland, TN Load, MAC)
    fig_S1_mac_decomposition(
        agts=agts_cap,
        dc_baseline=dc_baseline,
        output_dir=wd1,
    )

    # 18. Spatial Actions Only (3×3: Abate, Buy, Penalty)
    fig18_spatial_actions_only(
        dc_social=scenario_results["BAU"],
        dc_economic=scenario_results["Cap_Trade"],
        dc_social_econ=scenario_results["Hybrid"],
        output_dir=wd1,
    )

    # ---- MAC-Quartile × Decision Analysis & Penalty Reduction ----
    analyze_mac_quartile_decisions(agts_cap, scenario_results)
    analyze_penalty_reduction(scenario_results)

    print(f"\n✓ All refined figures saved to {wd1}")

    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)
