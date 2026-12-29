"""
abm_integrated.py

INTEGRATED AGENT-BASED MODEL FOR NITROGEN WATER QUALITY TRADING
===============================================================

ODD+D Protocol Reference:
    This implementation follows the ODD+D protocol (Müller et al., 2013).
    See: "ODD+D Description for ABM model.docx" for full specification.
    
    Data Sources:
    - 2017 Stewardship Index Survey at Chesapeake Bay (ODD+D II.x.a)
    - Beta distribution parameters derived from survey data

This module implements a unified coupled human-natural system model integrating:
1. Biophysical nitrogen transport (GWLF-based with CAST framework)
2. Agent-based farmer decision-making (Social Norms + Economic Rationality)
3. Policy mechanisms:
   - Simulated Baseline
   - BAU: Cost-share subsidies (First-come-first-served)
   - Cap-and-Trade: Market trading + Penalties
   - Hybrid: Sequential Social -> Economic decision making

Supported Policy Scenarios (ODD+D I.i Purpose):
-----------------------------------------------
1. Simulated_Baseline: Pure biophysical reference (no agent decisions)
2. BAU: 75% cost-share subsidies, social norms only
3. Cap_Trade: 25% subsidy, market trading, penalties, economic Q-learning
4. Hybrid: 50% social subsidy / 25% economic subsidy, sequential decision logic

Model Specifications (ODD+D I.ii):
----------------------------------
- Entities: 330 farmer agents + 1 regulator institution
- Spatial Scale: CAST units (agricultural land parcels)
- Temporal Scale: Daily biophysical model, annual agent decisions
- Exogenous Driver: Generated TN loads from coupled hydrological model

Author: Madan Thapa Chhetri
Version: 2.0 (ODD+D Aligned)
Date: January 2026
"""

import pandas as pd
import numpy as np
from scipy.stats import truncnorm
from copy import copy, deepcopy
from datetime import datetime
from util import cal_nitrogen, cal_nit_ratio_dict

# ============================================================================
# UTILITY CLASSES
# ============================================================================


class Scheduler(object):
    """Scheduler for random agent activation order to avoid ordering artifacts."""

    def __init__(self, rngen=None):
        if rngen is None:
            self.seed = np.random.randint(0, 1000)
            self.rngen = np.random.default_rng(self.seed)
        else:
            self.rngen = rngen

    def shuffle(self, a_list):
        """Returns a shuffled copy of a list."""
        a_list_copy = copy(a_list)
        self.rngen.shuffle(a_list_copy)
        return a_list_copy


class BMP:
    """
    Best Management Practice (BMP) contract implementation.
    Supports contract lifespans with stochastic efficiency.
    
    ODD+D References:
        - II.ix Stochasticity: BMP efficiency drawn from truncated normal distribution
        - I.ii.b Attributes: BMP units represent implementing units with uniform distribution
    """

    def __init__(self, ty=None, units=1, rngen=None):
        """
        BMP contract info

        Parameters
        ----------
        ty : str, optional
            BMP type (AL1-AL9). The default is None.
        units : float, optional
            Number of BMP units. The default is 1.
        rngen : numpy.random._generator.Generator, optional
            Numpy random generator (agt-wise). The default is None.

        Returns
        -------
        None.

        """
        # Attributes
        # This could be different for each ty.
        if ty == "AL1":
            self.lifespan = 1  # [yr] or contract length
        elif ty == "AL2":
            self.lifespan = 2  # [yr] or contract length
        elif ty == "AL3":
            self.lifespan = 3  # [yr] or contract length
        elif ty == "AL4":
            self.lifespan = 4  # [yr] or contract length
        elif ty == "AL5":
            self.lifespan = 5  # [yr] or contract length
        elif ty == "AL6":
            self.lifespan = 6  # [yr] or contract length
        elif ty == "AL7":
            self.lifespan = 7  # [yr] or contract length
        elif ty == "AL8":
            self.lifespan = 8  # [yr] or contract length
        elif ty == "AL9":
            self.lifespan = 9  # [yr] or contract length
        else:
            self.lifespan = 5  # [yr] or contract length

        self.remaining_yrs = self.lifespan
        self.units = units  # Number of BMP units
        self.subsidy_rate = 0.0
        # Stochastic nitrogen reduction efficiency
        self.nit_reduction_rate_ref = 0.40  # 40% reference efficiency
        self.eff_uncertainty = 0.10  # +/- 10%

        # Draw actual efficiency from truncated normal [0.3, 0.5]
        # Standardized bounds: a = (0.3 - 0.4)/0.1 = -1, b = (0.5 - 0.4)/0.1 = 1
        truncnorm.random_state = rngen
        self.nit_reduction_rate = truncnorm.rvs(
            -1.0, 1.0, loc=self.nit_reduction_rate_ref, scale=self.eff_uncertainty
        )

        # Temporal degradation parameter
        self.eff_discount_rate = 1.0  # No discount for annual type of BMP

        # Economic parameters: $56.17/ha is an annual cost. A five-year
        # contract therefore has a total cost of about $280.85/ha.
        annual_unit_cost = (22.73 * 2.47105) * 1000
        self.unit_cost_ref = annual_unit_cost * self.lifespan

    def update_yr(self):
        """
        Annual update: decrement lifespan and apply efficiency degradation.
        """
        self.remaining_yrs -= 1
        self.nit_reduction_rate *= self.eff_discount_rate


# ============================================================================
# FARMER AGENT CLASS
# ============================================================================

class Farmer_agt(object):
    """
    Farmer agent with unified decision-making supporting all policy scenarios.
    
    ODD+D References:
        I.ii.a Entities: 330 farmer agents defined on CAST units
        I.ii.b Attributes:
            - Beta distribution (α, β) representing BMP adoption willingness
            - Adaptive threshold 'c' considering social norms
            - Initial threshold c = 0.5 (ODD+D III.ii.a)
        II.ii.d Theoretical Background:
            - Social norm updates: c = 0.5 - a × neighbor_adoption_rate
            - Two driving factors: social norms and rational economic behavior
        II.iii Learning:
            - Individual learning via Q-learning (epsilon-greedy strategy)
            - Adaptive threshold updates based on neighbor adoption
        II.iv Sensing:
            - BAU: Agents perceive only adjacent neighbors
            - Cap_Trade/Hybrid: Agents sense market-wide prices and own deficit
        II.viii Heterogeneity:
            - Two sets of beta parameters based on cropland area
    
    Policy Scenarios:
        1. Simulated_Baseline: No decisions (biophysical reference only)
        2. BAU: Social norms → BMP adoption (75% subsidy)
        3. Cap_Trade: Q-learning → Abate/Buy/Penalty (25% subsidy)
        4. Hybrid: Social first → Economic fallback (50%/25% subsidy)
    """

    def __init__(
        self,
        id,
        cropland_area,
        baseline_load_mg,
        alpha,
        beta,
        neighbors_adj,
        rngen,
        a=0.25,  # Social influence weight
        #a = 0.33,
        policy_scenario="BAU",
        # RL parameters (for sensitivity analysis)
        learning_rate=0.725,
        discount_factor=0.725,
        # Middle (e.g., 0.8)	Balanced: Considers both immediate and future gains.General environmental learning.
        # Discount factor for future costs #0.99 # 0.9 - 0.99 represents the foresighted: 
        # values future reqards highly, striving for a ling term high cumulative reward.
        epsilon=0.175,
        epsilon_decay=0.9,
        state_bins=4,
        bmp_cost_mode="annual",
        decision_mode="q_learning",
        q_init_mode="immediate_cost",
    ):
        # ========================================
        # STATIC ATTRIBUTES
        # ========================================
        self.id = id
        self.cropland_area = cropland_area  # ha
        self.neighbors_adj = neighbors_adj
        self.bmp_unit = 1000  # ha
        self.bmp_capcity = cropland_area / self.bmp_unit  # 1 unit per 1000 ha
        self.rngen = rngen
        self.policy_scenario = policy_scenario
        if state_bins not in (3, 4, 5):
            raise ValueError("state_bins must be 3, 4, or 5")
        self.state_bins = state_bins
        if bmp_cost_mode not in ("contract_start", "annual"):
            raise ValueError("bmp_cost_mode must be 'contract_start' or 'annual'")
        if decision_mode not in ("q_learning", "myopic", "random",
                                 "greedy_no_exploration"):
            raise ValueError("Unsupported decision_mode")
        if q_init_mode not in ("zero", "immediate_cost"):
            raise ValueError("Unsupported q_init_mode")
        self.bmp_cost_mode = bmp_cost_mode
        self.decision_mode = decision_mode
        self.q_init_mode = q_init_mode

        # Social norm parameters 
        self.al, self.be = alpha, beta  # Beta(α, β)
        self.a = a  # Social influence weight
        self.min_unit = 1
        self.max_unit = 3

        # MARGINAL ABATEMENT COST (MAC)
        annual_unit_cost = (22.73 * 2.47105) * 1000  # $/unit-year
        bmp_unit_cost = annual_unit_cost * (5 if bmp_cost_mode == "contract_start" else 1)

        # Draw potential BMP efficiency from truncated normal [0.3, 0.5]
        # Standardized bounds: a = (0.3 - 0.4)/0.1 = -1, b = (0.5 - 0.4)/0.1 = 1
        truncnorm.random_state = rngen
        self.potential_efficiency = truncnorm.rvs(-1.0, 1.0, loc=0.4, scale=0.1)

        if self.bmp_capcity > 0:
            load_per_bmp_unit = baseline_load_mg / self.bmp_capcity
            self.potential_reduction_mg_per_unit = (
                load_per_bmp_unit * self.potential_efficiency
            )
        else:
            self.potential_reduction_mg_per_unit = 0

        # Calculate MAC ($/Mg reduced)
        if self.potential_reduction_mg_per_unit > 0:
            self.mac_per_mg = bmp_unit_cost / self.potential_reduction_mg_per_unit
        else:
            self.mac_per_mg = float("inf")

        # DYNAMIC STATE VARIABLES
        self.c = 0.5  # Social norm threshold # threshold for Beta(a, b)
        self.has_bmp = 0
        self.bmps = []

        # Policy/Market state
        self.allowance = 0.0
        self.emissions = 0.0
        self.gross_accounting_load_mg = 0.0
        self.active_bmp_credit_mg = 0.0
        self.banked_allowances = 0.0
        self.compliance_status = "Pending"
        self.market_choice = None
        self.market_volume = 0.0
        self.actually_sold_volume = 0.0
        self.selected_action = None
        self.current_cost_action = None
        self.greedy_matches_current_cost = None
        self.compliance_deficit_mg = 0.0
        self.abate_credit_mg = 0.0
        self.residual_deficit_mg = 0.0
        self.credit_bought_mg = 0.0
        self.penalty_volume_mg = 0.0

        ## after sim
        self.reduced_nit = 0
        self.cost_share = 0
        self.total_cost_share = 0
        # Biophysical coupling
        self.erosion_discount_ratio = 1.0
        self.num_bmp_units = 0.0

        # Reinforcement Learning (for Cap_Trade/Hybrid)
        self.q_table = {}
        self.learning_rate = learning_rate  # α (alpha) - configurable
        self.discount_factor = discount_factor  # γ (gamma) - configurable
        self.epsilon = epsilon  # ε - configurable exploration rate
        self.epsilon_min = 0.05  # Minimum exploration rate
        self.epsilon_decay = epsilon_decay  # Configurable decay rate
        self.num_years_active = 0
        self.last_state = None
        self.last_action_taken = None
        self.last_deficit = 0.0
        self.current_state = None  # Track current state for next_state calculation
        self.q_value_history = []   # List of dicts for convergence diagnostics
        self.epsilon_history = []   # Track epsilon decay over time
        self.q_choice_source = None
        self.q_action_was_untried = False
        self.q_action_was_tied = False
        self.current_subsidy_rate = 0.0
        self.annual_bmp_cost = 0.0
        self.annual_bmp_subsidy = 0.0

    def _get_rl_state(
        self,
        deficit,
        credit_price,
        penalty_price,
        price_floor,
        deficit_q1,
        deficit_q2,
        deficit_q3,
        deficit_edges=None,
    ):
        """Discretize state space for Q-learning."""
        remaining_capacity = self.bmp_capcity - sum(
            bmp.units for bmp in self.bmps
        )
        capacity_level = (
            "Capacity_Available"
            if remaining_capacity > 1e-9 and self.potential_reduction_mg_per_unit > 0
            else "Capacity_Exhausted"
        )
        if self.state_bins != 4:
            if deficit_edges is None or len(deficit_edges) != self.state_bins - 1:
                raise ValueError("Deficit boundaries must match state_bins")
            deficit_index = int(np.searchsorted(deficit_edges, deficit, side="left"))
            price_range = penalty_price - price_floor
            if price_range <= 0:
                price_index = self.state_bins // 2
            else:
                price_edges = np.linspace(
                    price_floor, penalty_price, self.state_bins + 1
                )[1:-1]
                price_index = int(np.searchsorted(
                    price_edges, credit_price, side="right"
                ))
            return (
                f"Deficit_{deficit_index + 1}",
                f"Price_{price_index + 1}",
                capacity_level,
            )
        # Deficit binning
        if deficit <= deficit_q1:
            deficit_level = "Very_Low_Deficit"
        elif deficit <= deficit_q2:
            deficit_level = "Low_Deficit"
        elif deficit <= deficit_q3:
            deficit_level = "High_Deficit"
        else:
            deficit_level = "Very_High_Deficit"

        # Price binning
        price_range = penalty_price - price_floor
        if price_range <= 0:
            return (deficit_level, "Medium_Price")

        q1 = price_floor + 0.25 * price_range
        q2 = price_floor + 0.50 * price_range
        q3 = price_floor + 0.75 * price_range

        if credit_price < q1:
            price_level = "Very_Low_Price"
        elif credit_price < q2:
            price_level = "Low_Price"
        elif credit_price < q3:
            price_level = "High_Price"
        else:
            price_level = "Very_High_Price"

        return (deficit_level, price_level, capacity_level)

    def update_c(self, agts):
        """
        Update social norm threshold based on neighbor adoption.
        
        ODD+D Reference (II.ii.d):
            The social norm influences farmer agents' adaptive threshold.
            Formula: c = 0.5 - a × neighbor_adoption_rate
            - Higher neighbor adoption → lower threshold → easier to adopt
            - Spatial dependency: Only adjacent neighbors considered (II.ii.f)
        """
        if not self.neighbors_adj:
            return

        neighbor_adoption_rate = sum(agts[n].has_bmp for n in self.neighbors_adj) / len(
            self.neighbors_adj
        )

        # ODD+D II.ii.d: c = 0.5 - a * (adoption_rate)
        # Higher adoption -> lower c -> easier to adopt
        self.c = 0.5 - (self.a * neighbor_adoption_rate)
        self.c = min(1, max(0, self.c))

    def make_adoption_decision(self):
        """
        Pure social norm decision (for BAU and Hybrid Step 1).
        Returns True if adopted via social norms.
        """
        rn = self.rngen.beta(self.al, self.be)
        return rn > self.c

    def _initial_total_costs(self, deficit, credit_price, penalty_price, subsidy_rate=0.25):
        """Estimated agent-year dollars, including active BMP installments.

        Assumes credit demand is fully filled; residual after adoption is
        conservatively priced at the penalty. Actual settlement is learned.
        """
        deficit = max(0.0, float(deficit))
        active_cost = sum(
            b.units * b.unit_cost_ref / b.lifespan * (1.0 - b.subsidy_rate)
            for b in self.bmps
        )
        remaining = max(0.0, self.bmp_capcity - sum(b.units for b in self.bmps))
        potential = max(0.0, self.potential_reduction_mg_per_unit)
        units = min(remaining, deficit / potential) if potential > 0 else 0.0
        covered = units * potential
        annual_unit_cost = (22.73 * 2.47105) * 1000
        return {
            "Abate": active_cost + units * annual_unit_cost * (1.0 - subsidy_rate)
                     + max(0.0, deficit - covered) * penalty_price,
            "Buy": active_cost + deficit * credit_price * 1.05,
            "Penalty": active_cost + deficit * penalty_price,
        }

    def pre_market_decision(
        self,
        credit_price,
        penalty_price,
        price_floor,
        deficit_q1,
        deficit_q2,
        deficit_q3,
        agts=None,
        policy_manager=None,
        deficit_edges=None,
    ):
        """
        Main decision logic dispatcher.
        """
        # Reset annual tracking
        self.market_choice, self.market_volume = None, 0.0
        self.compliance_status = "Pending"
        self.new_bmp_units = 0
        self.cost_share = 0.0
        self.actually_sold_volume = 0.0
        self.selected_action = None
        self.current_cost_action = None
        self.greedy_matches_current_cost = None
        self.compliance_deficit_mg = 0.0
        self.abate_credit_mg = 0.0
        self.residual_deficit_mg = 0.0
        self.credit_bought_mg = 0.0
        self.penalty_volume_mg = 0.0
        # The previous action has already received its next-year Q update.
        # Clear it so a social or seller year cannot repeat that old update.
        self.last_state = None
        self.last_action_taken = None
        self.last_deficit = 0.0
        self._social_motivated = False  # Track motivation for subsidy rate
        self.adopt = False  # Track adoption decision
        self.unfulfilled_demand = 0.0  # Track unfulfilled buy orders
        self.q_choice_source = None
        self.q_action_was_untried = False
        self.q_action_was_tied = False
        self.current_subsidy_rate = 0.0
        self.annual_bmp_cost = 0.0
        self.annual_bmp_subsidy = 0.0

        # --- SCENARIO LOGIC ---

        # SCENARIO: Simulated_Baseline (no agent decisions)
        if self.policy_scenario == "Simulated_Baseline":
            self.compliance_status = "Non_Compliant"
            return

        # SCENARIO: BAU (Social Norms Only -> 75% subsidy, no caps/allowances)
        if self.policy_scenario == "BAU":
            remaining_capacity = self.bmp_capcity - sum(
                b.units for b in self.bmps
            )
            if remaining_capacity > 1e-9 and self.make_adoption_decision():
                self.selected_action = "Abate"
                self.adopt = True
                current_active = sum(b.units for b in self.bmps)
                remaining_cap = self.bmp_capcity - current_active
                units = self.rngen.uniform(
                    self.min_unit, self.max_unit
                )  # Between 1 to 3 units
                self.new_bmp_units = max(0.0, min(remaining_cap, units))
                self.compliance_status = "Abated"
            else:
                self.adopt = False
                self.new_bmp_units = 0
                self.compliance_status = "Non_Compliant"
            return

        # SCENARIOS: Cap_Trade and Hybrid (use allowance-based balance)
        # 1. Calc Balance
        current_balance = self.allowance + self.banked_allowances - self.emissions

        # 2. Handle Surplus — sell excess allowances
        if current_balance >= 0:
            self.selected_action = "Sell"
            self.market_choice = "Sell"
            self.market_volume = current_balance
            return

        # 3. Handle Deficit
        deficit = abs(current_balance)
        self.last_deficit = deficit
        self.compliance_deficit_mg = deficit

        # SCENARIO: Hybrid (Social First -> Economic Fallback)
        if self.policy_scenario == "Hybrid":
            # Step 1: Social Norm
            remaining_capacity = self.bmp_capcity - sum(
                b.units for b in self.bmps
            )
            if (
                remaining_capacity > 1e-9
                and self.potential_reduction_mg_per_unit > 0
                and self.make_adoption_decision()
            ):
                # Social success -> 50% subsidy
                self.adopt = True
                self._social_motivated = True  # Marker for 50% subsidy
                self.selected_action = "Abate"
                self._adopt_bmp_logic(deficit)
                self._schedule_remaining_deficit(deficit)
                return

            # Step 2: Economic Fallback (Fall through to RL logic below)
            pass

        # SCENARIO: Cap_Trade (Economic Only) & Hybrid Fallback
        # Q-Learning Decision
        current_state = self._get_rl_state(
            deficit,
            credit_price,
            penalty_price,
            price_floor,
            deficit_q1,
            deficit_q2,
            deficit_q3,
            deficit_edges=deficit_edges,
        )
        self.last_state = current_state

        if current_state not in self.q_table:
            if self.q_init_mode == "immediate_cost":
                initial_values = self._initial_total_costs(
                    deficit, credit_price, penalty_price,
                    (policy_manager.ct_subsidy_rate if self.policy_scenario == "Cap_Trade"
                     else policy_manager.hybrid_economic_rate) if policy_manager else 0.25,
                )
            else:
                initial_values = {"Abate": 0.0, "Buy": 0.0, "Penalty": 0.0}
            self.q_table[current_state] = initial_values

        q_values = self.q_table[current_state]
        remaining_capacity = self.bmp_capcity - sum(
            b.units for b in self.bmps
        )
        feasible_actions = ["Buy", "Penalty"]
        if remaining_capacity > 1e-9 and self.potential_reduction_mg_per_unit > 0:
            feasible_actions.insert(0, "Abate")
        subsidy_rate = 0.25
        action_costs = {
            "Abate": self.mac_per_mg * (1 - subsidy_rate),
            "Buy": credit_price * 1.05,
            "Penalty": penalty_price,
        }
        self.current_cost_action = min(
            feasible_actions, key=action_costs.get
        )
        if self.decision_mode == "myopic":
            action = min(feasible_actions, key=action_costs.get)
            self.q_choice_source = "myopic"
        elif self.decision_mode == "random":
            action = self.rngen.choice(feasible_actions)
            self.q_choice_source = "random"
        else:
            explore = (
                self.decision_mode == "q_learning"
                and self.rngen.random() < self.epsilon
            )
            if explore:
                action = self.rngen.choice(feasible_actions)
                self.q_choice_source = "exploration"
            else:
                lowest = min(q_values[name] for name in feasible_actions)
                tied = [name for name, value in q_values.items()
                        if name in feasible_actions and np.isclose(value, lowest)]
                action = min(feasible_actions, key=q_values.get)
                self.q_choice_source = "greedy"
                self.q_action_was_tied = len(tied) > 1
                self.greedy_matches_current_cost = (
                    action == self.current_cost_action
                )
            self.q_action_was_untried = np.isclose(q_values[action], 0.0)

        self.last_action_taken = action
        self.selected_action = action

        if action == "Abate":
            self.adopt = True
            self._adopt_bmp_logic(deficit)
            self._schedule_remaining_deficit(deficit)
        elif action == "Buy":
            self.market_choice = "Buy"
            self.market_volume = deficit
            self.residual_deficit_mg = deficit
        elif action == "Penalty":
            self.compliance_status = "Penalized"
            self.residual_deficit_mg = deficit

    def _schedule_remaining_deficit(self, deficit):
        """Offer credits for the deficit left after the chosen BMP action."""
        self.abate_credit_mg = min(
            deficit,
            max(0.0, self.new_bmp_units * self.potential_reduction_mg_per_unit),
        )
        self.residual_deficit_mg = max(0.0, deficit - self.abate_credit_mg)
        if self.residual_deficit_mg > 1e-9:
            self.market_choice = "Buy"
            self.market_volume = self.residual_deficit_mg
        self.compliance_status = "Abated" if self.new_bmp_units > 0 else "No_BMP_Capacity"

    def _adopt_bmp_logic(self, target_abatement):
        """Calculate BMP units needed to cover abatement target."""
        if self.potential_reduction_mg_per_unit > 0:
            units_needed = target_abatement / self.potential_reduction_mg_per_unit
            current_active = sum(b.units for b in self.bmps)
            remaining_cap = self.bmp_capcity - current_active

            # For BAU, we often grab random 1-3 units (from abm_nit_2).
            # For Cap_Trade, we grab exactly what's needed or max.
            if self.policy_scenario == "BAU":
                units_to_adopt = min(remaining_cap, self.rngen.uniform(1, 3))
            else:
                units_to_adopt = min(remaining_cap, units_needed)
                if units_to_adopt <= 0 and remaining_cap > 0:
                    # Force at least some adoption if chosen
                    units_to_adopt = min(remaining_cap, 1.0)

            self.new_bmp_units = max(0, units_to_adopt)

    def finalize_compliance(
        self, credit_price, penalty_price, transaction_cost=0.10, policy_manager=None
    ):
        """Settle BMP cost, residual credit demand, and any uncovered deficit."""
        cost = 0.0
        self.penalty_paid = 0.0
        self.transaction_fee_paid = 0.0
        self.credit_payment = 0.0
        self.credit_revenue = 0.0
        self.credit_bought_mg = 0.0
        self.penalty_volume_mg = 0.0

        # A farmer may both install a BMP and buy credits or pay a penalty.
        if self.new_bmp_units > 0:
            # Apply inflation adjustment if policy manager tracks years
            inflation_factor = 1.0
            if policy_manager and hasattr(policy_manager, "num_years_active"):
                inflation_factor = (
                    1 + policy_manager.inflation_rate
                ) ** policy_manager.num_years_active

            gross_cost = (
                self.new_bmp_units
                * (self.mac_per_mg * self.potential_reduction_mg_per_unit)
                * inflation_factor
            )

            subsidy_rate = 0.0
            if self.policy_scenario == "BAU":
                subsidy_rate = (
                    policy_manager.bau_subsidy_rate if policy_manager else 0.75
                )
            elif self.policy_scenario == "Cap_Trade":
                subsidy_rate = (
                    policy_manager.ct_subsidy_rate if policy_manager else 0.25
                )
            elif self.policy_scenario == "Hybrid":
                if self._social_motivated:
                    subsidy_rate = (
                        policy_manager.hybrid_social_rate if policy_manager else 0.50
                    )
                else:
                    subsidy_rate = (
                        policy_manager.hybrid_economic_rate if policy_manager else 0.25
                    )
            self.current_subsidy_rate = subsidy_rate

            if self.bmp_cost_mode == "contract_start":
                subsidy_amt = 0.0
                if policy_manager:
                    subsidy_amt = policy_manager.request_subsidy(
                        gross_cost * subsidy_rate
                    )
                self.cost_share = subsidy_amt
                self.total_cost_share += subsidy_amt
                cost += gross_cost - subsidy_amt

        if self.market_choice == "Buy":
            unfulfilled = max(0.0, float(self.unfulfilled_demand))
            fulfilled = max(0.0, float(self.market_volume))
            self.credit_bought_mg = fulfilled
            self.penalty_volume_mg = unfulfilled
            self.credit_payment = fulfilled * credit_price
            self.transaction_fee_paid = self.credit_payment * transaction_cost
            self.penalty_paid = unfulfilled * penalty_price
            cost += self.credit_payment + self.transaction_fee_paid
            cost += self.penalty_paid
            if self.selected_action == "Abate":
                prefix = "Abated" if self.new_bmp_units > 0 else "No_BMP_Capacity"
                if fulfilled > 0 and unfulfilled > 1e-9:
                    self.compliance_status = prefix + "_Bought_Penalized"
                elif fulfilled > 0:
                    self.compliance_status = prefix + "_Bought"
                else:
                    self.compliance_status = prefix + "_Penalized"
            elif fulfilled > 0 and unfulfilled > 1e-9:
                self.compliance_status = "Partial_Buy"
            elif fulfilled > 0:
                self.compliance_status = "Bought"
            else:
                self.compliance_status = "Penalized"

        elif self.market_choice == "Sell":
            revenue = self.actually_sold_volume * credit_price * (1 - transaction_cost)
            self.credit_revenue = self.actually_sold_volume * credit_price
            self.transaction_fee_paid = self.credit_revenue * transaction_cost
            cost -= revenue
            self.compliance_status = "Sold"

        elif self.selected_action == "Penalty":
            self.penalty_volume_mg = self.residual_deficit_mg
            self.penalty_paid = self.penalty_volume_mg * penalty_price
            cost += self.penalty_paid
            self.compliance_status = "Penalized"

        if self.policy_scenario in ("Cap_Trade", "Hybrid"):
            settled = (self.abate_credit_mg + self.credit_bought_mg
                       + self.penalty_volume_mg)
            if not np.isclose(settled, self.compliance_deficit_mg,
                              rtol=1e-9, atol=1e-7):
                raise ValueError(
                    f"Agent {self.id} compliance does not balance: "
                    f"{settled} versus {self.compliance_deficit_mg} Mg"
                )

        return cost

    def settle_annual_bmp_cost(self, policy_manager=None):
        """Charge one installment for every active BMP contract."""
        if self.bmp_cost_mode != "annual":
            self.annual_bmp_cost = 0.0
            self.annual_bmp_subsidy = 0.0
            return 0.0

        gross = 0.0
        subsidy = 0.0
        for bmp in self.bmps:
            installment = bmp.units * bmp.unit_cost_ref / bmp.lifespan
            gross += installment
            if policy_manager:
                subsidy += policy_manager.request_subsidy(
                    installment * bmp.subsidy_rate
                )
        self.annual_bmp_cost = gross
        self.annual_bmp_subsidy = subsidy
        self.cost_share = subsidy
        self.total_cost_share += subsidy
        return gross - subsidy

    def learn_from_experience(self, cost, next_state=None, next_credit_price=None, next_penalty_price=None, next_subsidy_rate=0.25):
        """
        Q-learning update using COST MINIMIZATION approach.

        Parameters
        ----------
        cost : float
            Actual cost incurred from the action taken (positive value)
        next_state : tuple, optional
            Next state observation for TD learning. If None, assumes terminal state.

        Formula (Cost Minimization):
        -----------------------------
        Q(s,a) ← Q(s,a) + α[C + γ·min Q(s',a') - Q(s,a)]
                                   a'
        Where:
        - C = cost (positive value representing actual cost paid)
        - γ = discount factor (importance of future costs)
        - Q(s,a) = Expected cumulative cost of taking action a in state s
        - min (not max) because we minimize costs
        - Lower Q-value = Better strategy

        Notes:
        ------
        This is the "Cost Minimization" approach (Option B), which is more intuitive
        for economic agents who pay costs. Q-values represent expected future costs,
        and the agent learns to choose actions with the lowest Q-value.

        For proper Q-learning, next_state should be observed at the beginning
        of the next time step (year t+1) before the next action is taken.
        Call get_current_rl_state() at the start of each year to capture this.
        """
        if (self.policy_scenario in ["Simulated_Baseline", "BAU"]
                or self.decision_mode != "q_learning"):
            return

        if not (self.last_state and self.last_action_taken):
            return

        # Use cost directly (positive value)
        # Q-values represent expected cumulative COST, not reward
        step_cost = cost

        # Get current Q-value (represents expected future cost)
        old_q = self.q_table[self.last_state][self.last_action_taken]

        # Calculate TD target: C + γ·min Q(s',a')
        if next_state is not None:
            next_deficit = max(0.0, self.emissions - self.allowance - self.banked_allowances)
            if next_deficit <= 1e-9:
                # No economic choice in a surplus year. Include the known
                # net installment for contracts still active at the start of
                # that year; future surplus-credit revenue is not predicted.
                min_future_q = sum(
                    b.units * b.unit_cost_ref / b.lifespan * (1.0 - b.subsidy_rate)
                    for b in self.bmps
                )
            else:
                if next_state not in self.q_table:
                    if next_credit_price is None or next_penalty_price is None:
                        raise ValueError("Next-state prices required for total-cost initialization")
                    self.q_table[next_state] = self._initial_total_costs(
                        next_deficit, next_credit_price, next_penalty_price, next_subsidy_rate
                    )
                remaining = self.bmp_capcity - sum(b.units for b in self.bmps)
                feasible = ["Buy", "Penalty"]
                if remaining > 1e-9 and self.potential_reduction_mg_per_unit > 0:
                    feasible.insert(0, "Abate")
                min_future_q = min(self.q_table[next_state][a] for a in feasible)

            # TD target: Current cost + Discounted future cost
            td_target = step_cost + (self.discount_factor * min_future_q)
        else:
            # Terminal state: only immediate cost matters
            td_target = step_cost

        # TD Error: δ = Target - Current estimate
        td_error = td_target - old_q

        # Q-Update: Q ← Q + α·δ
        new_q = old_q + (self.learning_rate * td_error)

        # Store updated Q-value
        self.q_table[self.last_state][self.last_action_taken] = new_q

        # Record snapshot for convergence diagnostics
        self.q_value_history.append({
            "state": self.last_state,
            "action": self.last_action_taken,
            "q_values": {a: v for a, v in self.q_table[self.last_state].items()},
            "td_error": td_error,
        })
        self.epsilon_history.append(self.epsilon)

        # Decay epsilon (gradual shift from exploration to exploitation)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def get_current_rl_state(
        self,
        credit_price,
        penalty_price,
        price_floor,
        deficit_q1,
        deficit_q2,
        deficit_q3,
        deficit_edges=None,
    ):
        """
        Get current state for Q-learning without making decisions.

        Call this at the BEGINNING of each year (after emissions are known)
        to capture the 'next_state' for the previous year's learning update.

        Parameters
        ----------
        credit_price : float
            Current market credit price
        penalty_price : float
            Penalty price per Mg
        price_floor : float
            Minimum market price
        deficit_q1, deficit_q2, deficit_q3 : float
            Deficit quantiles for state discretization

        Returns
        -------
        tuple
            Current state representation (deficit_level, price_level)
        """
        if self.policy_scenario not in ["Cap_Trade", "Hybrid"]:
            return None

        # Calculate current balance
        current_balance = self.allowance + self.banked_allowances - self.emissions

        if current_balance >= 0:
            deficit = 0.0  # No deficit
        else:
            deficit = abs(current_balance)

        # Use existing state discretization
        return self._get_rl_state(
            deficit,
            credit_price,
            penalty_price,
            price_floor,
            deficit_q1,
            deficit_q2,
            deficit_q3,
            deficit_edges=deficit_edges,
        )

    def advance_year(self):
        """Age existing BMPs before the next year's adoption decisions."""
        for bmp in self.bmps:
            bmp.update_yr()
        self.bmps = [bmp for bmp in self.bmps if bmp.remaining_yrs > 0]
        self._update_bmp_state()

    def set_accounting_load(self, modeled_load_mg, previous_year_index,
                            response_delay_years):
        """Bridge active BMP credit until its physical effect enters the load."""
        gross = max(0.0, float(modeled_load_mg))
        pending_units = sum(
            bmp.units for bmp in self.bmps
            if previous_year_index < bmp.adoption_year_index + response_delay_years
        )
        credit = min(gross, pending_units * self.potential_reduction_mg_per_unit)
        self.gross_accounting_load_mg = gross
        self.active_bmp_credit_mg = credit
        self.emissions = gross - credit

    def _update_bmp_state(self):
        """Refresh adoption and nitrogen effects from active contracts."""
        self.has_bmp = int(bool(self.bmps))
        self.num_bmp_units = sum(b.units for b in self.bmps)
        if self.bmp_capcity > 0 and self.bmps:
            weighted_red = (
                sum(b.units * b.nit_reduction_rate for b in self.bmps)
                / self.bmp_capcity
            )
            self.erosion_discount_ratio = 1 - 0.75 * weighted_red
        else:
            self.erosion_discount_ratio = 1.0

    def act(self, bmp_ty=None, year_index=0):
        """Install this year's BMPs before the biophysical simulation."""
        if self.new_bmp_units > 0:
            contract = BMP(ty=bmp_ty, units=self.new_bmp_units, rngen=self.rngen)
            contract.adoption_year_index = year_index
            contract.subsidy_rate = self.current_subsidy_rate
            self.bmps.append(contract)

        self._update_bmp_state()
 
        # Banking logic (only for Cap_Trade if enabled)
        # Note: abm_nit_2 doesn't have banking, so this is for Cap_Trade/Hybrid only
        # For BAU compatibility, we skip banking entirely

        self.num_years_active += 1

        # Clean for next year
        self.new_bmp_units = 0


# ============================================================================
# POLICY MANAGER CLASS (Institution + Regulator)
# ============================================================================


class PolicyManager(object):
    """
    Unified policy manager handling both subsidy distribution (BAU/Hybrid)
    and market regulation (Cap_Trade/Hybrid).
    
    ODD+D References:
        I.ii.a Entities: Funding institution / regulator
        I.ii.b Attributes: Incentive policy state, remaining policy fund
        I.iii.a Process Scheduling:
            1. Set cap/allowances based on actual load (annually)
            2. Provide information for agents to decide: adopt, buy, or penalty
    """

    def __init__(
        self,
        policy_scenario,
        subsidy_budget=None,  # Total available budget
        annual_max_budget=None,
        final_target_reduction=0.26,
        penalty_per_mg=None,
        price_floor=None,
        penalty_multiplier=1.5,  # CHANGED: 1.5  to discourage penalty choice
        inflation_rate=0.0,
        # Subsidy rates (for sensitivity analysis)
        bau_subsidy_rate=0.75,
        ct_subsidy_rate=0.25,
        hybrid_social_rate=0.50,
        hybrid_economic_rate=0.25,
        dc=None,
    ):
        self.policy_scenario = policy_scenario

        # Subsidy State
        self.total_budget = subsidy_budget if subsidy_budget else float("inf")
        self.annual_max = annual_max_budget if annual_max_budget else float("inf")
        self.subsidy_spent_total = 0.0
        self.subsidy_spent_annual = 0.0

        # Market State
        self.final_target_reduction = final_target_reduction
        self.penalty_price = penalty_per_mg
        self.price_floor = price_floor
        self.penalty_multiplier = penalty_multiplier
        self.credit_price = price_floor if price_floor else 1500.0

        # Tracking
        self.market_volume_traded = 0.0
        self.inflation_rate = inflation_rate
        self.num_years_active = 0  # Track years for inflation adjustment
        self.dc = dc

        # Configurable subsidy rates (for sensitivity analysis)
        self.bau_subsidy_rate = bau_subsidy_rate
        self.ct_subsidy_rate = ct_subsidy_rate
        self.hybrid_social_rate = hybrid_social_rate
        self.hybrid_economic_rate = hybrid_economic_rate

    def annual_reset(self):
        """Reset annual counters."""
        self.subsidy_spent_annual = 0.0
        self.market_volume_traded = 0.0
        self.num_years_active += 1  # Increment year counter

    def request_subsidy(self, amount):
        """
        Process subsidy request (First-Come-First-Served).
        Returns the amount granted.
        """
        if amount <= 0:
            return 0.0

        # Check constraints
        if (self.subsidy_spent_annual + amount <= self.annual_max) and (
            self.subsidy_spent_total + amount <= self.total_budget
        ):

            self.subsidy_spent_annual += amount
            self.subsidy_spent_total += amount
            return amount
        else:
            return 0.0

    def set_allowances(self, agts, baseline_map, current_yr, start_yr, duration):
        """
        Set declining caps for Cap_Trade and Hybrid.
        
        Cap formula: Cap(t) = Baseline * (1 - target * (t+1)/T)
        
        This ensures:
        - Year 0 (t=0): Cap = Baseline * (1 - target/T) → Some reduction pressure
        - Final Year (t=T-1): Cap = Baseline * (1 - target) → Full target reached
        
        Example with 12-year duration and 26% target:
        - Year 0: Cap = Baseline * 97.8% (2.2% reduction)
        - Year 11: Cap = Baseline * 74% (26% reduction)
        """
        if self.policy_scenario in ["Simulated_Baseline", "BAU"]:
            return  # No caps

        t = current_yr - start_yr
        # Use (t+1) so Year 0 has some reduction pressure
        progress = min(1.0, max(0.0, (t + 1) / duration))
        reduction_factor = self.final_target_reduction * progress

        for agt_id, agt in agts.items():
            base = baseline_map.get(agt_id, 0)
            agt.allowance = base * (1.0 - reduction_factor)

    def calculate_dynamic_penalty(self, agts):
        """Set penalty based on agent MACs."""
        if self.policy_scenario in ["Simulated_Baseline", "BAU"]:
            return

        macs = [a.mac_per_mg for a in agts.values() if a.mac_per_mg != float("inf")]
        if not macs:
            return

        q3_mac = np.percentile(macs, 75)
        median_mac = np.median(macs)

        # Dynamic setting
        if self.penalty_price is None:
            self.penalty_price = q3_mac * self.penalty_multiplier

        if self.price_floor is None:
            # CHANGED: 0.5 → 0.75 to start closer to equilibrium (Issue #3)
            self.price_floor = median_mac * 0.75

        # Ensure legal bounds
        self.credit_price = max(self.credit_price, self.price_floor)
        self.credit_price = min(self.credit_price, self.penalty_price)

    def clear_market(self, agts):
        """
        Double auction market clearing with proper tracking of fulfilled/unfulfilled orders.
        
        Unfulfilled buyers will have their unfulfilled volume tracked for penalty calculation.
        """
        if self.policy_scenario not in ["Cap_Trade", "Hybrid"]:
            return

        buyers = [a for a in agts.values() if a.market_choice == "Buy"]
        sellers = [a for a in agts.values() if a.market_choice == "Sell"]

        # Calculate total demand and supply
        demand = sum(a.market_volume for a in buyers)
        supply = sum(a.market_volume for a in sellers)

        # Tatonnement Price Adjustment
        if demand > supply:
            self.credit_price *= 1.10  # Price up
        elif supply > demand:
            self.credit_price *= 0.90  # Price down

        # Bound price within floor and penalty ceiling
        self.credit_price = max(
            self.price_floor, min(self.penalty_price, self.credit_price)
        )

        # Calculate fill rate for buyers
        fill_rate = 1.0
        if demand > 0 and supply < demand:
            fill_rate = supply / demand
        elif demand == 0:
            fill_rate = 0.0

        # Execute trades for buyers
        for b in buyers:
            original_demand = b.market_volume
            filled_volume = original_demand * fill_rate  # What they actually got
            unfilled_volume = original_demand - filled_volume  # What they couldn't get
            
            # Update market_volume to reflect ONLY what was actually bought
            b.market_volume = filled_volume
            
            # Track unfulfilled demand for penalty calculation
            b.unfulfilled_demand = unfilled_volume

        # Sellers sell proportionally if supply > demand
        if supply > demand and supply > 0:
            sell_fill_rate = demand / supply
            for s in sellers:
                s.actually_sold_volume = s.market_volume * sell_fill_rate
        else:
            for s in sellers:
                s.actually_sold_volume = s.market_volume

        self.market_volume_traded = min(demand, supply)


# ============================================================================
# ENVIRONMENT CLASS (Biophysical Model)
# ============================================================================


class Env(object):
    """
    Biophysical environment for nitrogen transport simulation.
    GWLF-based watershed model routing through subbasin network.
    """

    def __init__(self, model_dict, prec, biomass, Q_frac, inflation_rate=0, dc=None):
        self.inflation_rate = inflation_rate
        self.model_dict = model_dict
        self.prec = prec
        self.biomass = biomass
        self.ratio_dict = cal_nit_ratio_dict(Q_frac, model_dict["Nitrogen"])

        # Time indices
        rng = prec.index
        rng_m = pd.date_range(rng[0], rng[-1], freq="MS")
        self.rng_index_D = {d: i for i, d in enumerate(rng)}
        self.rng_index_M = {m: i for i, m in enumerate(rng_m)}
        self.year0 = rng[0].year
        self.yearn = rng[-1].year
        self.year = self.year0
        self.num_month = len(rng_m)
        self.num_year = self.yearn - self.year0 + 1

        # Spatial structure
        self.sb_list = model_dict["WaterSystem"]["Outlets"]
        self.ro_list = list(model_dict["Routing"].keys())
        agt_list = []
        for sb in self.sb_list:
            agt_list += model_dict["Nitrogen"][sb]["Inputs"]["IDs"]
        self.agt_list = agt_list

        # Initialize data collector
        if dc is None:
            dc = Data_collector()
        dc.add_field(
            "Nit_M",
            {ro: [] for ro in self.ro_list},
            "Monthly nitrogen load at routing outlets.",
            "Mg",
        )
        dc.add_field(
            "Nit_Y",
            {ro: [] for ro in self.ro_list},
            "Annual nitrogen load at routing outlets.",
            "Mg",
        )
        dc.add_field(
            "Nit_M_sb",
            pd.DataFrame(),
            "Monthly nitrogen load at subbasin outlets.",
            "Mg",
        )
        dc.add_field(
            "Nit_Y_sb",
            pd.DataFrame(),
            "Annual nitrogen load at subbasin outlets.",
            "Mg",
        )
        dc.add_field(
            "Nit_M_agt", pd.DataFrame(), "Monthly nitrogen load at each agent.", "Mg"
        )
        dc.add_field(
            "Nit_Y_agt", pd.DataFrame(), "Annual nitrogen at each agent.", "Mg"
        )
        self.dc = dc

        print(
            f"Environment set for simulation period "
            f"{rng[0].strftime('%Y-%m-%d')} to {rng[-1].strftime('%Y-%m-%d')}"
        )

    def sim_yr(self, nit_discount_dict=None, biomass_yr=None):
        """Simulate one year of nitrogen transport with BMP effects."""
        yr = self.year

        if yr > self.yearn:
            print(
                f"Simulation year {yr} exceeds valid range {self.year0} to {self.yearn}"
            )
            return None

        prec_yr = self.prec.loc[str(yr)]
        if biomass_yr is None:
            biomass_yr = self.biomass.loc[str(yr)]

        model_dict = self.model_dict
        sim_seq = model_dict["SystemParsedData"]["SimSeq"]
        ratio_dict = self.ratio_dict
        dc = self.dc

        # Run nitrogen model with BMP effects
        SX, SX_agt = cal_nitrogen(
            model_dict["Nitrogen"],
            prec=prec_yr,
            biomass=biomass_yr,
            pd_date_index=prec_yr.index,
            output_agt=True,
            discount_dict=nit_discount_dict,
        )

        # Store results
        dc.Nit_M_sb = pd.concat([dc.Nit_M_sb, SX], axis=0)
        dc.Nit_M_agt = pd.concat([dc.Nit_M_agt, SX_agt], axis=0)
        dc.Nit_Y_sb = pd.concat([dc.Nit_Y_sb, SX.resample("YS").sum()], axis=0)
        dc.Nit_Y_agt = pd.concat([dc.Nit_Y_agt, SX_agt.resample("YS").sum()], axis=0)

        # Routing through network
        si, ei = (
            self.rng_index_M[datetime(yr, 1, 1)],
            self.rng_index_M[datetime(yr, 12, 1)],
        )

        SX_routed = copy(SX)
        for ro in sim_seq:
            ratio = ratio_dict[ro]
            load_ro_m = np.zeros(12)
            for sb in ratio:
                ratio_yr = ratio[sb][si : ei + 1, :].T
                ratio_ = np.multiply(ratio_yr, SX_routed[sb].values).T
                ratio_dict[ro][sb][si : ei + 1, :] = ratio_
                load_ro_m += ratio_dict[ro][sb][:, si : ei + 1].sum(axis=0)

            dc.Nit_M[ro] += list(load_ro_m)
            dc.Nit_Y[ro] += [sum(load_ro_m)]
            SX_routed[ro] = load_ro_m

        print(f"Nitrogen sim year {yr}. {yr - self.year0 + 1}/{self.num_year}")
        self.year += 1


# ============================================================================
# DATA COLLECTOR CLASS
# ============================================================================


class Data_collector(object):
    """General data container for storing simulation results."""

    def __init__(self):
        self.field_info = {}

    def add_field(self, field, data={}, desc=None, unit=None, check_exist=True):
        """Add a field to the data collector."""
        field = field.replace(" ", "_")
        if check_exist:
            if field in self.field_info.keys():
                print(
                    f"Field {field} already exists in the data collector. "
                    f"{field} is not added."
                )
            else:
                setattr(self, field, data)
                self.field_info[field] = {
                    "type": type(data),
                    "desc": desc,
                    "unit": unit,
                }
                print(f"Add field {field} ({type(data)})")
        else:
            setattr(self, field, data)
            self.field_info[field] = {"type": type(data), "desc": desc, "unit": unit}
            print(f"Add field {field} ({type(data)})")

    def del_field(self, field):
        """Delete a field from the data collector."""
        if field in self.field_info.keys():
            delattr(self, field)
            self.field_info.pop(field, None)
            print(f"Delete field {field}")
        else:
            print(f"Field {field} does not exist")

    def get_field(self, field, copy=False):
        """Get a field."""
        try:
            if copy:
                return deepcopy(getattr(self, field))
            else:
                return getattr(self, field)
        except Exception as e:
            print(e)
            return None

    def list_fields(self):
        """Print available fields in the data collector."""

        def dict_to_string(dictionary, indentor="  ", level=1):
            def dict_to_string_list(dictionary, indentor="  ", count=0, string=[]):
                for key, value in dictionary.items():
                    string.append(indentor * count + str(key))
                    if isinstance(value, dict) and count <= level:
                        string = dict_to_string_list(value, indentor, count + 1, string)
                    else:
                        string.append(indentor * (count + 1) + str(value))
                return string

            return "\n".join(dict_to_string_list(dictionary, indentor))

        print(dict_to_string(self.field_info))

    def get_dict(self, copy=False):
        """Get data collector in dictionary format."""
        if copy:
            return deepcopy(self.__dict__)
        else:
            return self.__dict__
