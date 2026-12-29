"""Consistent annual and cumulative reviewer metrics."""

import numpy as np
import pandas as pd

from .config import OUTLET, START_YEAR, WARMUP_YEARS


def _sum(field, dc):
    return float(sum(getattr(dc, field, [])))


def summarize_run(dc_baseline, dc_policy, *, outlet=OUTLET,
                  start_year=START_YEAR, warmup_years=WARMUP_YEARS):
    baseline = np.asarray(dc_baseline.Nit_Y[outlet], dtype=float)[warmup_years:]
    policy = np.asarray(dc_policy.Nit_Y[outlet], dtype=float)[warmup_years:]
    if len(baseline) != len(policy) or len(policy) != len(dc_policy.adoption_rate):
        raise ValueError("Baseline, policy, and adoption years do not align")
    if not np.isfinite(baseline).all() or not np.isfinite(policy).all():
        raise ValueError("Nonfinite outlet TN load")
    reduced = baseline - policy
    years = np.arange(start_year + warmup_years,
                      start_year + warmup_years + len(policy))
    percent = np.divide(reduced * 100.0, baseline,
                        out=np.full(len(reduced), np.nan), where=baseline != 0)
    bmp_cost = _sum("annual_bmp_cost", dc_policy)
    admin_cost = 0.10 * bmp_cost
    transaction_cost = _sum("annual_transaction_cost", dc_policy)
    resource_cost_before_admin = bmp_cost + transaction_cost
    resource_cost = resource_cost_before_admin + admin_cost
    total_reduced = float(sum(reduced))
    total_baseline = float(sum(baseline))
    # Same definition as Fig. S5b: 100 x cumulative reduced / cumulative baseline.
    cumulative_pct = 100.0 * total_reduced / total_baseline

    annual = pd.DataFrame({
        "year": years,
        "baseline_tn_mg": baseline,
        "policy_tn_mg": policy,
        "tn_reduced_mg": reduced,
        "tn_reduction_pct": percent,
        "adoption_rate": dc_policy.adoption_rate,
        "active_bmp_units": dc_policy.total_bmp_units,
        "bmp_cost_usd": dc_policy.annual_bmp_cost,
        "admin_cost_usd": np.asarray(dc_policy.annual_bmp_cost) * 0.10,
        "transaction_cost_usd": dc_policy.annual_transaction_cost,
        "penalties_usd": dc_policy.total_penalties,
        "subsidies_usd": dc_policy.subsidy_spent_annual,
        "credit_traded_mg": dc_policy.market_volume,
        "unfulfilled_demand_mg": dc_policy.unfulfilled_demand,
        "bank_close_mg": dc_policy.bank_close,
        "bank_expired_mg": dc_policy.bank_expired,
    })
    summary = {
        "policy_years": len(policy),
        "outlet": outlet,
        "cumulative_tn_reduced_mg": total_reduced,
        "cumulative_baseline_tn_mg": total_baseline,
        "cumulative_tn_reduction_pct": cumulative_pct,
        "mean_annual_tn_reduction_pct": float(np.nanmean(percent)),
        "final_year_tn_reduction_pct": float(percent[-1]),
        "mean_adoption_rate": float(np.mean(dc_policy.adoption_rate)),
        "final_adoption_rate": float(dc_policy.adoption_rate[-1]),
        "gross_bmp_cost_usd": bmp_cost,
        "admin_cost_usd": admin_cost,
        "transaction_cost_usd": transaction_cost,
        "resource_cost_before_admin_usd": resource_cost_before_admin,
        "resource_cost_usd": resource_cost,
        "resource_cost_per_mg_tn_reduced_usd": (
            resource_cost / total_reduced if total_reduced > 0 else None
        ),
        "resource_cost_per_mg_before_admin_usd": (
            resource_cost_before_admin / total_reduced
            if total_reduced > 0 else None
        ),
        "resource_cost_per_pct_reduction_usd": (
            resource_cost / cumulative_pct if cumulative_pct > 0 else None
        ),
        "penalties_usd": _sum("total_penalties", dc_policy),
        "subsidies_usd": _sum("subsidy_spent_annual", dc_policy),
        "credit_purchases_usd": _sum("annual_credit_payment", dc_policy),
        "credit_sales_usd": _sum("annual_credit_revenue", dc_policy),
        "credit_traded_mg": _sum("market_volume", dc_policy),
        "unfulfilled_demand_mg": _sum("unfulfilled_demand", dc_policy),
        "banked_credits_end_mg": float(dc_policy.bank_close[-1]),
        "banked_credits_expired_mg": _sum("bank_expired", dc_policy),
        "pending_bmp_effect_agent_years": int(
            dc_policy.pending_bmp_effect_agent_years
        ),
        "q_state_visits": int(sum(
            sum(counts.values()) for counts in dc_policy.q_state_visits
        )),
        "q_states_visited": int(len(set().union(*(
            set(counts) for counts in dc_policy.q_state_visits
        )))),
        "q_greedy_revisit_count": int(sum(dc_policy.q_greedy_revisit_count)),
        "q_greedy_action_stability": (
            sum(dc_policy.q_greedy_stable_count)
            / sum(dc_policy.q_greedy_revisit_count)
            if sum(dc_policy.q_greedy_revisit_count) else None
        ),
    }
    return summary, annual
