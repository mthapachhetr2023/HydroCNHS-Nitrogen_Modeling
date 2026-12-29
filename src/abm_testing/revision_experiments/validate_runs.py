"""Validate saved annual outputs and accounting identities."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import INFLATION_RATE, SEEDS, build_cases
from .run_matrix import DEFAULT_OUTPUT, file_sha256, load_pickle


def _close(actual, expected):
    return np.allclose(actual, expected, rtol=1e-8, atol=1e-6)


def validate_one(run_dir, expected_q_learning=None):
    record = json.loads((run_dir / "summary.json").read_text())
    dc = load_pickle(run_dir / "collector.pkl.gz")
    annual = pd.read_csv(run_dir / "annual.csv")
    errors = []
    q_learning = record.get("q_learning")
    if not isinstance(q_learning, dict) or not {
            "learning_rate", "discount_factor", "epsilon", "epsilon_decay"
    }.issubset(q_learning):
        errors.append("Missing Q-learning settings")
    elif expected_q_learning is not None and q_learning != expected_q_learning:
        errors.append("Q-learning settings differ from expected settings")
    if record.get("inflation_rate") != INFLATION_RATE:
        errors.append("Inflation rate differs from config.INFLATION_RATE")
    if len(dc.has_bmp.index) != 330 or len(dc.Nit_Y_agt.columns) != 330:
        errors.append("Run does not include all 330 farmer agents")
    network_input = record.get("network_input")
    if record["case"]["network"] == "random_six":
        if not network_input:
            errors.append("Missing saved network input provenance")
        else:
            network_path = Path(network_input["path"])
            if (not network_path.exists() or
                    file_sha256(network_path) != network_input["sha256"]):
                errors.append("Saved network input changed after the run")
    elif network_input is not None:
        errors.append("Spatial reference has a network input override")
    if len(annual) != 12 or len(dc.adoption_rate) != 12:
        errors.append("Expected 12 policy years")
    if list(annual.year) != list(range(2010, 2022)):
        errors.append("Wrong policy-year labels")
    for column in ("baseline_tn_mg", "policy_tn_mg", "tn_reduced_mg"):
        if not np.isfinite(annual[column]).all():
            errors.append(f"Nonfinite {column}")
    if not _close(annual.baseline_tn_mg - annual.policy_tn_mg,
                  annual.tn_reduced_mg):
        errors.append("TN reduction does not equal baseline minus policy")
    if not _close(np.asarray(dc.total_demand),
                  np.asarray(dc.market_volume)
                  + np.asarray(dc.unfulfilled_demand)):
        errors.append("Market demand does not balance")
    accounting_fields = (
        "compliance_deficit_mg", "abate_credit_mg", "credit_bought_mg",
        "penalty_volume_mg", "selected_action",
    )
    if any(not hasattr(dc, field) for field in accounting_fields):
        errors.append("Missing per-agent compliance accounting fields")
    else:
        deficit = dc.compliance_deficit_mg.to_numpy(float)
        abate = dc.abate_credit_mg.to_numpy(float)
        bought = dc.credit_bought_mg.to_numpy(float)
        penalty = dc.penalty_volume_mg.to_numpy(float)
        if not _close(deficit, abate + bought + penalty):
            errors.append("Farm-level compliance deficits do not balance")
        if min(deficit.min(), abate.min(), bought.min(), penalty.min()) < -1e-7:
            errors.append("Negative compliance quantity")
        if not _close(bought.sum(axis=0), dc.market_volume):
            errors.append("Purchased farm credits differ from market volume")
        if record["case"]["policy"] != "BAU":
            if not _close(penalty.sum(axis=0) * np.asarray(dc.penalty_price),
                          dc.total_penalties):
                errors.append("Penalty quantities differ from payments")
        if not _close((penalty > 1e-9).sum(axis=0), dc.num_penalized):
            errors.append("Penalty event counts differ from quantities")
    if not _close(dc.cost_share.to_numpy(float).sum(axis=0),
                  dc.subsidy_spent_annual):
        errors.append("Per-agent annual subsidies differ from aggregate")
    if not _close(np.asarray(dc.annual_resource_cost),
                  1.1 * np.asarray(dc.annual_bmp_cost)
                  + np.asarray(dc.annual_transaction_cost)):
        errors.append("Resource cost does not balance")
    if not _close(dc.annual_credit_payment, dc.annual_credit_revenue):
        errors.append("Gross buyer payments differ from seller receipts")
    bank_residual = (
        np.asarray(dc.bank_open) + np.asarray(dc.credits_generated)
        - np.asarray(dc.bank_used_by_holder) - np.asarray(dc.credits_sold)
        - np.asarray(dc.bank_expired) - np.asarray(dc.bank_close)
    )
    if not _close(bank_residual, 0):
        errors.append("Banked credit ledger does not balance")
    if record["case"]["credit_banking"]:
        if not _close(dc.credits_sold, dc.market_volume):
            errors.append("Banked credit sales differ from market trades")
    elif any(dc.bank_close):
        errors.append("No-banking run has a bank balance")
    if not _close(sum(annual.tn_reduced_mg),
                  record["metrics"]["cumulative_tn_reduced_mg"]):
        errors.append("Annual TN reduction differs from summary")
    for visits in dc.q_state_visits:
        if len(visits) > 2 * record["case"]["state_bins"] ** 2:
            errors.append("Q-state occupancy exceeds configured grid")
            break
    return errors


def validate_all(output_dir, require_complete=False):
    output_dir = Path(output_dir)
    expected = {(case.name, seed) for case in build_cases() for seed in SEEDS}
    found = set()
    problems = {}
    for summary in sorted(output_dir.glob("*/seed_*/summary.json")):
        run_dir = summary.parent
        case = run_dir.parent.name
        seed = int(run_dir.name.removeprefix("seed_"))
        found.add((case, seed))
        try:
            issues = validate_one(run_dir)
        except Exception as exc:
            issues = [repr(exc)]
        if issues:
            problems[str(run_dir)] = issues
    if require_complete and found != expected:
        problems["matrix"] = [
            f"{len(expected - found)} missing and {len(found - expected)} unexpected runs"
        ]
    result = {"checked_runs": len(found), "problem_count": len(problems),
              "problems": problems}
    (output_dir / "validation.json").write_text(json.dumps(result, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    report = validate_all(args.output_dir, args.require_complete)
    print(f"Checked {report['checked_runs']} runs; "
          f"{report['problem_count']} had problems")
    if report["problem_count"]:
        for name, issues in report["problems"].items():
            print(name, "; ".join(issues))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
