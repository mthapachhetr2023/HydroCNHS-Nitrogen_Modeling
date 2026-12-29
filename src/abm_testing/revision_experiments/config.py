"""Prespecified one-factor-at-a-time reviewer experiment matrix."""

from dataclasses import asdict, dataclass

SEEDS = tuple(range(42, 72))
POLICIES = ("BAU", "Cap_Trade", "Hybrid")
OUTLET = "Sb6_2"
START_YEAR = 2005
WARMUP_YEARS = 5
# Q-learning settings reported in the revised manuscript (Section 3.2.1).
Q_LEARNING = {
    "learning_rate": 0.725,
    "discount_factor": 0.725,
    "epsilon": 0.175,
    "epsilon_decay": 0.90,
}


# No cost escalation: the annual BMP cost per hectare is constant.
INFLATION_RATE = 0.0


@dataclass(frozen=True)
class ExperimentCase:
    name: str
    policy: str
    response_delay_years: int = 0
    state_bins: int = 4
    credit_banking: bool = False
    network: str = "spatial"
    decision_mode: str = "q_learning"
    bmp_cost_mode: str = "annual"
    q_init_mode: str = "immediate_cost"

    def model_options(self):
        return {
            key: value
            for key, value in asdict(self).items()
            if key in ("response_delay_years", "state_bins", "credit_banking",
                       "decision_mode", "bmp_cost_mode", "q_init_mode")
        }


def build_cases():
    cases = []
    for policy in POLICIES:
        cases.append(ExperimentCase(
            f"reference_{policy}",
            policy,
            q_init_mode="zero" if policy == "BAU" else "immediate_cost",
        ))
    for bins in (3, 5):
        for policy in ("Cap_Trade", "Hybrid"):
            cases.append(
                ExperimentCase(f"grid_{bins}x{bins}_{policy}", policy, state_bins=bins)
            )
    for lag in (1, 2, 3):
        for policy in POLICIES:
            cases.append(
                ExperimentCase(
                    f"lag_{lag}_{policy}",
                    policy,
                    response_delay_years=lag,
                    q_init_mode="zero" if policy == "BAU" else "immediate_cost",
                )
            )
    for policy in ("Cap_Trade", "Hybrid"):
        cases.append(ExperimentCase(f"bank_1_{policy}", policy, credit_banking=True))
    for policy in ("BAU", "Hybrid"):
        cases.append(
            ExperimentCase(
                f"network_6_{policy}",
                policy,
                network="random_six",
                q_init_mode="zero" if policy == "BAU" else "immediate_cost",
            )
        )
    assert len(cases) == 20 and len({case.name for case in cases}) == 20
    return tuple(cases)
