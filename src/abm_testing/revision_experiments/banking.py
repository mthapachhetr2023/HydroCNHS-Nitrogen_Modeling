"""One-year credit vintages for the market scenarios."""

from math import isclose


class OneYearCreditBank:
    """Carry unused current-year farm-level surplus into the next year only."""

    def __init__(self, agent_ids):
        self.balances = {agent_id: 0.0 for agent_id in agent_ids}

    def begin_year(self, agents):
        for agent_id, agent in agents.items():
            agent.banked_allowances = self.balances[agent_id]

    def settle_year(self, agents):
        totals = {
            "bank_open": 0.0,
            "credits_generated": 0.0,
            "bank_used_by_holder": 0.0,
            "credits_sold": 0.0,
            "bank_expired": 0.0,
            "bank_close": 0.0,
        }
        next_balances = {}
        for agent_id, agent in agents.items():
            old = self.balances[agent_id]
            own_use = min(old, max(0.0, agent.emissions - agent.allowance))
            old_available = old - own_use
            fresh = max(0.0, agent.allowance - agent.emissions)
            sold = (agent.actually_sold_volume
                    if agent.market_choice == "Sell" else 0.0)
            if sold < -1e-8 or sold > old_available + fresh + 1e-8:
                raise ValueError(f"Credit sale exceeds supply for agent {agent_id}")
            old_sold = min(old_available, sold)
            fresh_sold = max(0.0, sold - old_sold)
            expired = max(0.0, old_available - old_sold)
            carried = max(0.0, fresh - fresh_sold)
            if not isclose(old + fresh,
                           own_use + sold + expired + carried,
                           rel_tol=1e-9, abs_tol=1e-7):
                raise ValueError(f"Credit balance does not close for agent {agent_id}")
            next_balances[agent_id] = carried
            for key, amount in (
                ("bank_open", old), ("credits_generated", fresh),
                ("bank_used_by_holder", own_use), ("credits_sold", sold),
                ("bank_expired", expired), ("bank_close", carried),
            ):
                totals[key] += amount
        self.balances = next_balances
        return totals
