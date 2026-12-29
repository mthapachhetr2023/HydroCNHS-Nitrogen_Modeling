"""Annual shift of BMP source-reduction multipliers."""


class BMPResponseQueue:
    """Shift each year's active-BMP multiplier by a fixed number of years.

    The snapshot is indexed by agent ID, not by subbasin position. The caller
    remains responsible for building the biophysical model's ordered vectors.
    """

    def __init__(self, delay_years):
        if not isinstance(delay_years, int) or not 0 <= delay_years <= 3:
            raise ValueError("delay_years must be one of 0, 1, 2, 3")
        self.delay_years = delay_years
        self.snapshots = {}

    def record(self, year_index, agents):
        if year_index in self.snapshots:
            raise ValueError(f"BMP response already recorded for year {year_index}")
        self.snapshots[year_index] = {
            agent_id: float(agent.erosion_discount_ratio)
            for agent_id, agent in agents.items()
        }

    def for_year(self, year_index, agent_ids):
        source_year = year_index - self.delay_years
        snapshot = self.snapshots.get(source_year, {})
        return {agent_id: snapshot.get(agent_id, 1.0) for agent_id in agent_ids}

    def pending_effect_years(self, last_year_index):
        """Count nontrivial agent-year effects scheduled beyond the horizon."""
        return sum(
            ratio < 1.0
            for year, snapshot in self.snapshots.items()
            if year + self.delay_years > last_year_index
            for ratio in snapshot.values()
        )
