import unittest
from types import SimpleNamespace
import numpy as np
from abm_integrated import Farmer_agt

class TestTotalCost(unittest.TestCase):
    def setUp(self):
        self.a = Farmer_agt(id=1, cropland_area=2000, baseline_load_mg=100,
                            alpha=1, beta=1, neighbors_adj=[],
                            rngen=np.random.default_rng(42), policy_scenario='Cap_Trade',
                            q_init_mode='immediate_cost', bmp_cost_mode='annual')
        self.a.potential_reduction_mg_per_unit = 10
        self.a.bmps = [SimpleNamespace(units=1, unit_cost_ref=5000, lifespan=5, subsidy_rate=.25)]

    def test_total_cost_initialization_accounts_for_capacity(self):
        vals = self.a._initial_total_costs(20, 100, 200)
        self.assertAlmostEqual(vals['Buy'], 750 + 20 * 105)
        self.assertAlmostEqual(vals['Penalty'], 750 + 20 * 200)
        self.assertAlmostEqual(vals['Abate'], 750 + (22.73*2.47105)*1000*.75 + 10*200)

    def test_initializer_uses_configured_subsidy(self):
        low = self.a._initial_total_costs(10, 100, 200, 0.0)['Abate']
        high = self.a._initial_total_costs(10, 100, 200, 0.5)['Abate']
        self.assertAlmostEqual(low - high, (22.73 * 2.47105) * 1000 * 0.5)

    def test_future_minimum_excludes_infeasible_adoption(self):
        a=self.a
        a.bmps[0].units=2
        a.emissions=10; a.allowance=0; a.banked_allowances=0
        a.last_state=('old',); a.last_action_taken='Buy'
        a.q_table={('old',): {'Buy': 100}, ('next',): {'Abate': 0, 'Buy': 80, 'Penalty': 100}}
        a.learning_rate=1; a.discount_factor=.5
        a.learn_from_experience(100, ('next',), 100, 200)
        self.assertEqual(a.q_table[('old',)]['Buy'], 140)

    def test_surplus_bootstrap_includes_active_bmp_cost(self):
        a=self.a
        a.emissions=0; a.allowance=10; a.banked_allowances=0
        a.last_state=('old',); a.last_action_taken='Buy'
        a.q_table={('old',): {'Buy': 100}}
        a.learning_rate=1; a.discount_factor=.5
        a.learn_from_experience(100, ('next',), 100, 200)
        self.assertEqual(a.q_table[('old',)]['Buy'], 475)
        self.assertNotIn(('next',), a.q_table)

    def test_new_following_state_uses_total_costs(self):
        a=self.a
        a.emissions=20; a.allowance=0; a.banked_allowances=0
        a.last_state=('old',); a.last_action_taken='Buy'
        a.q_table={('old',): {'Buy': 100}}
        a.learn_from_experience(500, ('next',), 100, 200)
        self.assertAlmostEqual(a.q_table[('next',)]['Buy'], 2850)

if __name__ == '__main__': unittest.main()
