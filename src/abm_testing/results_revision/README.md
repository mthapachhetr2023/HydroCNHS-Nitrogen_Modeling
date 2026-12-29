# Results in the revised manuscript

Figure and table numbers follow the revised manuscript and its Supplementary Information (SI).
Fig. 1, Fig. 2, and Fig. S2 are not model output, so they are not included here.

## Figures and tables

| File | Content | Script |
|---|---|---|
| `figures/Fig3.png` | BMP adoption, TN reduction, and outlet TN load | `revision_experiments/figure3_combined.py` |
| `figures/Fig4.png` | MAC supply curve and map | `revision_experiments/make_manuscript_figure_final.py` |
| `figures/Fig5.png` | Maps of compliance actions | same as Fig. 4 |
| `figures/Fig6.png` | Credit market | same as Fig. 4 |
| `figures/Fig7.png` | Sobol sensitivity indices | `gsa_figures.py` |
| `figures/FigS1.png` | Parts of the MAC calculation | same as Fig. 4 |
| `figures/FigS3.png`, `FigS4.png` | BMP response delay: 12-year mean, and year 12 | same as Fig. 4 |
| `figures/FigS5.png` | Actions by MAC group | `revision_experiments/mac_tier_actions.py` |
| `figures/FigS6.png` | Q-learning diagnostics | `revision_experiments/diagnostics_validation.py` |
| `figures/FigS7.png` | Actions by year | same as Fig. 4 |
| `figures/FigS8.png` | Cumulative cost and cost per Mg | same as Fig. 4 |
| `figures/FigS9.png` | State grid, credit banking, and network tests | same as Fig. 4 |
| `tables/Table3` | TN reduction, resource cost, and transfers | `revision_experiments/make_table3_cost.py` |
| `tables/TableS5` | Resource cost at other administrative rates | same as Table 3 |

## Data

| File | Content |
|---|---|
| `data/individual_runs.csv` | One row for each of the 600 runs (20 cases × 30 seeds) |
| `data/annual_trajectories.csv` | Yearly 30-run means and ranges for each case |
| `data/case_summary.csv` | 30-run summary for each case |
| `data/paired_differences.csv` | Differences between cases, paired by seed |
| `data/annual_tn_reduction_pct_by_lag.csv` | Yearly TN reduction for each BMP response delay |
| `data/fig5b_compliance_totals.csv` | Values in Fig. 5b |
| `data/figS1_agent_inputs.csv` | Mean agent values in Fig. 4 and Fig. S1 |
| `data/figS5_mac_group_actions.csv` | Values in Fig. S5 |
| `data/figS6_learning_diagnostics_by_year.csv` | Yearly values behind Fig. S6 |
| `sensitivity/sobol_indices_*.csv` | Sobol indices for each policy (Fig. 7) |
| `sensitivity/raw_results_*.csv` | All sensitivity runs for C&T and HYB |

In file and column names, `Cap_Trade` is C&T, `Hybrid` is HYB, and `Abate` is the action called Adopt in the
manuscript. Case names start with `reference` (main results), `lag` (response delay), `grid` (Q-learning state
grid), `bank` (credit banking), or `network` (six-neighbor network).

The full output of each agent in each run is about 500 MB, so it is not stored here. The commands in
[../../README.md](../../README.md#revised-version-2026) create it again.
