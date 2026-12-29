# HydroCNHS — Coupled Natural-Human System Model with Q-Learning for Agricultural Nitrogen Management

A modified version of the [HydroCNHS](https://github.com/philip928lin/HydroCNHS) Python package, extended with water quality modeling (nitrogen, sediment), agent-based modeling (ABM) with Q-learning, and cap-and-trade policy simulation for evaluating agricultural nitrogen management policies.

This repository supports the manuscript:

> **A coupled natural-human system model with Q-learning for evaluating agricultural nitrogen management policies**

## Repository Structure

```
├── hydrocnhs/                  # Core Python package
│   ├── calibration/            # Genetic algorithm calibration (DEAP)
│   ├── rainfall_runoff_model/  # ABCD, GWLF, PET models
│   ├── water_quality_model/    # Nitrogen, sediment routing
│   ├── hydrocnhs.py            # Main simulation engine
│   ├── abm.py                  # Agent-based modeling framework
│   ├── routing.py              # Streamflow routing
│   ├── model_builder.py        # Model configuration builder
│   └── util.py                 # Utility functions
├── Final_Computations/         # Manuscript computations (see details below)
├── abm_testing/                # Coupled ABM simulations, sensitivity analysis, and figures (see details below)
├── pyproject.toml              # Package configuration
└── LICENSE                     # MIT License
```

### Final_Computations

This directory contains all scripts, data, and results for the calibration, simulation, and analysis workflows.

```
Final_Computations/
├── Cali_Sb{1–6}_seed{3,5,13}/   # Calibrated parameter sets (6 sub-basins × 3 random seeds)
├── Data/                         # Required datasets for running simulations
├── exp7_abm/                     # Serialized (.pkl) input files for streamlined ABM execution
├── GIS/                          # Shapefiles used in the analysis (e.g., SRB_AGENTS, subbasin boundaries)
├── Inputs/                       # Systematically organized simulation and calibration input data
├── templates/                    # YAML configuration files for calibration of each model's parameters
├── 7-0_ABM_inputs.py             # Prepares input files containing fixed agent information
├── 7-1_ABM_sim.py                # Precomputes model input data (e.g., Q-fractions for N/sediment routing)
│                                 #   after calibration to accelerate coupled ABM execution
├── data_download.ipynb           # Downloads and preprocesses the required datasets
├── TN_Sim_final.ipynb            # Calibration workflow for sub-basins Sb1, Sb2, Sb4, and Sb5
├── seq_nit_cali_Sbs_36_abm.ipynb # Calibration for sub-basin Sb3 (requires upstream outlet inputs)
├── seq_nit_cali_Sbs_6_abm.ipynb  # Calibration for sub-basin Sb6 (requires upstream outlet inputs)
├── seq_cali_performance_final.ipynb # Evaluates calibrated parameter sets and computes performance metrics
└── util.py                       # Utility functions used across scripts
```

#### Scripts & Notebooks

| File | Description |
|------|-------------|
| `7-0_ABM_inputs.py` | Prepares input files containing fixed agent information that remains constant across simulations. |
| `7-1_ABM_sim.py` | Precomputes model input data after calibration (e.g., Q-fractions crucial for routing nitrogen and sediment), reducing runtime during coupled ABM execution. |
| `data_download.ipynb` | Downloads and preprocesses the required datasets for the study. |
| `TN_Sim_final.ipynb` | Calibrates total nitrogen (TN) parameters for sub-basins Sb1, Sb2, Sb4, and Sb5. |
| `seq_nit_cali_Sbs_36_abm.ipynb` | Calibrates sub-basin Sb3, which requires inputs from upstream outlet results. |
| `seq_nit_cali_Sbs_6_abm.ipynb` | Calibrates sub-basin Sb6, which requires inputs from upstream outlet results. |
| `seq_cali_performance_final.ipynb` | Evaluates different calibrated parameter sets and computes performance metrics. |
| `util.py` | Shared utility functions used by the calibration and simulation scripts. |

#### Calibration Results

The folders `Cali_Sb1_seed3` through `Cali_Sb6_seed13` contain calibrated parameter sets for six sub-basins, each run with three random seeds (3, 5, and 13) to assess calibration robustness.

### abm_testing

This directory contains scripts for running the coupled ABM–natural system simulations, generating publication figures, and performing global sensitivity analysis (GSA).

```
abm_testing/
├── Data/                          # Required datasets for simulations (same structure as Final_Computations)
├── exp5_seq_cali_nit/             # Calibrated parameter sets for all sub-basins (3 seeds each)
├── exp7_abm/                      # Input files required for coupled ABM and natural system modeling
├── results_revision/              # Figures, tables, and data in the revised manuscript
├── revision_experiments/          # Scripts for the 600 revision runs, tables, and figures
├── tests/                         # Tests of the Q-learning cost calculations
├── Outputs/                       # Figures from the original submission
├── sensitivity_results/           # GSA results from the original submission
├── abm_integrated.py              # Main coupled ABM + natural system integration module
├── abm_sim_integrated.py          # Simulation driver that runs the coupled model and invokes figure generation
├── publication_figures.py         # Functions for generating publication-quality figures
├── sobol_sensitivity_analysis.py  # Sobol GSA evaluating how coupled-model parameters impact TN reduction,
│                                  #   BMP adoption rate, cost-effectiveness, and other outputs
├── sobol_sensitivity_fixed_target.py          # GSA with the 26% target fixed (used for BAU)
├── sobol_sensitivity_fixed_target_penalty.py  # Same, with the penalty varied (used for C&T and HYB)
├── gsa_figures.py                 # Fig. 7 of the revised manuscript
├── sa_figure.py                   # Sensitivity figure from the original submission
└── util.py                        # Utility functions used across scripts
```

#### Scripts

| File | Description |
|------|-------------|
| `abm_integrated.py` | Main integration module coupling the ABM with the natural system model. |
| `abm_sim_integrated.py` | Simulation driver that executes the coupled model; also calls functions from `publication_figures.py` to generate figures. |
| `publication_figures.py` | Contains functions for producing publication-quality figures from simulation results. |
| `sobol_sensitivity_analysis.py` | Performs Sobol global sensitivity analysis to evaluate how different coupled-model parameters impact TN reduction, BMP adoption rate, cost-effectiveness, and other key outputs. |
| `sa_figure.py` | Generates the combined sensitivity analysis figure from GSA results. |
| `util.py` | Shared utility functions used by the simulation and analysis scripts. |

## Revised Version (2026)

### What changed in the model

| Topic | Revised model |
|---|---|
| Q-learning settings | Learning rate 0.725, discount factor 0.725, starting exploration rate 0.175, multiplied by 0.90 after each update |
| Starting Q-values | Each agent's estimated total annual cost of each action |
| Q-learning cost | Total annual cost to the agent, including payments on active BMP contracts |
| Q-learning states | 4 deficit × 4 price × 2 BMP capacity categories (32 states). Agents choose only feasible actions |
| BMP cost | Charged every year of the 5-year contract, with no inflation |
| BMP contracts | Active for the full 5 years |
| Remaining deficit | A deficit left after BMP adoption goes to the credit market or is penalized |
| Penalties | Totals include penalties on credit requests that could not be filled |
| Runs | 30 seeds (42 to 71) for each case |

These settings are the defaults in the code. The calibrated watershed model and its inputs did not change. The earlier version of the code is in the Git history.

### How to run it

Run these from `src/abm_testing/`. The scripts also need `seaborn`, `geopandas`, and, for the sensitivity analysis, `SALib`.

```bash
# Quick check: one seed for the three policies
python -m revision_experiments.run_matrix --execute --seeds 42 \
  --cases reference_BAU reference_Cap_Trade reference_Hybrid --output-dir revision_experiments/check

# All 600 runs, saved in revision_experiments/outputs/
python -m revision_experiments.run_matrix --execute
python -m revision_experiments.validate_runs --require-complete

# Tables and figures
python -m revision_experiments.make_tables --require-complete
python -m revision_experiments.make_table3_cost
python -m revision_experiments.make_manuscript_figure_final
python -m revision_experiments.figure3_combined
python -m revision_experiments.mac_tier_actions
python -m revision_experiments.diagnostics_validation \
  --input-dir revision_experiments/outputs --output-dir revision_experiments/outputs/diagnostics

# Sensitivity analysis (Fig. 7)
python sobol_sensitivity_fixed_target.py --scenarios BAU
python sobol_sensitivity_fixed_target_penalty.py
```

## Installation

```bash
pip install -e .
```

### Dependencies

- numpy, scipy, pandas, matplotlib
- scikit-learn, joblib, tqdm
- deap (genetic algorithm calibration)
- ruamel.yaml, pyyaml

## Key Features

- **Hydrological modeling**: ABCD and GWLF rainfall-runoff models with Hamon PET
- **Water quality routing**: Nitrogen, phosphorus, and sediment transport
- **Agent-based modeling**: Agricultural agents with Q-learning decision-making
- **Policy simulation**: Cap-and-trade, regulatory, and hybrid nitrogen management policies
- **Sequential calibration**: Multi-subbasin calibration with genetic algorithms
- **Sensitivity analysis**: Parameter sensitivity for ABM components

## Study Area

Susquehanna River Basin (SRB), divided into 6 HUC-8 subbasins with agricultural agents.

## Authors

- Madan Thapa Chhetri — Lehigh University
- Chung-Yi Lin — Original HydroCNHS package author

## License

MIT License. See [LICENSE](LICENSE) for details.

## Acknowledgments

This work builds upon the [HydroCNHS](https://github.com/philip928lin/HydroCNHS) framework by Chung-Yi Lin.
