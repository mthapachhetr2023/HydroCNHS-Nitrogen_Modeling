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
├── Outputs/                       # Refined figures used in the manuscript
├── sensitivity_results/           # GSA results: one folder per policy scenario + a Combined folder for figures
├── abm_integrated.py              # Main coupled ABM + natural system integration module
├── abm_sim_integrated.py          # Simulation driver that runs the coupled model and invokes figure generation
├── publication_figures.py         # Functions for generating publication-quality figures
├── sobol_sensitivity_analysis.py  # Sobol GSA evaluating how coupled-model parameters impact TN reduction,
│                                  #   BMP adoption rate, cost-effectiveness, and other outputs
├── sa_figure.py                   # Generates the sensitivity analysis summary figure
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
