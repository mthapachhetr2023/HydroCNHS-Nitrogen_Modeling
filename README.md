# HydroCNHS — Coupled Natural-Human System Model with Q-Learning for Agricultural Nitrogen Management

A modified version of the [HydroCNHS](https://github.com/philip928lin/HydroCNHS) Python package, extended with water quality modeling (nitrogen, sediment), agent-based modeling (ABM) with Q-learning, and cap-and-trade policy simulation for evaluating agricultural nitrogen management policies in the Susquehanna River Basin (SRB).

## About HydroCNHS

[HydroCNHS](https://hydrocnhs.readthedocs.io/) is an open-source Python package designed to build **coupled natural–human system (CNHS)** models. It integrates semi-distributed hydrological models with agent-based models (ABM), enabling researchers to simulate how human decisions and natural water processes interact over time. The framework supports modular coupling of rainfall-runoff models, streamflow routing, water quality transport, and human decision-making agents within a single simulation environment.

This repository extends the original HydroCNHS framework with:

- **Water quality modeling** — nitrogen transport and routing across sub-basins
- **Q-learning agents** — agricultural agents that adaptively learn Best Management Practice (BMP) adoption decisions, or buying credits or paying penalty in a cap-and-trade system and Hybrid system
- **Policy simulation** — evaluation of Business as usual commonly referred as Pay for Practice, cap-and-trade, and hybrid nitrogen management policy designs
- **Global sensitivity analysis** — Sobol-based GSA to assess how coupled-model parameters impact TN reduction, BMP adoption, and cost-effectiveness

## Manuscript

This repository supports the manuscript:

> **A coupled natural-human system model with Q-learning for evaluating agricultural nitrogen management policies**

## Revised Version (2026)

The model and results were updated for the revised manuscript. The main changes are:

- **Q-learning settings:** learning rate 0.725, discount factor 0.725, and a starting exploration rate of 0.175 that is multiplied by 0.90 after each update
- **Costs:** BMP cost is charged every year of the 5-year contract, and Q-values use each agent's total annual cost
- **New experiments:** 30 random seeds for each policy, BMP response delays, and tests of the state grid, credit banking, and neighbor network

Figures, tables, and data are in [`src/abm_testing/results_revision/`](src/abm_testing/results_revision/README.md). The full list of changes and the commands to run the model are in [`src/README.md`](src/README.md#revised-version-2026).

## Repository Structure

Detailed documentation for each component is available in the [`src/README.md`](src/README.md).

```
├── src/
│   ├── hydrocnhs/              # Core HydroCNHS Python package (hydrological + water quality + ABM)
│   ├── Final_Computations/     # Calibration workflows, input data, and results
│   ├── abm_testing/            # Coupled ABM simulations, sensitivity analysis, and publication figures
│   ├── pyproject.toml          # Package configuration
│   └── README.md               # Detailed documentation of all scripts and directories
├── .gitignore
└── README.md                   # This file
```

## Installation

```bash
pip install -e src/
```

### Dependencies

- Python ≥ 3.8
- numpy, scipy, pandas, matplotlib
- scikit-learn, joblib, tqdm
- deap (genetic algorithm calibration)
- ruamel.yaml, pyyaml

## Related Studies

This work builds upon and extends the following studies:

1. Lin, C.-Y., Yang, Y. C. E., & Wi, S. (2022). HydroCNHS: A Python Package of Hydrological Model for Coupled Natural–Human Systems. *Journal of Water Resources Planning and Management*, 148(12), 6022005. [https://doi.org/10.1061/(ASCE)WR.1943-5452.0001630](https://doi.org/10.1061/(ASCE)WR.1943-5452.0001630)

2. Lin, C.-Y., Yang, Y. C. E., & Chaudhary, A. K. (2023). Pay-for-practice or Pay-for-performance? A coupled agent-based evaluation tool for assessing sediment management incentive policies. *Journal of Hydrology*, 624, 129959. [https://doi.org/10.1016/j.jhydrol.2023.129959](https://doi.org/10.1016/j.jhydrol.2023.129959)

## Authors

- Madan Thapa Chhetri — Lehigh University
- Chung-Yi Lin — Original HydroCNHS package author

## License

MIT License. See [LICENSE](src/LICENSE) for details.
