# Create a script to generate and save the model inputs for ABM simulation
import os
import sys

import sys
from pathlib import Path

# point to the local HydroCNHS/src folder
HY_PATH = Path(
    "/Users/madanthapachhetri/Lehigh University Dropbox/Madan Thapa Chhetri/Project1/PhD Research/HydroCNHS/src"
)
sys.path.insert(0, str(HY_PATH))

import hydrocnhs as hy

proj_path = "/Users/madanthapachhetri/Lehigh University Dropbox/Madan Thapa Chhetri/Project1/PhD Research/HydroCNHS/src"
# os.chdir(os.path.join(proj_path, "Code"))
import pandas as pd
import numpy as np
from tqdm import tqdm
import geopandas as gpd
import matplotlib.pyplot as plt

# import hydrocnhs as hy
import pickle

sys.path.append(proj_path)
from util import load_pkl, write_pkl, cal_nit_ratio_dict, sim_nit

# from abm import Data_collector, Env, Intitution_agt, BMP, Farmer_agt

# %%
# Test
sim_path = os.path.join(proj_path, "Final_Computations")
wd = os.path.join(sim_path, r"exp5_seq_cali_nit")
inputs_path = os.path.join(sim_path, r"Inputs")
cali_data = load_pkl(os.path.join(inputs_path, "hydro_cali_2004_2022.pkl"))
(temp, prec, pet, biomass, Q_M, Q_Y, nit_M, nit_Y, _) = cali_data
cli_nit_sim_data = load_pkl(os.path.join(inputs_path, "cli_nit_sim_2005_2021.pkl"))
prec_nit = cli_nit_sim_data[1]
biomass_nit = cli_nit_sim_data[3]

prec_nit = pd.DataFrame(prec_nit, index=pd.date_range("2005-1-1", "2021-12-31"))
biomass_nit = pd.DataFrame(biomass_nit, index=pd.date_range("2005-1-1", "2021-12-31"))

f = "Cali_Sb6_seed5"
sb = f[5:8]
model_dict = hy.load_model(
    os.path.join(wd, f, "Best_hydro_nit_{}_iter50.yaml".format(f[5:]))
)
model = hy.Model(model_dict, f)
Q = model.run(temp, prec, pet, biomass)
Q_frac = model.dc.get_field("Q_frac", copy=True)

Q_frac = {
    ro: pd.DataFrame(sbs, index=model.pd_date_index)["2005-1-1":"2022-12-31"]
    for ro, sbs in Q_frac.items()
}

wd = os.path.join(sim_path, "exp7_abm")
write_pkl(
    os.path.join(wd, "his_nit_sim_data.pkl"),
    (model_dict, prec_nit, biomass_nit, Q_frac),
)
