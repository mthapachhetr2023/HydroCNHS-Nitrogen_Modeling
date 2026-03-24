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

proj_path = "/Users/madanthapachhetri/Lehigh University Dropbox/Madan Thapa Chhetri/Project1/PhD Research/HydroCNHS/src/Final_Computations"
# os.chdir(os.path.join(proj_path, "Code"))
import pandas as pd
import numpy as np
from tqdm import tqdm
import geopandas as gpd
import matplotlib.pyplot as plt
import hydrocnhs as hy
import pickle

sys.path.append(proj_path)
from util import load_pkl, write_pkl, cal_nit_ratio_dict, sim_nit

# from abm import BMP, Farmer_agt, Intitution_agt, Env, Data_collector
# from abm import Data_collector, Env, Intitution_agt, BMP, Farmer_agt

gis_path = os.path.join(proj_path, r"GIS")
shp_path = os.path.join(proj_path, r"GIS/agents/SRB_agents_proj.shp")
# %%
# Preprocessing
wd = os.path.join(proj_path, r"Data")
neighbor_df = pd.read_csv(os.path.join(wd, "SRB_Agt_neighbor.csv"))
agt_ids = [i + 1 for i in range(330)]

n_adj_remove = {
    12: [24, 25],
    20: [91, 94],
    21: [91, 94],
    24: [12],
    25: [12],
    30: [91, 94],
    55: [111],
    88: [93],
    91: [20, 21, 30],
    92: [93],
    93: [88, 92],
    94: [20, 21, 30],
    111: [55],
    115: [124, 214],
    120: [127, 132],
    122: [127, 132],
    124: [115, 216],
    127: [120, 122, 134],
    132: [120, 122],
    134: [127],
    138: [228],
    140: [290],
    141: [290],
    142: [290],
    144: [215],
    161: [171, 174],
    165: [253],
    171: [161, 172],
    172: [171, 174],
    174: [161, 172],
    177: [181],
    178: [194],
    181: [177],
    192: [201],
    194: [178, 196],
    196: [194],
    201: [192, 205],
    202: [205],
    205: [201, 202],
    214: [115, 216],
    215: [144],
    216: [124, 214],
    228: [138],
    233: [287],
    234: [287],
    242: [244],
    244: [242],
    247: [255],
    249: [260, 293],
    251: [269],
    253: [165],
    255: [247],
    259: [272],
    260: [249, 269, 271, 296],
    261: [265],
    264: [265],
    265: [261, 264],
    269: [251, 260],
    271: [260, 274],
    272: [259],
    274: [271],
    287: [233, 234],
    290: [140, 141, 142],
    293: [249],
    296: [260],
    303: [317],
    310: [326, 328],
    317: [303],
    319: [328],
    326: [310],
    328: [319],
}
n_adj_add = {31: [39, 43], 39: [31], 43: [31]}

n_adj = {}
n_count = []
m_adj = {}
for agt_id in tqdm(agt_ids):

    def replace_m_neighbors(m_id, neighbor_df):  # Try this first else recursive
        m_adj_agts = neighbor_df.loc[
            neighbor_df["src_Agt_ID"] == str(m_id), "nbr_Agt_ID"
        ].to_list()
        m_adj_agts = [int(i) for i in m_adj_agts if "m" not in i]
        return m_adj_agts

    n_adj_agts = neighbor_df.loc[
        neighbor_df["src_Agt_ID"] == str(agt_id), "nbr_Agt_ID"
    ].to_list()
    m_adj[agt_id] = [i for i in n_adj_agts if "m" in i]
    adj_agts = []
    for i in n_adj_agts:
        if "m" in i:
            adj_agts += replace_m_neighbors(i, neighbor_df)
        else:
            adj_agts.append(int(i))
    if n_adj_remove.get(agt_id) is not None:
        n_adj[agt_id] = set(adj_agts) - set(n_adj_remove.get(agt_id))
    else:
        n_adj[agt_id] = set(adj_agts)
    n_adj[agt_id] = list(n_adj[agt_id])
    if n_adj_add.get(agt_id) is not None:
        n_adj[agt_id] += n_adj_add.get(agt_id)
    n_adj[agt_id] = list(set(n_adj[agt_id]))
    n_adj[agt_id].sort()
    if agt_id in n_adj[agt_id]:
        n_adj[agt_id].remove(agt_id)
    n_count.append(len(n_adj[agt_id]))

# %%
# Neighbor sb
inputs_path = os.path.join(proj_path, "Inputs")
wd2 = os.path.join(proj_path)
f = "Cali_Sb6_seed13"
sb = f[5:8]
# model_path = "/Users/madanthapachhetri/Lehigh University Dropbox/Madan Thapa Chhetri/Project1/PhD Research/HydroCNHS/src/TN_simulation/Cali_Sb6__test_seed13/Best_hydro_nit_Sb6_seed13_iter50.yaml"
model_dict = hy.load_model(
    os.path.join(wd2, f, "Best_hydro_nit_{}_iter50.yaml".format(f[5:]))
)

n_sb = {k: v["Inputs"]["IDs"] for k, v in model_dict["Nitrogen"].items()}
id2sb = {}
for k, v in model_dict["Nitrogen"].items():
    for i in v["Inputs"]["IDs"]:
        id2sb[i] = k

# Cropland
agt_gpd = gpd.read_file(shp_path)
agt_gpd["Cropland_ha"] = agt_gpd["area_ha"] * agt_gpd["farm%"]
cropland = {
    int(k): v
    for k, v in zip(agt_gpd["Agt_ID2"], agt_gpd["Cropland_ha"])
    if k is not None
}
np.quantile(agt_gpd["Cropland_ha"], 0.5)  # 1103.65


# agt order
wd = os.path.join(proj_path, r"exp7_abm")
(model_dict, prec_nit, biomass_nit, Q_frac) = load_pkl(
    os.path.join(wd, "his_nit_sim_data.pkl")
)
nit_sim_period = ("2005-1-1", "2021-12-31")
sim_seq = model_dict["SystemParsedData"]["SimSeq"]

SX, SX_agt, sim_nit_M, sim_nit_Y = sim_nit(
    model_dict,
    prec_nit,
    biomass_nit,
    Q_frac,
    nit_sim_period[0],
    nit_sim_period[1],
    sim_seq,
)
SX_agt = SX_agt.mean()
n_sb_ordered = {}
for k, v in n_sb.items():
    n_sb_ordered[k] = [
        agt_id for _, agt_id in sorted(zip(SX_agt[v], v), reverse=True)
    ]  # decending

"""# After: SX, SX_agt, sim_nit_M, sim_nit_Y = sim_nit(...)
# Reduce to per-agent means (Series)
SX_agt = SX_agt.mean()

# Ensure index is an Index (sometimes it can be weirdly typed)
SX_agt.index = pd.Index(SX_agt.index)


def order_ids_by_mean(series: pd.Series, ids: list):
    
    #Return ids sorted by decreasing series values, selecting by LABEL (not position).
    #Falls back to string matching if label types differ.
    #Ignores ids that are not present in the series index.
    
    # Fast path: exact label match
    if set(ids).issubset(series.index):
        vals = series.loc[ids]  # label-based
        pairs = list(zip(vals.values, ids))
    else:
        # Fallback: try stringified labels
        s2 = series.copy()
        s2.index = s2.index.map(str)
        ids_str = list(map(str, ids))
        vals = s2.reindex(ids_str)  # will yield NaN for missing
        pairs = [
            (val, orig_id) for val, orig_id in zip(vals.values, ids) if pd.notna(val)
        ]

    # Sort by value (desc), return ids
    return [agt_id for _, agt_id in sorted(pairs, reverse=True)]


n_sb_ordered = {}
for k, v in n_sb.items():
    n_sb_ordered[k] = order_ids_by_mean(SX_agt, v)"""

n_sb_ordered = {}
for k, v in n_sb.items():
    n_sb_ordered[k] = [
        agt_id for _, agt_id in sorted(zip(SX_agt[v], v), reverse=True)
    ]  # decending


# Beta coef
def mm_beta(mean, std):
    var = std**2 / 10  # 0.01
    a = (mean * (1 - mean) / var - 1) * mean
    b = (mean * (1 - mean) / var - 1) * (1 - mean)
    return a, b


a_tree1, b_tree1 = mm_beta(1 - 0.557576, 0.403514)
a_tree2, b_tree2 = mm_beta(1 - 0.639610, 0.381332)
a_mul1, b_mul1 = mm_beta(1 - 0.779851, 0.349603)
a_mul2, b_mul2 = mm_beta(1 - 0.718954, 0.400781)
beta_ab = {
    "Annual": {"low": (a_mul1, b_mul1), "high": (a_mul2, b_mul2)},
    "Cummulative": {"low": (a_tree1, b_tree1), "high": (a_tree2, b_tree2)},
}
write_pkl(
    os.path.join(wd, "abm_agt_attr.pkl"),
    (n_adj, n_sb, n_sb_ordered, cropland, beta_ab, id2sb),
)
# %% Plot adjecent neighbors map


# plt.hist(n_count)
def gpd_plot(
    gdf, col, title=None, bound=None, res=None, ro=None, river=None, fname=None
):
    # gdf (GeoDataFrame) instead of shadowing the geopandas module name `gpd`
    fig, ax = plt.subplots(figsize=(6, 4.5))
    gdf.plot(column=col, legend=True, ax=ax, zorder=1)

    if bound is not None:
        bound.boundary.plot(color="red", lw=0.5, ls="-", ax=ax, zorder=2)
    if river is not None:
        river.plot(color="lightblue", lw=0.2, ls="-", ax=ax, zorder=3)
    if res is not None:
        res.plot(color="brown", marker="^", markersize=3, ax=ax, zorder=4)
    if ro is not None:
        ro.plot(color="violet", marker="H", markersize=7, ax=ax, zorder=5)
    if title is not None:
        ax.set_title(title)

    ax.set_axis_off()

    # Robust labeling
    for _, row in gdf.iterrows():
        xy = row.get("coords", None)
        label = row.get("Agt_ID2", "")
        if xy is None:
            continue
        # ensure a tuple (x, y)
        if isinstance(xy, (list, tuple)) and len(xy) == 2:
            try:
                ax.annotate(
                    str(label),
                    xy=(float(xy[0]), float(xy[1])),
                    ha="center",
                    va="center",
                    fontsize=2,
                )
            except Exception:
                # silently skip any weird geometry/label issues
                pass

    if fname is not None:
        # ensure folder exists
        os.makedirs(os.path.dirname(fname), exist_ok=True)
        fig.savefig(fname, dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()
        plt.close(fig)


agt_gpd = gpd.read_file(shp_path)[["Agt_ID", "Agt_Name", "ID", "Agt_ID2", "geometry"]]

agt_gpd["coords"] = agt_gpd["geometry"].apply(
    lambda x: x.representative_point().coords[:]
)
agt_gpd["coords"] = [coords[0] for coords in agt_gpd["coords"]]

fig_folder = os.path.join(proj_path, "exp7_abm/Fig")
for agt_id in tqdm(agt_ids):
    n_adj_id = n_adj[agt_id]
    m_adj_id = m_adj[agt_id]
    neighbor = np.array([np.nan] * 579)
    neighbor[330:] = 0
    neighbor[agt_id - 1] = 100
    for i in n_adj_id:
        neighbor[i - 1] = 50
    m_adj_id_i = [agt_gpd["Agt_ID"].to_list().index(m_agt) for m_agt in m_adj_id]
    for i in m_adj_id_i:
        neighbor[i] = 80
    agt_gpd["neighbor"] = neighbor
    gpd_plot(
        agt_gpd,
        "neighbor",
        title=f"Agt {agt_id}",
        bound=agt_gpd,
        fname=os.path.join(fig_folder, f"{agt_id}.png"),
    )

# %% Save gpd
wd = os.path.join(proj_path, "exp7_abm")
agt_gpd = gpd.read_file(shp_path)
agt_gpd["Cropland_ha"] = agt_gpd["area_ha"] * agt_gpd["farm%"]
agt_gpd["coords"] = agt_gpd["geometry"].apply(
    lambda x: x.representative_point().coords[:]
)
agt_gpd["coords"] = [coords[0] for coords in agt_gpd["coords"]]
agt_gpd = agt_gpd[
    [
        "Agt_ID",
        "Agt_ID2",
        "Agt_Name",
        "ID",
        "Value_LS",
        "Value_K",
        "area_ha",
        "Cropland_ha",
        "coords",
        "geometry",
    ]
]
agt_gpd.index = agt_gpd["Agt_ID"]

sb_bound = gpd.read_file(os.path.join(gis_path, r"subbasin/subbasin_project.shp"))
res_point = gpd.read_file(
    os.path.join(gis_path, r"hydropower_dam/four_hydropower_dam_proj.shp")
)
ro_point = gpd.read_file(
    os.path.join(
        gis_path, r"usgs_streamgages/usgs_streamflow_gages_1985_2021_routing_proj.shp"
    )
)
river = gpd.read_file(
    os.path.join(gis_path, r"river_network_main/RiverNetwork_proj.shp")
)
# Corrected line
write_pkl(
    os.path.join(wd, f"plot_map_{sb}.pkl"),
    (agt_gpd, sb_bound, res_point, ro_point, river),
)
