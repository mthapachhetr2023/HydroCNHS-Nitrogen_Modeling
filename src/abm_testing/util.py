import os
import pickle
import sys
from pathlib import Path
from copy import deepcopy, copy
import numpy as np
import pandas as pd
from pandas import DataFrame
from scipy import stats
from matplotlib import pyplot as plt

# Use the local package with the nitrogen API required by this ABM.
HY_PATH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HY_PATH))

import hydrocnhs as hy
import hydrocnhs.calibration as cali

from hydrocnhs.water_quality_model.nitrogen import Nitrogen as N


def cal_nitrogen(
    nitrogen_setting,
    prec,
    biomass,
    pd_date_index,
    output_agt=False,
    discount_dict=None,
):
    """
    Calculate monthly nitrogen supply for all subbasins.
    """
    outlets = list(nitrogen_setting.keys())
    t = len(pd_date_index)

    # --- Pre-computation Step ---
    rno3_dict, rnh4_dict, npu_dict, fert_dict = {}, {}, {}, {}

    for sb, v in nitrogen_setting.items():
        pars = v["Pars"]
        if sb not in prec or sb not in biomass:
            raise KeyError(f"Missing climate or biomass data for sub-basin {sb}")

        prec_cm = np.asarray(prec[sb])
        rno3_dict[sb] = N.calculate_NO3_rain(float(pars["rno3"]), prec_cm)
        rnh4_dict[sb] = N.calculate_NH4_rain(float(pars["rnh4"]), prec_cm)
        bm_sb = np.asarray(biomass[sb])
        n_conc_sb = float(pars["n_conc"])
        npu_dict[sb] = N.calculate_n_uptake(bm_sb, n_conc_sb)
        nue_sb = float(pars["nue"])
        fert_dict[sb] = N.calculate_fertilizer(npu_dict[sb], nue_sb)

    # --- Main Calculation Loop ---
    SX = []
    SX_agt_df = pd.DataFrame()

    for sb, v in nitrogen_setting.items():
        areas = np.asarray(v["Inputs"]["Areas"], dtype=float).reshape(
            1, -1
        )  # (1, n_agents)  ✅

        DR = v["Inputs"]["DR"]
        inputs = nitrogen_setting[sb]["Inputs"]
        # pars = nitrogen_setting[sb]["Pars"]

        rate = (
            np.asarray(rno3_dict[sb]).reshape(-1, 1)
            + np.asarray(rnh4_dict[sb]).reshape(-1, 1)
            + np.asarray(fert_dict[sb]).reshape(-1, 1)
            - np.asarray(npu_dict[sb]).reshape(-1, 1)
        )
        rate = np.maximum(0.0, rate)

        X0 = 0.001 * (rate @ areas)  # (t, n_agents)
        if discount_dict is None or discount_dict.get(sb) is None:
            X = X0
        else:
            dd_raw = np.asarray(discount_dict[sb], dtype=float)
            t, n_agents = rate.shape[0], areas.shape[1]

            # Normalize dd to match (t, n_agents)
            if dd_raw.ndim == 1:
                if dd_raw.size == n_agents:  # per-agent, constant over the year
                    dd = dd_raw.reshape(1, -1)  # (1, n_agents)
                elif dd_raw.size == t:  # per-day, same for all agents
                    dd = dd_raw.reshape(-1, 1)  # (t, 1)
                else:
                    raise ValueError(
                        f"Discount vector len={dd_raw.size} incompatible with t={t} or n_agents={n_agents}."
                    )
            elif dd_raw.ndim == 2:
                if dd_raw.shape == (t, n_agents):  # full daily x agent matrix
                    dd = dd_raw
                elif dd_raw.shape == (1, n_agents):  # row vector
                    dd = dd_raw
                elif dd_raw.shape == (t, 1):  # column vector per day
                    dd = dd_raw
                elif dd_raw.shape == (n_agents, 1):  # wrong orientation -> fix
                    dd = dd_raw.T  # (1, n_agents)
                else:
                    raise ValueError(
                        f"Discount matrix shape {dd_raw.shape} incompatible with (t,n_agents)=({t},{n_agents})."
                    )
            else:
                raise ValueError("Unsupported discount array dimensionality.")

            X = X0 * dd  # (t, n_agents)

        # Caluate total monthly sedement supply at the subbasin outlets.
        SX_agt = (
            np.array(inputs["DR"])
            * DataFrame(X, index=pd_date_index).resample("MS").sum()
        )
        SX_sb = SX_agt.sum(axis=1)
        SX.append(SX_sb)

        # output agt
        if output_agt:
            SX_agt.columns = v["Inputs"]["IDs"]
            SX_agt_df = pd.concat([SX_agt_df, SX_agt], axis=1)

    SX = DataFrame(np.array(SX).T, index=SX_sb.index, columns=outlets)
    if output_agt:
        return SX, SX_agt_df
    else:
        return SX  # df, Monthly, subbasin level


def cal_nit_ratio_dict(Q_frac, nitrogen_setting, pd_date_index=None):
    """
    Calculate distribution ratio for nitrogen routing.
    """
    if pd_date_index is not None:
        Q_frac_D = {ro: sbs.loc[pd_date_index, :] for ro, sbs in Q_frac.items()}
    else:
        Q_frac_D = deepcopy(Q_frac)
    Q_frac_M = {}
    for ro, sbs in Q_frac_D.items():
        df_copy = sbs.copy()
        for sb in df_copy.columns:
            df_copy[sb] = df_copy[sb] ** (nitrogen_setting[sb]["Pars"]["sq_power"])
        Q_frac_M[ro] = df_copy.resample("MS").sum()

    # Get the length from a representative subbasin, ensuring it exists
    first_ro = next(iter(Q_frac_M))
    l = Q_frac_M[first_ro].shape[0]

    def cal_nit_ratio(ro, sb):
        ratio = np.zeros((l - 12, l - 1))
        for i in range(l - 12):
            Q = Q_frac_M[ro][sb].values
            window = Q[i : i + 12]
            window_sum = np.sum(window)
            if window_sum > 0:
                ratio[i, i : i + 12] = window / window_sum
            else:  # handle zero-flow case
                ratio[i, i : i + 12] = 1 / 12
        return ratio

    ratio_dict = {
        ro: {sb: cal_nit_ratio(ro, sb) for sb in sbs.columns}
        for ro, sbs in Q_frac_M.items()
    }
    return ratio_dict


def route_nit(SX, ratio_dict, route_setting, sim_seq):
    """
    Route nitrogen.
    """
    SX_routed = copy(SX)
    nit_M = {}
    nit_Y = {}
    for ro in sim_seq:
        ratio = ratio_dict[ro]
        SX_temp = {
            sb: np.multiply(ratio[sb].T, SX_routed[sb].values).sum(axis=1)[
                : SX_routed[sb].shape[0]
            ]
            for sb in ratio
        }
        SX_temp = DataFrame(SX_temp, index=SX.index)
        nit_M[ro] = SX_temp.sum(axis=1)
        nit_Y[ro] = nit_M[ro].resample("YS").sum()
        # Update routing outlet's SX_routed to the routed one for downstream simulation.
        SX_routed[ro] = nit_M[ro]
    return pd.DataFrame(nit_M), pd.DataFrame(nit_Y)


def sim_nit(
    model_dict: dict,
    prec: dict,
    biomass: dict,
    Q_frac: dict,
    start: str,
    end: str,
    sim_seq: list[str],
    output_agt: bool = True,
    discount_dict: dict = None,
):
    """
    Simulate nitrogen loads and route them. This is a wrapper for the procedural functions.
    """
    # Create the date index for the simulation period
    pd_date_index = pd.date_range(start, end, freq="D")

    # Call cal_nitrogen with the CORRECT set of arguments
    SX, SX_agt = cal_nitrogen(
        nitrogen_setting=model_dict["Nitrogen"],
        prec=prec,
        biomass=biomass,
        pd_date_index=pd_date_index,
        output_agt=output_agt,
        discount_dict=discount_dict,
    )

    # Prepare for routing: Q_frac needs to span one extra year
    try:
        end_plus_one_year = pd.to_datetime(end) + pd.DateOffset(years=1)
        routing_date_index = pd.date_range(start, end_plus_one_year, freq="D")
    except Exception:
        end_plus_one_year = f"{int(end[:4]) + 1}{end[4:]}"
        routing_date_index = pd.date_range(start, end_plus_one_year, freq="D")

    ratio_dict = cal_nit_ratio_dict(
        Q_frac, model_dict["Nitrogen"], pd_date_index=routing_date_index
    )

    nit_M, nit_Y = route_nit(SX, ratio_dict, model_dict.get("Routing", {}), sim_seq)

    # Returning placeholders for consistency with other versions
    return SX, SX_agt, nit_M, nit_Y


# -------------------------------------------------------------
# Calibration utilities and plotting
# -------------------------------------------------------------


class CallBack(object):
    def __init__(self, printout=True):
        self.been_called = False
        self.ncalls = 0
        self.x_list = []
        self.print = bool(printout)

    def printout(self):
        print(f"#{self.ncalls}")

    def __call__(self, x, *_):
        self.x_list.append(x)
        self.been_called = True
        self.ncalls += 1
        if self.print:
            self.printout()


def opt_func(
    x,
    model_dict,
    prec,
    biomass,
    Q_frac,
    formatter,
    sim_seq,
    obv_M_nit,
    obv_Y_nit,
    targets=[],
    cali_start="2005-01-01",
    cali_end="2022-12-31",
):
    """Parameters
    ----------
    x : 1darray
        calibration parameters.
    model_dict : dict
        HydroCNHS model.
    prec : dict
        HydroCNHS input format. Length has to be the same as the calibration period.
    Q_frac : dict
        HydroCNHS output. Length has to be 1 year longer than cali_end.
    formatter : dict
        Converting x to df for feed in model_dict.
    sim_seq : list
        Simulation seq from upstream to downstream (model_dict).
        obv_M_nit : DataFrame
        With a Datetime index.
    obv_Y_nit : DataFrame
        With a Datetime index.
    targets : list, optional
        List of a calibration target outlets. The default is [].
    cali_start : str, optional
        yyyy-mm-dd. The default is "2003-1-1".
    cali_end : str, optional
        yyyy-mm-dd. The default is "2014-12-31"."""

    ### Create a new model.
    df_list = cali.Convertor().to_df_list(x, formatter)
    model = deepcopy(model_dict)
    model = hy.load_df_to_model_dict(model, df_list[0], "Nitrogen", "Pars")

    ### Generate datetime index
    cali_end_ = str(int(cali_end[0:4]) + 1) + cali_end[4:]  #
    rng = pd.date_range(cali_start, cali_end)  # nitrogen sim
    rng_ = pd.date_range(cali_start, cali_end_)  # Calculate ratio

    # Nitrogen Simiulation
    TN, _ = cal_nitrogen(model["Nitrogen"], prec, biomass, pd_date_index=rng)
    ratio_dict = cal_nit_ratio_dict(Q_frac, model["Nitrogen"], pd_date_index=rng_)
    nit_M, nit_Y = route_nit(TN, ratio_dict, model["Routing"], sim_seq)

    ### Calculate KGE (fitness)
    indi = hy.Indicator()
    inds = []
    for tar in targets:
        inds.append(indi.kge(obv_M_nit[cali_start:cali_end][tar], nit_M[tar]))
    fitness = np.mean(inds)
    return -fitness


def plot_nit_ts(obv_nit, sim_nit, p="Y", targets=None):
    if targets is None:
        targets = list(sim_nit.columns)
    fig, axes = plt.subplots(
        ncols=3, nrows=2, figsize=(6, 3.2), sharey=False, sharex=True
    )
    fig.tight_layout()
    axes = axes.flatten()
    for i, ro in enumerate(targets[: len(axes)]):
        ax = axes[i]
        obv = obv_nit[ro]
        sim = sim_nit[ro]
        x = [v.year for v in obv.index]
        ax.plot(x, sim, color="tab:blue", label="Sim")
        ax.plot(x, obv, color="k", lw=0.8, ls="--", label="Obv")
        ax.set_title(ro)
        if not sim.empty:
            ax.set_ylim([0, sim.max() * 1.5])
        ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

        indicators = {
            "r": hy.Indicator.get_r(obv, sim),
            "kge": hy.Indicator.get_kge(obv, sim),
        }
        name = {"r": "$r$", "kge": "kge"}
        string = "\n".join(f"{name[k]:^4}: {round(v,3)}" for k, v in indicators.items())

        props = dict(boxstyle="round", facecolor="wheat", alpha=0.7)
        ax.annotate(
            string,
            xy=(0.05, 0.95),
            xycoords="axes fraction",
            va="top",
            ha="left",
            transform=ax.transAxes,
            fontsize=9,
            bbox=props,
        )

        if i == 2:
            ax.legend(ncol=2, bbox_to_anchor=(1, 1.5), fontsize=9, loc="upper right")

        fig.add_subplot(111, frameon=False)
        plt.tick_params(
            labelcolor="none", top=False, bottom=False, left=False, right=False
        )
        if p == "M":
            plt.ylabel("Monthly TN (Mg)", fontsize=11)
            plt.xlabel("Month", fontsize=11)
        elif p == "Y":
            plt.ylabel("Annual TN (Mg)", fontsize=11)
            plt.xlabel("Year", fontsize=11)


def plot_nit_reg(obv_nit, sim_nit, p="Y", same_xy_limit=True, targets=None):
    if targets is None:
        try:
            targets = list(sim_nit.keys())
        except Exception:
            targets = list(sim_nit)
    fig, axes = plt.subplots(ncols=3, nrows=2, figsize=(6, 3.2))
    fig.tight_layout(h_pad=1.25)
    axes = axes.flatten()
    for i, ro in enumerate(targets[: len(axes)]):
        ax = axes[i]
        x_obv = np.array(obv_nit[ro])
        y_sim = np.array(sim_nit[ro])

        mask = np.isfinite(x_obv) & np.isfinite(y_sim)
        if mask.sum() >= 2:
            slope, intercept, r_value, p_value, std_err = stats.linregress(
                x_obv[mask], y_sim[mask]
            )
            line = slope * x_obv + intercept
            ax.plot(x_obv, line, "r", label=f"y={slope:.2f}x+{intercept:.2f}")

        ax.ticklabel_format(style="sci", axis="both", scilimits=(0, 0))
        ax.set_title(ro)
        ax.scatter(x_obv, y_sim, color="k", s=3.5)
        ax.legend(fontsize=6, loc="lower right")

        if same_xy_limit and mask.any():
            Max = np.nanmax([x_obv[mask].max(), y_sim[mask].max()])
            Min = np.nanmin([x_obv[mask].min(), y_sim[mask].min()])
            ax.set_xlim(Min, Max)
            ax.set_ylim(Min, Max)
            interval = (Max - Min) / 10 if Max > Min else 1.0
            diagonal = np.arange(Min, Max + interval, interval)
            ax.plot(diagonal, diagonal, "b", linestyle="dashed", lw=1)

        indicators = {
            "r": hy.Indicator.get_r(x_obv, y_sim),
            "kge": hy.Indicator.get_kge(x_obv, y_sim),
        }
        name = {"r": "$r$", "kge": "kge"}
        string = "\n".join(f"{name[k]:^4}: {round(v,3)}" for k, v in indicators.items())

        props = dict(boxstyle="round", facecolor="wheat", alpha=0.7)
        ax.annotate(
            string,
            xy=(0.05, 0.95),
            xycoords="axes fraction",
            va="top",
            ha="left",
            transform=ax.transAxes,
            fontsize=7,
            bbox=props,
        )

        fig.add_subplot(111, frameon=False)
        plt.tick_params(
            labelcolor="none", top=False, bottom=False, left=False, right=False
        )
        if p == "M":
            plt.ylabel("Monthly sim TN (Mg)", fontsize=11)
            plt.xlabel("\nMonthly obv TN (Mg)", fontsize=11)
        elif p == "Y":
            plt.ylabel("Annual sim TN (Mg)", fontsize=11)
            plt.xlabel("\nAnnual obv TN (Mg)", fontsize=11)


def cal_batch_indicator(period, target, df_obv, df_sim):
    """Compute mean indicator over targets."""
    df_obv = df_obv[period[0] : period[1]]
    df_sim = df_sim[period[0] : period[1]]
    Indicator = hy.Indicator()
    df = pd.DataFrame()
    for item in target:
        df_i = Indicator.cal_indicator_df(
            df_obv[item],
            df_sim[item],
            index_name=item,
            indicators_list=["kge", "r", "rmse", "nse"],
        )
        df = pd.concat([df, df_i], axis=0)
    df_mean = pd.DataFrame(df.mean(axis=0), columns=["Mean"]).T
    df = pd.concat([df, df_mean], axis=0)
    return df


def load_pkl(path):
    with open(path, "rb") as file:
        pkl = pickle.load(file)
    return pkl


def write_pkl(path, data, warning=True):
    """
    Save any pickleable data to disk.
    """
    if warning and os.path.exists(path):
        print(f"File exists! {path}")
        raise FileExistsError(path)
    with open(path, "wb") as file:
        pickle.dump(data, file)
    return path


class Map(object):
    def __init__(self):
        wd = str(Path(__file__).resolve().parent / "exp7_abm")
        (agt_gpd, ro_bound, res_point, ro_point, river) = load_pkl(
            os.path.join(wd, "plot_map_Sb6.pkl")
        )
        self.agt_gpd = agt_gpd
        self.ro_bound = ro_bound
        self.res_point = res_point
        self.ro_point = ro_point
        self.river = river

        self.container = []
        self.temp_container = []

    def add_container(self, container, fixed=True):
        self.container += container

    def clean_container(self):
        self.container = []

    def get_c(self, fixed):
        if fixed:
            c = self.container
        else:
            c = self.temp_container
        return c

    def add(self, ax_command, fixed=True):
        c = self.get_c(fixed)
        c.append(lambda: ax_command)

    def add_gpd_col(
        self,
        col,
        legend=True,
        vmin=None,
        vmax=None,
        zorder=1,
        fixed=True,
        cmap="Oranges",
    ):
        c = self.get_c(fixed)
        c.append(
            lambda ax: self.agt_gpd.plot(
                ax=ax,
                column=col,
                legend=legend,
                zorder=1,
                vmax=vmax,
                vmin=vmin,
                cmap=cmap,
            )
        )

    def add_srb_river(self, color="deepskyblue", lw=0.3, ls="-", zorder=3, fixed=True):
        c = self.get_c(fixed)
        c.append(
            lambda ax: self.river.plot(ax=ax, color=color, lw=lw, ls=ls, zorder=zorder)
        )

    def add_ro_bound(self, color="k", lw=0.4, ls="-", zorder=2, fixed=True):
        c = self.get_c(fixed)
        c.append(
            lambda ax: self.ro_bound.boundary.plot(
                ax=ax, color=color, lw=lw, ls=ls, zorder=zorder
            )
        )

    def add_agt_bound(self, color="dimgray", lw=0.2, ls="-", zorder=2, fixed=True):
        c = self.get_c(fixed)
        c.append(
            lambda ax: self.agt_gpd.boundary.plot(
                ax=ax, color=color, lw=lw, ls=ls, zorder=zorder
            )
        )

    def add_reservoirs(
        self, color="brown", marker="^", markersize=3, zorder=4, fixed=True
    ):
        c = self.get_c(fixed)
        c.append(
            lambda ax: self.res_point.plot(
                ax=ax, color=color, marker=marker, markersize=markersize, zorder=zorder
            )
        )

    def add_ro(self, color="violet", marker="H", markersize=7, zorder=5, fixed=True):
        c = self.get_c(fixed)
        c.append(
            lambda ax: self.ro_point.plot(
                ax=ax, color=color, marker=marker, markersize=markersize, zorder=zorder
            )
        )

    def plot(self, figsize=(6, 4.5), title=None, show=True, ax=None):
        if ax is None:
            fig, ax = plt.subplots(figsize=figsize)
        [i(ax) for i in self.container + self.temp_container]
        ax.set_axis_off()
        if title is not None:
            ax.set_title(title, fontsize=11)
        self.temp_container = []
        if show and ax is not None:
            plt.show()
        elif show is False and ax is None:
            return fig, ax


# srb_map = Map()
# srb_map.add_gpd_col(col="area_ha")
# srb_map.add_srb_river()
# srb_map.add_ro()
# srb_map.add_ro_bound()
# srb_map.add_agt_bound(color="orange", fixed=False)
# srb_map.add_reservoirs()
# srb_map.plot()
# srb_map.plot(title="Yeah!")


def savefig(fig, path, dpi=330, bbox_inches="tight", transparent=False):
    # dpi='figure'
    fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches, transparent=transparent)
