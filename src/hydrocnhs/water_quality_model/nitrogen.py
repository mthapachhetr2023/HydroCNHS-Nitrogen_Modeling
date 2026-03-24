# --- START OF REFACTORED FILE nitrogen.py ---

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple

# REFACTOR: Define physical and chemical constants in a dedicated, well-documented block.
# This avoids "magic numbers" in the calculation logic.
# SWAT-banit constants

RAIN_DEPOSITION_FACTOR = (
    0.01  # Conversion factor for wet deposition (mg/L * mm -> kg/ha)
)


class Nitrogen:
    def __init__(
        self,
        prec,
        biomass,
        Q_frac,
        model_dict,
        dam_agts_TN_dict=None,
    ):
        """
        temp, prec, pet, biomass are dict[str -> 1D array-like] at daily timestep.
        Units:
          - temp: °C (daily mean)
          - prec: cm (Daymet) -> internally converted to mm
          - pet : cm (Daymet) -> internally converted to mm
          - biomass: kg/ha
        """

        self.prec = prec
        self.biomass = biomass
        nitrogen_setting = model_dict["Nitrogen"]
        dam_agts = model_dict["SystemParsedData"]["DamAgents"]
        sim_seq = model_dict["SystemParsedData"]["SimSeq"]

        self.nitrogen_setting = nitrogen_setting
        self.dam_agts = dam_agts or []
        self.sim_seq = sim_seq

        self.annual_cycle_start_month = model_dict["WaterSystem"]["Nitrogen"].get(
            "StartMonth"
        )

        if dam_agts is not None:
            assert (
                dam_agts_TN_dict is not None
            ), "Dam agents' monthly TN data is required."
        else:
            self.dam_agts = []
        self.dam_agts_TN_dict = dam_agts_TN_dict

        self.hydro_start_date = pd.to_datetime(
            model_dict["WaterSystem"]["StartDate"], format="%Y/%m/%d"
        )
        self.hydro_end_date = pd.to_datetime(
            model_dict["WaterSystem"]["EndDate"], format="%Y/%m/%d"
        )
        self.pd_hydro_dates = pd.date_range(
            start=self.hydro_start_date, end=self.hydro_end_date, freq="D"
        )
        self.max_nit_end_date = self.hydro_end_date - pd.DateOffset(years=1)

        self.Q_frac_m = {
            ro: pd.DataFrame(sbs, index=self.pd_hydro_dates).resample("MS").sum()
            for ro, sbs in Q_frac.items()
        }
        self.Q_frac_m_sq = Nitrogen.cal_Q_frac_m_sq(
            self.Q_frac_m, self.nitrogen_setting
        )

        self.SX_record = (
            pd.DataFrame(
                0.0,
                index=self.pd_hydro_dates,
                columns=list(nitrogen_setting.keys()) + list(self.dam_agts),
            )
            .resample("MS")
            .sum()
        )

        self.simulated_start_date_tracker = None
        self.simulated_end_date_tracker = self.hydro_start_date
        self.TN_M = self.SX_record.copy()
        self.TN_Y = self.TN_M.resample("YS").sum()

    def get_monthly_TN(self):
        return self.TN_M.loc[
            self.simulated_start_date_tracker : self.simulated_end_date_tracker,
            self.sim_seq,
        ]

    def get_yearly_TN(self):
        return self.TN_Y.loc[
            self.simulated_start_date_tracker : self.simulated_end_date_tracker,
            self.sim_seq,
        ]

    def set_nit_dates(self, nit_start_date, nit_end_date):
        """Set nitrogen simulation dates."""
        if nit_start_date is None:
            if self.simulated_end_date_tracker == self.hydro_start_date:
                self.nit_start_date = self.hydro_start_date
            else:
                self.nit_start_date = self.simulated_end_date_tracker + pd.DateOffset(
                    months=1
                )
        else:
            self.nit_start_date = pd.to_datetime(nit_start_date, format="%Y/%m/%d")
            assert (
                self.nit_start_date >= self.hydro_start_date
            ), "Nitrogen simulation start date must be after hydrological start date."

        if self.simulated_start_date_tracker is None:
            self.simulated_start_date_tracker = self.nit_start_date

        if nit_end_date is None:
            self.nit_end_date = self.max_nit_end_date
        else:
            self.nit_end_date = pd.to_datetime(nit_end_date, format="%Y/%m/%d")
            assert (
                self.nit_end_date <= self.max_nit_end_date
            ), "nitrogen simulation end date must be 1 year before hydrological simulation end date."

        self.pd_nit_dates = pd.date_range(
            start=self.nit_start_date, end=self.nit_end_date, freq="D"
        )

        self.pd_nit_dates_m = pd.date_range(
            start=f"{self.nit_start_date.year}/{self.nit_start_date.month}",
            end=f"{self.nit_end_date.year}/{self.nit_end_date.month}",
            freq="MS",
        )

        self.from_index = self.pd_hydro_dates.get_loc(self.nit_start_date)
        self.to_index = self.pd_hydro_dates.get_loc(self.nit_end_date)

    def run_TN(self, nit_start_date=None, nit_end_date=None):
        """
        Run nitrogen transport simulation (monthly routing, yearly aggregation).

        Returns
        -------
        TN_routed_M : pd.DataFrame  # Mg/month
        TN_routed_Y : pd.DataFrame  # Mg/year
        """
        # 1) Dates & slices
        self.set_nit_dates(nit_start_date, nit_end_date)
        fi, ti = self.from_index, self.to_index
        pd_nit_dates = self.pd_nit_dates
        pd_nit_dates_m = self.pd_nit_dates_m

        # Slice inputs
        prec_nit = {sb: v[fi : ti + 1] for sb, v in self.prec.items()}
        biomass_nit = {sb: v[fi : ti + 1] for sb, v in self.biomass.items()}

        nitrogen_setting = self.nitrogen_setting

        # 2) Per-SB wet deposition & uptake (daily, per-ha)
        rno3_dict, rnh4_dict, npu_dict, fert_dict = {}, {}, {}, {}
        for sb, v in nitrogen_setting.items():
            pars = v["Pars"]

            rno3 = self.calculate_NO3_rain(pars["rno3"], prec_nit[sb])
            rnh4 = self.calculate_NH4_rain(pars["rnh4"], prec_nit[sb])

            # uptake from positive biomass increase (use n_conc as coeff as you wrote)
            npu = self.calculate_n_uptake(biomass_nit[sb], pars["n_conc"])

            fert = self.calculate_fertilizer(
                nup_series=npu,
                nue=pars["nue"],
                no3_rain=rno3,
                nh4_rain=rnh4,
                soil_supply=None,
                fert_max=pars.get("fert_max"),
            )

            rno3_dict[sb] = rno3
            rnh4_dict[sb] = rnh4
            npu_dict[sb] = npu
            fert_dict[sb] = fert

        # 3) Daily TN supply (k×t) → monthly pre-routing per SB (like sediment)
        TN_df_dict = {}
        for sb, v in nitrogen_setting.items():
            pars = v["Pars"]
            inputs = v["Inputs"]
            Areas = np.array(inputs["Areas"], dtype=float)  # (k,)

            TN_daily = self.cal_nitrogen_daily(
                rno3=rno3_dict[sb],
                rnh4=rnh4_dict[sb],
                npu=npu_dict[sb],
                fert=fert_dict[sb],
                Areas=Areas,
            )
            DR = inputs["DR"]
            # IMPORTANT: match sediment’s API — pass by position to avoid kwarg name mismatch
            TN_sb = Nitrogen.cal_SX(DR, TN_daily, pd_nit_dates)
            TN_df_dict[sb] = TN_sb

        # 4) Dam agents (monthly)
        if (
            getattr(self, "dam_agts_TN_dict", None) is not None
            and len(self.dam_agts) > 0
        ):
            for agt in self.dam_agts:
                TN_df_dict[agt] = self.dam_agts_TN_dict.loc[pd_nit_dates_m, agt]

        # Monthly pre-routing matrix
        TN = pd.concat(TN_df_dict, axis=1)

        # 5) Add to records (use a generic monthly buffer; re-use SX_record only if intended)
        self.SX_record.loc[TN.index, TN.columns] = TN

        # 6) Routing (identical to sediment)
        annual_cycle_start_month = self.annual_cycle_start_month
        Q_frac_m_sq = self.Q_frac_m_sq

        ind0 = self.SX_record.index.get_loc(TN.index[0])
        back = ind0 - max(ind0 - 11, 0)
        TN_routed_M = self.SX_record.iloc[ind0 - back : ind0 + TN.shape[0], :].copy()

        for ro in self.sim_seq:
            L = TN_routed_M.shape[0]
            Q_frac_m_sq_ro = Q_frac_m_sq[ro]
            q0 = Q_frac_m_sq_ro.index.get_loc(TN_routed_M.index[0])

            for sb_route in Q_frac_m_sq_ro.columns:
                ratios = np.zeros((L, L + 11))
                for i in range(L):
                    Q = Q_frac_m_sq_ro[sb_route][q0 + i : q0 + i + 12]

                    if annual_cycle_start_month is not None:
                        acm = annual_cycle_start_month
                        if acm != Q.index[0].month:
                            try:
                                cut = [ts.month for ts in Q.index].index(acm)
                                Q = Q.iloc[:cut]
                            except ValueError:
                                pass

                    qsum = np.sum(Q.values)
                    ratios[i, i : i + len(Q)] = (Q.values / qsum) if qsum > 0 else 0.0

                col = TN_routed_M[sb_route].values.reshape(-1, 1)
                routed = np.multiply(col, ratios).sum(axis=0)
                TN_routed_M[sb_route] = routed[:-11]

            TN_routed_M[ro] = TN_routed_M[Q_frac_m_sq_ro.columns].sum(axis=1)

        TN_routed_M = TN_routed_M.loc[pd_nit_dates_m, :]

        # 7) Update TN records
        self.TN_M.loc[TN_routed_M.index, TN_routed_M.columns] = TN_routed_M
        TN_routed_Y = TN_routed_M.resample("YS").sum()
        self.TN_Y.loc[TN_routed_Y.index, TN_routed_Y.columns] = TN_routed_Y

        self.simulated_end_date_tracker = pd_nit_dates[-1]
        return TN_routed_M, TN_routed_Y

    def run_next_year_TN(self):
        if self.simulated_end_date_tracker == self.hydro_start_date:
            return self.run_TN(
                nit_start_date=self.simulated_end_date_tracker.strftime("%Y/%m/%d"),
                nit_end_date=(
                    self.simulated_end_date_tracker + pd.DateOffset(months=11)
                ).strftime("%Y/%m/%d"),
            )
        return self.run_TN(
            nit_start_date=(
                self.simulated_end_date_tracker + pd.DateOffset(months=1)
            ).strftime("%Y/%m/%d"),
            nit_end_date=(
                self.simulated_end_date_tracker + pd.DateOffset(months=12)
            ).strftime("%Y/%m/%d"),
        )

    @staticmethod
    def cal_Q_frac_m_sq(Q_frac_m, nitrogen_setting):
        out = {}
        for ro, df in Q_frac_m.items():
            df_copy = df.copy()
            for sb in df_copy.columns:
                df_copy[sb] = df_copy[sb] ** nitrogen_setting[sb]["Pars"]["sq_power"]
            out[ro] = df_copy
        return out

    @staticmethod
    def cal_nitrogen_daily(rno3, rnh4, npu, fert, Areas):
        """
        Returns a (t, k) daily matrix (time rows × area segments cols) in Mg/day.
        """
        rno3 = np.asarray(rno3, dtype=float).reshape((-1, 1))  # (t,1)
        rnh4 = np.asarray(rnh4, dtype=float).reshape((-1, 1))  # (t,1)
        npu = np.asarray(npu, dtype=float).reshape((-1, 1))  # (t,1)
        fert = np.asarray(fert, dtype=float).reshape((-1, 1))  # (t,1)

        # per-ha daily rate (t,1); clip negative loads
        rate_per_ha = np.maximum(0.0, rno3 + rnh4 + fert - npu)  # (t,1)

        # per-segment areas row (1,k) so (t,1) @ (1,k) -> (t,k)
        Areas_row = np.asarray(Areas, dtype=float).reshape((1, -1))  # (1,k)

        daily_N_load_Mg = 0.001 * (rate_per_ha @ Areas_row)  # kg/ha -> Mg
        return daily_N_load_Mg  # (t,k)

    # --- Static Helper Methods ---
    @staticmethod
    def cal_SX(DR, X, pd_nit_dates):
        """
        DR : scalar or 1D array-like of length k (per-segment delivery ratio)
        X  : (t,k) daily Mg/day
        Returns: monthly Series (Mg)
        """
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError(f"X must be (t,k), got {X.shape}")

        if X.shape[0] != len(pd_nit_dates):
            raise ValueError(
                f"time len mismatch: X.shape[0]={X.shape[0]} vs dates={len(pd_nit_dates)}"
            )

        df_daily = pd.DataFrame(X, index=pd_nit_dates)  # (t,k)

        DR_arr = np.asarray(DR)
        if DR_arr.ndim == 0:
            monthly = df_daily.sum(axis=1).resample("MS").sum() * float(DR_arr)
        else:
            DR_arr = DR_arr.ravel()
            if DR_arr.size != df_daily.shape[1]:
                raise ValueError(
                    f"DR length {DR_arr.size} != segments {df_daily.shape[1]}"
                )
            monthly = df_daily.mul(DR_arr, axis=1).sum(axis=1).resample("MS").sum()

        return monthly

    @staticmethod
    def calculate_NO3_rain(rno3, prec):
        """Calculates wet deposition of NO3 (kg N/ha) as a time series."""
        p = 10 * np.array(prec, dtype=float)  # cm -> mm
        return RAIN_DEPOSITION_FACTOR * float(rno3) * p

    @staticmethod
    def calculate_NH4_rain(rnh4, prec):
        """Calculates wet deposition of NH4 (kg N/ha) as a time series."""
        p = 10 * np.array(prec, dtype=float)  # cm -> mm
        return RAIN_DEPOSITION_FACTOR * float(rnh4) * p

    @staticmethod
    def calculate_n_uptake(biomass, coeff):
        """
        Calculates daily nitrogen uptake based on positive biomass increase.
        coeff can be plant_uptake or n_conc (your choice).
        Day 0 uses previous biomass = 0.
        """
        bm = np.array(biomass, dtype=float)
        delta = np.empty_like(bm)
        delta[0] = bm[0]
        delta[1:] = bm[1:] - bm[:-1]
        delta = np.maximum(delta, 0.0)
        return float(coeff) * delta

    @staticmethod
    def calculate_fertilizer(
        nup_series, nue, soil_supply=None, no3_rain=None, nh4_rain=None, fert_max=None
    ):
        """
        Calculates daily fertilizer needed to meet uptake demand:
            fert = max(0, nup - (soil_supply + no3_rain + nh4_rain)) / NUE
        """
        npu = np.array(nup_series, dtype=float)

        # Sum other supplies (defaults to 0 if None)
        other = 0.0
        if soil_supply is not None:
            other = other + np.array(soil_supply, dtype=float)
        if no3_rain is not None:
            other = other + np.array(no3_rain, dtype=float)
        if nh4_rain is not None:
            other = other + np.array(nh4_rain, dtype=float)

        nue_safe = float(np.clip(nue, 1e-6, 1.0))
        fert = np.maximum(0.0, npu - other) / nue_safe

        if fert_max is not None:
            fert = np.minimum(fert, float(fert_max))

        return fert
