"""Freight rate models, baselines, and out-of-fold outlier detection.

All models predict in log-rate space and return ``exp(...)`` (or
``distance * exp(...)``), guaranteeing strictly positive predictions and
aligning optimization with relative errors (MAPE / MAE).

Primary model: ``FreightGAMModel``
    log(rate / distance) = linear_time_trend
                         + market_index_effect(mi, distance)
                         + causal_regime_shock(daily_mi)
                         + quarter_end_ramp(days_to_qend, equipment)
                         + smooth_distance_spline(log_distance)
                         + monotone_weight_curve(weight)
                         + bounded_spatial_surface(pickup_coords, delivery_coords)
                         + empirical_bayes_lane_effect(pickup -> delivery)

Why this outperforms a pure GBDT on this dataset:
  1. Target is ``log(rate / distance)``, removing short-haul tree-binning error.
  2. Excludes ``quote_signal`` (target-leakage trap that becomes pure noise in
     validation).
  3. Explicitly models the repeating quarter-end surge (equipment-specific) and
     the causal ``market_index`` regime-step level, extrapolating cleanly into
     Nov–Dec.
  4. Separates the smooth spatial geography (which generalizes to the 8 unseen
     validation cities, including out-of-hull Laredo) from the persistent
     directed lane random effect (estimated via Empirical Bayes shrinkage for
     the 87.8% of validation loads on seen lanes, and zeroed cleanly for unseen
     lanes/cities).
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from . import config
from .data import daily_market_index, log_rpm_target, log_target
from .features import (
    CATEGORICAL,
    FEATURES,
    MI_JUMP_THRESHOLD,
    QE_WINDOW_DAYS,
    TREND_REFERENCE_DATE,
    build_features,
    days_since_reference,
    extract_causal_mi_shock,
    fit_weekly_mi_cycle,
    fourier_geo_basis,
    great_circle_miles,
    quarter_end_basis,
)

LGBM_PARAMS = dict(
    objective="l2",
    n_estimators=2000,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=config.RANDOM_STATE,
    n_jobs=config.N_JOBS,
    verbose=-1,
)

MONOTONE_INCREASING = {"weight", "market_index"}


def monotone_constraints(features: list[str]) -> list[int]:
    return [1 if f in MONOTONE_INCREASING else 0 for f in features]


class FreightGAMModel:
    """Semi-parametric GAM on ``log(rate / distance)`` with causal regime-step
    tracking, equipment-specific quarter-end surge, bounded Fourier geography,
    and Empirical Bayes directed lane shrinkage."""

    def __init__(
        self,
        *,
        use_trend: bool = True,
        use_qe: bool = True,
        use_mi_shock: bool = True,
        use_lane_eb: bool = True,
        use_market_index: bool = True,
        use_geo: bool = True,
        use_quote_signal: bool = False,
        use_lgbm_residual: bool = False,
        alpha: float = 10.0,
        n_dist_knots: int = 10,
        jump_thresh: float = MI_JUMP_THRESHOLD,
        qe_window_days: float = QE_WINDOW_DAYS,
        eb_iters: int = 4,
    ):
        self.use_trend = use_trend
        self.use_qe = use_qe
        self.use_mi_shock = use_mi_shock
        self.use_lane_eb = use_lane_eb
        self.use_market_index = use_market_index
        self.use_geo = use_geo
        self.use_quote_signal = use_quote_signal
        self.use_lgbm_residual = use_lgbm_residual
        self.alpha = alpha
        self.n_dist_knots = n_dist_knots
        self.jump_thresh = jump_thresh
        self.qe_window_days = qe_window_days
        self.eb_iters = eb_iters

        self.sp_d_: SplineTransformer | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.feature_names_: list[str] = []
        self.weekly_mi_coef_: np.ndarray = np.zeros(2, dtype=float)
        self.daily_mi_train_: pd.Series = pd.Series(dtype=float)
        self.train_end_date_: pd.Timestamp | None = None
        self.lane_effects_: pd.Series = pd.Series(dtype=float)
        self.eb_lambda_: float = 2.0
        self.sigma_eps_: float = 0.0
        self.sigma_lane_: float = 0.0
        self.lgb_res_: lgb.LGBMRegressor | None = None

    def _merge_daily_mi(self, df: pd.DataFrame, daily_mi: pd.Series | None) -> pd.Series:
        """Build a causal daily-mean ``market_index`` series covering training
        dates plus any prediction dates (never overwriting training dates)."""
        if daily_mi is not None and len(daily_mi):
            return daily_mi.sort_index()
        cur = df.groupby("date")["market_index"].mean()
        if len(self.daily_mi_train_) == 0:
            return cur.sort_index()
        extra = cur.loc[~cur.index.isin(self.daily_mi_train_.index)]
        return pd.concat([self.daily_mi_train_, extra]).sort_index()

    def _design(
        self,
        df: pd.DataFrame,
        mi_shock_map: pd.Series,
        *,
        fit: bool = False,
    ) -> tuple[np.ndarray, int, list[str]]:
        d_val = df["distance"].to_numpy(dtype=float)
        log_d = np.log(d_val)
        wt_val = df["weight"].to_numpy(dtype=float)
        mi_val = df["market_index"].to_numpy(dtype=float)
        eq_fb = (df["equipment"] == "Flatbed").to_numpy(dtype=float)[:, None]
        eq_rf = (df["equipment"] == "Reefer").to_numpy(dtype=float)[:, None]

        if fit:
            self.sp_d_ = SplineTransformer(
                n_knots=self.n_dist_knots, degree=3, include_bias=False, extrapolation="linear"
            ).fit(log_d[:, None])

        # ---- Unpenalized / lightly penalized core linear terms (no extrapolation shrinkage bias)
        core_parts: list[np.ndarray] = []
        core_names: list[str] = []

        if self.use_trend:
            t_yr = days_since_reference(df["date"]) / 365.0
            core_parts.append(t_yr[:, None])
            core_names.append("t_yr")

        if self.use_market_index:
            mi_c = mi_val - 1.0
            core_parts.append(
                np.column_stack([
                    mi_c,
                    mi_c * (log_d - np.log(800.0)),
                    mi_c * (1.0 / d_val - 1.0 / 800.0) * 500.0,
                ])
            )
            core_names.extend(["mi_c", "mi_x_logd", "mi_x_invd"])

        if self.use_mi_shock and self.use_market_index:
            mi_shock = df["date"].map(mi_shock_map).fillna(0.0).to_numpy(dtype=float)
            core_parts.append(mi_shock[:, None])
            core_names.append("mi_shock")

        core_parts.extend([eq_fb, eq_rf])
        core_names.extend(["eq_Flatbed", "eq_Reefer"])

        if self.use_qe:
            qe = quarter_end_basis(df["date"], self.qe_window_days)
            core_parts.extend([qe, eq_fb * qe, eq_rf * qe])
            for prefix in ("qe", "fb_qe", "rf_qe"):
                core_names.extend([f"{prefix}_u1", f"{prefix}_u2", f"{prefix}_u3"])

        # Smooth strictly-monotone weight basis: logistic centered at 30k lb + gentle linear
        wt_sig = 1.0 / (1.0 + np.exp(-(wt_val - 30_000.0) / 4_000.0))
        wt_lin = (wt_val - 30_000.0) / 10_000.0
        core_parts.append(np.column_stack([wt_sig, wt_lin]))
        core_names.extend(["wt_sigmoid", "wt_linear"])

        if self.use_quote_signal and "quote_signal" in df.columns:
            qs = (df["quote_signal"].to_numpy(dtype=float) - 2.05)[:, None]
            core_parts.append(qs)
            core_names.append("quote_signal")

        core = np.hstack(core_parts)
        n_core = core.shape[1]

        # ---- Regularized flexible spline & spatial basis
        flex_parts: list[np.ndarray] = []
        flex_names: list[str] = []

        sp_d = self.sp_d_.transform(log_d[:, None])
        flex_parts.append(sp_d)
        flex_names.extend([f"dist_spline_{i}" for i in range(sp_d.shape[1])])

        if self.use_geo:
            plat = df["pickup_lat"].to_numpy(dtype=float)
            plon = df["pickup_lon"].to_numpy(dtype=float)
            dlat = df["delivery_lat"].to_numpy(dtype=float)
            dlon = df["delivery_lon"].to_numpy(dtype=float)
            gp = fourier_geo_basis(plat, plon)
            gd = fourier_geo_basis(dlat, dlon)
            # Symmetric pickup+delivery spatial surface plus low-order directional terms
            geo = np.hstack([gp + gd, (gp - gd)[:, :4]])
            gc = great_circle_miles(plat, plon, dlat, dlon)
            circ = np.clip(d_val / np.maximum(gc, 1.0), 1.0, 3.0)
            geo_extra = np.column_stack([circ - 1.18, (circ - 1.18) ** 2])
            flex_parts.extend([geo, geo_extra])
            flex_names.extend([f"geo_{i}" for i in range(geo.shape[1])] + ["circ", "circ2"])

        flex = np.hstack(flex_parts)
        return np.hstack([core, flex]), n_core, core_names + flex_names

    def _solve_ridge(
        self,
        X: np.ndarray,
        n_core: int,
        y: np.ndarray,
        nonneg_idx: tuple[int, ...] = (),
    ) -> tuple[np.ndarray, float]:
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd = np.where(sd < 1e-12, 1.0, sd)
        Xs = (X - mu) / sd
        y_mean = float(y.mean())
        yc = y - y_mean
        pen = np.full(X.shape[1], self.alpha, dtype=float)
        pen[:n_core] = 1e-4  # avoid shrinkage bias on trend, regime shock, market_index, QE, weight

        active = np.ones(X.shape[1], dtype=bool)
        while True:
            idx = np.where(active)[0]
            Xa = Xs[:, idx]
            coef_a = np.linalg.solve(Xa.T @ Xa + np.diag(pen[idx]), Xa.T @ yc)
            coef_s = np.zeros(X.shape[1], dtype=float)
            coef_s[idx] = coef_a
            violated = [j for j in nonneg_idx if active[j] and coef_s[j] < 0.0]
            if not violated:
                break
            for j in violated:
                active[j] = False

        coef = coef_s / sd
        intercept = y_mean - float(mu @ coef)
        return coef, intercept

    def fit(self, df: pd.DataFrame, daily_mi: pd.Series | None = None) -> "FreightGAMModel":
        self.train_end_date_ = pd.Timestamp(df["date"].max())
        mi_series = self._merge_daily_mi(df, daily_mi)
        self.daily_mi_train_ = mi_series.loc[: self.train_end_date_].copy()
        self.weekly_mi_coef_ = fit_weekly_mi_cycle(self.daily_mi_train_)
        shock_tr = extract_causal_mi_shock(
            self.daily_mi_train_, self.weekly_mi_coef_, jump_thresh=self.jump_thresh
        )

        X, n_core, self.feature_names_ = self._design(df, shock_tr, fit=True)
        nonneg_idx = tuple(
            i for i, nm in enumerate(self.feature_names_) if nm in ("wt_sigmoid", "wt_linear")
        )
        y_rpm = log_rpm_target(df)
        lanes = df["pickup"].astype(str) + "->" + df["delivery"].astype(str)

        self.lane_effects_ = pd.Series(dtype=float)
        self.eb_lambda_ = 2.0
        self.sigma_eps_ = 0.0
        self.sigma_lane_ = 0.0

        if self.use_lane_eb:
            lane_eff = pd.Series(0.0, index=lanes.unique())
            for _ in range(self.eb_iters):
                y_adj = y_rpm - lanes.map(lane_eff).fillna(0.0).to_numpy(dtype=float)
                self.coef_, self.intercept_ = self._solve_ridge(X, n_core, y_adj, nonneg_idx)
                r = y_rpm - (X @ self.coef_ + self.intercept_)
                g = pd.Series(r).groupby(lanes.values)
                cnt = g.size()
                mn = g.mean()
                dof = max(len(r) - len(cnt), 1)
                within_ss = float(((r - lanes.map(mn).to_numpy(dtype=float)) ** 2).sum())
                sigma_eps2 = within_ss / dof
                var_lane = max(float(np.mean(mn**2 - sigma_eps2 / cnt)), 1e-8)
                self.sigma_eps_ = float(np.sqrt(sigma_eps2))
                self.sigma_lane_ = float(np.sqrt(var_lane))
                self.eb_lambda_ = float(sigma_eps2 / var_lane)
                lane_eff = (cnt / (cnt + self.eb_lambda_)) * mn
            self.lane_effects_ = lane_eff
            y_adj = y_rpm - lanes.map(self.lane_effects_).fillna(0.0).to_numpy(dtype=float)
            self.coef_, self.intercept_ = self._solve_ridge(X, n_core, y_adj, nonneg_idx)
        else:
            self.coef_, self.intercept_ = self._solve_ridge(X, n_core, y_rpm, nonneg_idx)
            r = y_rpm - (X @ self.coef_ + self.intercept_)
            self.sigma_eps_ = float(np.std(r))

        self.lgb_res_ = None
        if self.use_lgbm_residual:
            lane_term = (
                lanes.map(self.lane_effects_).fillna(0.0).to_numpy(dtype=float)
                if self.use_lane_eb
                else 0.0
            )
            r_left = y_rpm - (X @ self.coef_ + self.intercept_ + lane_term)
            Xf = build_features(df, FEATURES)
            self.lgb_res_ = lgb.LGBMRegressor(
                n_estimators=400,
                learning_rate=0.02,
                num_leaves=15,
                min_child_samples=50,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_lambda=10.0,
                random_state=config.RANDOM_STATE,
                n_jobs=config.N_JOBS,
                verbose=-1,
            ).fit(Xf, r_left, categorical_feature=CATEGORICAL)

        return self

    def predict(self, df: pd.DataFrame, daily_mi: pd.Series | None = None) -> np.ndarray:
        mi_series = self._merge_daily_mi(df, daily_mi)
        shock = extract_causal_mi_shock(
            mi_series, self.weekly_mi_coef_, jump_thresh=self.jump_thresh
        )
        X, _, _ = self._design(df, shock, fit=False)
        pred_rpm = X @ self.coef_ + self.intercept_
        if self.use_lane_eb and len(self.lane_effects_):
            lanes = df["pickup"].astype(str) + "->" + df["delivery"].astype(str)
            pred_rpm = pred_rpm + lanes.map(self.lane_effects_).fillna(0.0).to_numpy(dtype=float)
        if self.lgb_res_ is not None:
            pred_rpm = pred_rpm + self.lgb_res_.predict(build_features(df, FEATURES))
        return np.exp(pred_rpm) * df["distance"].to_numpy(dtype=float)

    def coef_map(self) -> dict[str, float]:
        return dict(zip(self.feature_names_, map(float, self.coef_)))

    @property
    def slope(self) -> float:
        cm = self.coef_map()
        return cm.get("t_yr", 0.0) / 365.0

    @property
    def annual_trend_pct(self) -> float:
        cm = self.coef_map()
        return 100.0 * (np.exp(cm.get("t_yr", 0.0)) - 1.0)

    def qe_peak_pct(self) -> dict[str, float]:
        """Estimated quarter-end peak surge (%) on the last day of a quarter
        (u = 1) for each equipment type."""
        if not self.use_qe:
            return {eq: 0.0 for eq in config.EQUIPMENT_TYPES}
        cm = self.coef_map()
        dv = cm["qe_u1"] + cm["qe_u2"] + cm["qe_u3"]
        fb = dv + cm["fb_qe_u1"] + cm["fb_qe_u2"] + cm["fb_qe_u3"]
        rf = dv + cm["rf_qe_u1"] + cm["rf_qe_u2"] + cm["rf_qe_u3"]
        return {
            "Dry Van": round(float(100.0 * (np.exp(dv) - 1.0)), 3),
            "Flatbed": round(float(100.0 * (np.exp(fb) - 1.0)), 3),
            "Reefer": round(float(100.0 * (np.exp(rf) - 1.0)), 3),
        }

    def detected_regime_jumps(self, daily_mi: pd.Series | None = None) -> dict[str, float]:
        mi_series = daily_mi.sort_index() if daily_mi is not None else self.daily_mi_train_
        shock = extract_causal_mi_shock(
            mi_series, self.weekly_mi_coef_, jump_thresh=self.jump_thresh
        )
        jumps = shock.diff().loc[lambda s: s.abs() > 1e-6]
        return {d.strftime("%Y-%m-%d"): round(float(v), 4) for d, v in jumps.items()}


class LGBMRateModel:
    """Trend + LightGBM benchmark model: ``log(rate) = slope * days + GBM(features)``
    (or ``log(rate / distance)`` when ``target_mode='log_rpm'``). Kept for direct
    benchmarking against ``FreightGAMModel``."""

    def __init__(
        self,
        features: list[str] | None = None,
        trend: bool = True,
        backfit_iters: int = 3,
        target_mode: str = "log_rate",
        use_mi_shock: bool = False,
        **params,
    ):
        self.features = list(features or FEATURES)
        self.trend = trend
        self.backfit_iters = backfit_iters
        self.target_mode = target_mode
        self.use_mi_shock = use_mi_shock
        if self.use_mi_shock and "mi_shock" not in self.features:
            self.features.append("mi_shock")
        self.params = {
            **LGBM_PARAMS,
            "monotone_constraints": monotone_constraints(self.features),
            **params,
        }
        self.model: lgb.LGBMRegressor | None = None
        self.slope = 0.0
        self.intercept = 0.0
        self.weekly_mi_coef_: np.ndarray = np.zeros(2, dtype=float)
        self.daily_mi_train_: pd.Series = pd.Series(dtype=float)

    def _fit_gbm(self, x, y, n_estimators=None):
        params = dict(self.params)
        if n_estimators:
            params["n_estimators"] = n_estimators
        m = lgb.LGBMRegressor(**params)
        m.fit(x, y, categorical_feature=[c for c in CATEGORICAL if c in self.features])
        return m

    def _prepare_df(self, df: pd.DataFrame, daily_mi: pd.Series | None, fit: bool) -> pd.DataFrame:
        if not self.use_mi_shock:
            return df
        out = df.copy()
        if fit:
            mi_series = daily_mi.sort_index() if daily_mi is not None else df.groupby("date")["market_index"].mean()
            self.daily_mi_train_ = mi_series.loc[: df["date"].max()].copy()
            self.weekly_mi_coef_ = fit_weekly_mi_cycle(self.daily_mi_train_)
            shock = extract_causal_mi_shock(self.daily_mi_train_, self.weekly_mi_coef_)
        else:
            if daily_mi is not None:
                mi_series = daily_mi.sort_index()
            else:
                cur = df.groupby("date")["market_index"].mean()
                extra = cur.loc[~cur.index.isin(self.daily_mi_train_.index)]
                mi_series = pd.concat([self.daily_mi_train_, extra]).sort_index()
            shock = extract_causal_mi_shock(mi_series, self.weekly_mi_coef_)
        out["mi_shock"] = out["date"].map(shock).fillna(0.0)
        return out

    def fit(self, df: pd.DataFrame, daily_mi: pd.Series | None = None) -> "LGBMRateModel":
        work = self._prepare_df(df, daily_mi, fit=True)
        x = build_features(work, self.features)
        y = log_rpm_target(work) if self.target_mode == "log_rpm" else log_target(work)
        t = days_since_reference(work["date"])
        self.slope, self.intercept = 0.0, 0.0
        if self.trend:
            lin = LinearBaseline(features=[f for f in self.features if f in FEATURES]).fit(work)
            base_pred = np.log(lin.predict(work))
            if self.target_mode == "log_rpm":
                base_pred = base_pred - np.log(work["distance"].to_numpy(dtype=float))
            self.slope, self.intercept = np.polyfit(t, y - base_pred, 1)
            for _ in range(self.backfit_iters):
                g = self._fit_gbm(x, y - self.slope * t, n_estimators=400)
                self.slope, self.intercept = np.polyfit(t, y - g.predict(x), 1)
        self.model = self._fit_gbm(x, y - self.slope * t)
        return self

    def predict(self, df: pd.DataFrame, daily_mi: pd.Series | None = None) -> np.ndarray:
        work = self._prepare_df(df, daily_mi, fit=False)
        x = build_features(work, self.features)
        log_pred = self.model.predict(x) + self.slope * days_since_reference(work["date"])
        if self.target_mode == "log_rpm":
            return np.exp(log_pred) * work["distance"].to_numpy(dtype=float)
        return np.exp(log_pred)

    @property
    def annual_trend_pct(self) -> float:
        return 100.0 * (np.exp(self.slope * 365.0) - 1.0)

    def feature_importance(self) -> pd.Series:
        imp = self.model.booster_.feature_importance(importance_type="gain")
        return pd.Series(imp, index=self.features).sort_values(ascending=False)


class RatePerMileBaseline:
    """Median rate per mile by equipment and distance band, times distance.
    What a dispatcher with a rate sheet would do."""

    BINS = [0, 250, 500, 750, 1000, 1500, 2000, 2500, np.inf]

    def fit(self, df: pd.DataFrame, daily_mi: pd.Series | None = None) -> "RatePerMileBaseline":
        rpm = df[config.TARGET] / df["distance"]
        band = pd.cut(df["distance"], self.BINS)
        self.table = rpm.groupby([df["equipment"], band], observed=True).median()
        self.fallback = rpm.median()
        return self

    def predict(self, df: pd.DataFrame, daily_mi: pd.Series | None = None) -> np.ndarray:
        band = pd.cut(df["distance"], self.BINS)
        keys = pd.MultiIndex.from_arrays([df["equipment"], band])
        rpm = self.table.reindex(keys).fillna(self.fallback).to_numpy()
        return rpm * df["distance"].to_numpy()


class LinearBaseline:
    """Ridge regression on log(rate) with the base features (no quote_signal)."""

    def __init__(self, features: list[str] | None = None):
        self.features = list(features or FEATURES)

    def fit(self, df: pd.DataFrame, daily_mi: pd.Series | None = None) -> "LinearBaseline":
        x = build_features(df, self.features)
        cat = [c for c in CATEGORICAL if c in self.features]
        numeric = [c for c in self.features if c not in cat]
        transformers = [("num", StandardScaler(), numeric)]
        if cat:
            transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat))
        self.pipe = make_pipeline(ColumnTransformer(transformers), Ridge(alpha=1.0))
        self.pipe.fit(x, log_target(df))
        return self

    def predict(self, df: pd.DataFrame, daily_mi: pd.Series | None = None) -> np.ndarray:
        return np.exp(self.pipe.predict(build_features(df, self.features)))


def flag_outliers(df: pd.DataFrame, factor: float = config.OUTLIER_FACTOR, n_splits: int = 5) -> np.ndarray:
    """Boolean mask of corrupted label outliers.

    Uses 5-fold out-of-fold LightGBM on ``log(rate / distance)`` with clean
    features (excluding ``quote_signal``), so outliers cannot hide by being
    memorized and detection never touches the leaky column. Uses only ``df``
    itself, so inside a time split it never looks at the validation fold.
    """
    x = build_features(df, FEATURES)
    y = log_rpm_target(df)
    oof = np.empty(len(df))
    params = {**LGBM_PARAMS, "n_estimators": 500, "learning_rate": 0.05}
    for tr, te in KFold(n_splits, shuffle=True, random_state=config.RANDOM_STATE).split(x):
        m = lgb.LGBMRegressor(**params).fit(x.iloc[tr], y[tr], categorical_feature=CATEGORICAL)
        oof[te] = m.predict(x.iloc[te])
    return np.abs(y - oof) > np.log(factor)
