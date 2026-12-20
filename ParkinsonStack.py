#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Predicting the "true OFF" score in Parkinson's disease  (bobathon-esilv, metric: RMSE)
======================================================================================

The idea in two sentences
-------------------------
A "one row = one visit" model (my first HistGradientBoosting) gets stuck around 7.4 RMSE.
I start from the fact that every patient has 4 to 12 visits, in the test set too, and that the true
OFF score follows an almost straight line over age: the on/off measures of all the visits are noisy
witnesses of the same line, so I pool them.

What I found in the data (numbers measured on the training set)
---------------------------------------------------------------
* One straight line per patient recovers the true target to within 1.33 RMSE (a parabola: 0.34).
  So there are only two unknowns per patient: the level and the slope.
* on and off are very noisy. Even when the true target is known, about 8 of error remains on off
  and about 6.7 on on, and the noise grows with the score (around 27% of the score for off).
* Within one visit, the noise on on and on off is almost the same (correlation of the residuals: 0.84).
  Having both measures therefore does not bring twice as much information.
* Each rater (rater_id) has their own bias on off, from about -10 to +2 points.
* `on` and `ledd` show up from a certain moment on (a single change of state per patient) and their
  presence depends on severity: `on` is present in 1% of the visits when the target is < 20 and in
  98% when it is > 60. Missing values are therefore information in themselves.
* `ledd` says nothing more than the disease duration: for the same duration, the target has no effect on it.
* The residuals are Gaussian and independent from one visit to the next: no outliers to remove,
  and no hidden structure found (neighbours, time gaps, Index...).

A rule I set myself: patient_id is NEVER a feature of the model (neither encoded nor target-encoded).
The test set contains other patients, so an identifier cannot teach anything useful. I only use it
to group: (1) the validation (a patient is never on both sides), (2) the trajectory features.

The steps of the model
----------------------
  A. Measurement model: (on, off, delays since intake, rater, dose) -> target, then a "de-attenuation"
     to get an unbiased estimate u of the target at each visit.
  B. Prior model: (age, disease duration, sex, gene, cohort) -> target, without any on/off measure.
  C. Context models: features of the visit + patient aggregates -> target (raw and square-root scale).
  D. Rater biases, estimated out-of-fold and then removed from on and off.
  E. Smoothing along age, patient by patient (line, parabola, kernel, local regression, neighbours).
  F. Bayesian line per patient (level + slope, noise that grows with the score, prior from B).
  G. Final stacking: 2 HistGradientBoosting + Ridge (+ XGBoost if installed), blended with
     positive coefficients learned on the out-of-fold predictions.
Everything lives in one single scikit-learn estimator (class ParkinsonStack): the features are rebuilt
inside fit/predict, so a cross-validation, Skore's included, cannot leak.

What makes it original compared with a standard GBM
---------------------------------------------------
1. Trajectory features: every visit "sees" the other visits of the same patient (no target involved).
2. De-attenuation: a measurement model shrinks towards the mean (slope of about 0.77 of the prediction
   on the true target); I correct it before smoothing, otherwise the fitted lines are all flattened.
3. Hierarchical Bayesian line per patient with heteroscedastic noise (variance growing with the
   score): this matches the shape of the noise I observed.
4. Rater bias estimated out-of-fold and removed before smoothing (50 raters, ~500 rows each).
5. Pattern of missing values (treatment start, rate of OFF exams...) used as a signal.

Measured results (RMSE, patient-level validations)
--------------------------------------------------
  HGB on the features of a single visit ................................... 7.4  (out-of-fold, 5 groups)
  + patient aggregates (means/spreads of on, off, ledd) ..................... 4.8
  + smoothing along age ..................................................... ~4.5
  + rater bias, de-attenuated measure, Bayesian line ........................ 3.77
  Final model: out-of-fold 3.81; 20% of patients never seen: 3.56 (1116 patients)

Ideas tried and dropped (no measurable gain)
--------------------------------------------
* Square-root target as the only change: same RMSE on the raw scale (I keep it in the stack
  for diversity, not for the score).
* Calibrating the measures on a log1p scale: the noise explodes near zero.
* Pharmacokinetic curve (absorption + elimination, Bateman-like): it describes the measure/target
  ratio well as a function of the delay since intake (standard deviation 0.248 -> 0.189) but the model
  gains nothing from it (4.800 -> 4.790 at level 1): the trees already find that shape.
* Bayesian line used alone: 5.2; with weights in 1/score^2: 6.1 (biased downwards).
* A second smoothing pass on the predictions: only +0.03, not kept to keep the code readable.
Limit: the noise specific to each visit is random (nothing predicts it), which bounds the RMSE that
can be reached; my tests put that floor around 3.3-3.5.

Usage (lab conventions)
-----------------------
    python Becker_Collet-Tavares_Kamga-Kaya_Selvarajan.py --skore-test          # 10 seconds: checks the Skore Hub connection
    REPORT_KEY=10_stack python Becker_Collet-Tavares_Kamga-Kaya_Selvarajan.py   # holdout -> Skore report -> final model -> CSV
Outputs: submissions/<REPORT_KEY>.csv (columns Index,target) and an EstimatorReport on the hub,
whose URL is printed at the end (to paste in the description of the Kaggle submission).
Environment variables: REPORT_KEY, DATA_DIR, RUN_SKORE (0/1), RUN_VALIDATION (0/1),
SKORE_CV_REPORT (1 = also add a cross-validation report), SKORE_CV_SPLITS, SKORE_LOGIN_TIMEOUT,
SKORE_HUB_WORKSPACE (if the workspace cannot be read from .skore).
"""
import io
import os
import re
import sys
import json
import time
import logging
import warnings
import traceback
from contextlib import redirect_stdout, redirect_stderr

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:  # XGBoost is a bonus: the script runs fine without it
    from xgboost import XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------------------------
# 1) Settings
# ----------------------------------------------------------------------------------------------
SEED = 42
RUN_VALIDATION = os.environ.get("RUN_VALIDATION", "1") == "1"    # dress rehearsal on 20% of the patients
RUN_SKORE = os.environ.get("RUN_SKORE", "1") == "1"
PROJECT_NAME = "bobathon-esilv"
REPORT_KEY = os.environ.get("REPORT_KEY", "10_stack")            # Skore report key = CSV name (lab rule)
SUBMISSIONS_DIR = "submissions"
SUBMISSION_FILE = os.path.join(SUBMISSIONS_DIR, f"{REPORT_KEY}.csv")
SKORE_CV_REPORT = os.environ.get("SKORE_CV_REPORT", "0") == "1"  # 3 more trainings: off by default
SKORE_LOGIN_TIMEOUT = int(os.environ.get("SKORE_LOGIN_TIMEOUT", "180"))

# Prior of the Bayesian line: standard deviation of the level (points) and of the slope (points per year)
# around the prior model. I took them from the grid I tested (tau_a 10..30, tau_b 1..2): the pair
# (14; 1.0) gave the best RMSE.
EB_TAU_A, EB_TAU_B = 14.0, 1.0

HGB_PARAMS = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=24, min_samples_leaf=50, l2_regularization=2.0)
HGB_PARAMS_B = dict(max_iter=400, learning_rate=0.05, max_leaf_nodes=16, min_samples_leaf=60, l2_regularization=4.0)

# The measurement model ONLY looks at what is measured at the visit: no age, no disease duration.
MEAS_COLS = ["on", "off", "time_since_intake_on", "time_since_intake_off", "rater", "has_on", "has_off",
             "off_minus_on", "on_over_off", "ledd"]
# The prior, on the contrary, looks at no on/off measure.
PRIOR_COLS = ["age", "dur", "age_at_diagnosis", "sexM", "cohortB", "gene"]


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ----------------------------------------------------------------------------------------------
# 2) Base features: the visit + a summary of the patient (no target in there)
#    The DataFrame must be SORTED by (patient, age): all my per-patient computations rely on it.
# ----------------------------------------------------------------------------------------------
def make_base(A: pd.DataFrame) -> pd.DataFrame:
    F = pd.DataFrame(index=A.index)
    F["sexM"] = A["sexM"].astype(float)
    F["cohortB"] = (A["cohort"] == "B").astype(int)
    F["gene"] = A["gene"].map({"No Mutation": 0, "LRRK2+": 1, "GBA+": 2, "OTHER+": 3}).fillna(-1)
    # "R36" -> 36. It is only a label number: the trees use it to isolate each rater
    F["rater"] = pd.to_numeric(A["rater_id"].astype(str).str.extract(r"(\d+)")[0], errors="coerce").fillna(-1)
    for c in ["age", "age_at_diagnosis", "ledd", "time_since_intake_on", "time_since_intake_off", "on", "off"]:
        F[c] = A[c].astype(float)

    # Clinical side
    F["dur"] = A["age"] - A["age_at_diagnosis"]                       # years since diagnosis
    F["off_minus_on"] = A["off"] - A["on"]                            # size of the response to the drug
    F["on_over_off"] = A["on"] / (A["off"] + 1.0)                     # 1 - this ratio = % improvement ON vs OFF
    F["ledd_per_dur"] = A["ledd"] / F["dur"].clip(lower=0.5)          # dose relative to how long the disease has lasted
    F["has_on"] = A["on"].notna().astype(int)
    F["has_off"] = A["off"].notna().astype(int)

    # Patient summary: this is what takes the RMSE from 7.4 down to 4.8
    g = A.groupby("patient_id", sort=False)
    F["n_vis"] = g["age"].transform("size")
    F["vis_idx"] = g.cumcount()
    F["t_first"] = A["age"] - g["age"].transform("min")               # time elapsed since the 1st visit
    F["t_last"] = g["age"].transform("max") - A["age"]                # time left until the last one
    for c in ["on", "off", "ledd"]:
        F[f"pm_{c}"] = g[c].transform("mean")
        F[f"ps_{c}"] = g[c].transform("std")
    F["pm_ratio"] = F["pm_on"] / (F["pm_off"] + 1.0)
    return pd.concat([F, missingness_features(A)], axis=1)


def missingness_features(A: pd.DataFrame) -> pd.DataFrame:
    """What the pattern of missing values reveals.

    `on` only appears from the start of the treatment (a single change of state per patient) and its presence
    depends on severity; OFF exams, on the other hand, are skipped more and more often as the disease progresses.
    So for each visit I describe where it sits relative to the start and the end of each signal.
    On the level-1 model this takes the RMSE from 4.80 to 4.65; on the final model the gain is small
    (3.577 -> 3.564 on the holdout), but it costs nothing.
    """
    G = pd.DataFrame(index=A.index)
    pid = A["patient_id"]
    hon, hoff, hl = A["on"].notna(), A["off"].notna(), A["ledd"].notna()
    n = A.groupby("patient_id", sort=False)["age"].transform("size")
    for nm, h in [("on", hon), ("off", hoff), ("ledd", hl)]:
        G[f"n_{nm}"] = h.groupby(pid).transform("sum")
        G[f"f_{nm}"] = G[f"n_{nm}"] / n
        a_first = A["age"].where(h).groupby(pid).transform("min")
        a_last = A["age"].where(h).groupby(pid).transform("max")
        G[f"since_first_{nm}"] = A["age"] - a_first        # negative = before the signal starts, NaN = never present
        G[f"until_last_{nm}"] = a_last - A["age"]
        G[f"dur_first_{nm}"] = a_first - A["age_at_diagnosis"]
        G[f"{nm}_prev_has"] = h.groupby(pid).shift(1).astype(float)
        G[f"{nm}_next_has"] = h.groupby(pid).shift(-1).astype(float)
    idx = A.groupby("patient_id", sort=False).cumcount()
    G["vis_since_on_start"] = idx - idx.where(hon).groupby(pid).transform("min")
    after = G["since_first_on"] >= 0
    G["off_rate_after_on"] = (hoff & after).groupby(pid).transform("sum") / after.groupby(pid).transform("sum").clip(lower=1)
    G["off_rate_before_on"] = (hoff & ~after).groupby(pid).transform("sum") / (~after).groupby(pid).transform("sum").clip(lower=1)
    G["has_ledd"] = hl.astype(int)
    G["tsi_on_has"] = A["time_since_intake_on"].notna().astype(int)
    G["tsi_off_has"] = A["time_since_intake_off"].notna().astype(int)
    return G


# ----------------------------------------------------------------------------------------------
# 3) Smoothing along age, patient by patient
# ----------------------------------------------------------------------------------------------
def smooth_signal(A, v, prefix, bw_k=1.5, bw_l=2.5):
    """Smooths a signal v (NaNs are ignored) along age, separately for each patient.

    I output nine versions of the same signal because I do not know in advance which one will work best for a
    given patient (4 visits or 12, straight or curved trend): line, parabola, kernel average with and without
    the visit itself, local regression, slope, and the values of the previous/next visit.
    bw_k, bw_l: widths (in years) of the Gaussian kernel and of the local regression.
    """
    n_all = len(A)
    pid = A["patient_id"].values
    age = A["age"].values.astype(float)
    v = np.asarray(v, float)
    w = (~np.isnan(v)).astype(float)
    vv = np.nan_to_num(v)
    names = ["poly1", "poly2", "kern", "kern_loo", "loclin", "pmean", "slope", "prev", "next"]
    out = np.full((n_all, len(names)), np.nan)
    starts = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1, n_all]      # start of each patient
    for s, e in zip(starts[:-1], starts[1:]):
        ww = w[s:e]
        if ww.sum() <= 0:
            continue
        a = age[s:e]; x = vv[s:e]; n = e - s; a0 = a - a.mean(); ok = ww > 0
        # weighted line (the 1e-6 avoids a singular matrix when there is a single value)
        X1 = np.c_[np.ones(n), a0]; W1 = X1.T * ww
        c1 = np.linalg.solve(W1 @ X1 + 1e-6 * np.eye(2), W1 @ x); f1 = X1 @ c1
        # parabola: only with at least 4 points, and slightly restrained on the curvature (the 1.0)
        if ok.sum() >= 4:
            X2 = np.c_[np.ones(n), a0, a0 ** 2]; W2 = X2.T * ww
            f2 = X2 @ np.linalg.solve(W2 @ X2 + np.diag([1e-6, 1e-6, 1.0]), W2 @ x)
        else:
            f2 = f1
        # Gaussian-kernel average, with the visit itself and then without it (leave-one-out)
        K = np.exp(-0.5 * ((a[:, None] - a[None, :]) / bw_k) ** 2) * ww[None, :]
        kern = (K @ x) / np.maximum(K.sum(1), 1e-9)
        K2 = K.copy(); np.fill_diagonal(K2, 0); ks = K2.sum(1)
        loo = np.where(ks > 1e-9, (K2 @ x) / np.maximum(ks, 1e-9), np.nan)
        # local regression (a line around each visit)
        ll = np.empty(n)
        for i in range(n):
            kk = np.exp(-0.5 * ((a - a[i]) / bw_l) ** 2) * ww
            Xl = np.c_[np.ones(n), a - a[i]]; Wl = Xl.T * kk
            ll[i] = np.linalg.solve(Wl @ Xl + 1e-2 * np.eye(2), Wl @ x)[0]
        # last / next value that was really observed
        idx = np.flatnonzero(ok)
        prev = np.full(n, np.nan); nxt = np.full(n, np.nan)
        for i in range(n):
            pi = idx[idx < i]; ni = idx[idx > i]
            if len(pi): prev[i] = x[pi[-1]]
            if len(ni): nxt[i] = x[ni[0]]
        out[s:e, 0] = f1; out[s:e, 1] = f2; out[s:e, 2] = kern; out[s:e, 3] = loo; out[s:e, 4] = ll
        out[s:e, 5] = (ww * x).sum() / ww.sum(); out[s:e, 6] = c1[1]; out[s:e, 7] = prev; out[s:e, 8] = nxt
    return pd.DataFrame(out, columns=[f"{prefix}_{c}" for c in names], index=A.index)


# ----------------------------------------------------------------------------------------------
# 4) Bayesian line per patient
# ----------------------------------------------------------------------------------------------
def empirical_bayes_line(A, u, prior, s_fun, tau_a, tau_b, n_iter=3):
    """For each patient, I look for the line  target(age) = prior + delta + gamma * (age - mean age).

    r_i = u_i - prior_i equals delta + gamma*(age_i - mean age) + noise_i, with a noise whose standard
    deviation s(target) grows with the score (that is what I measure in the data). delta and gamma have a
    Gaussian prior (standard deviations tau_a and tau_b): with 4 visits I do not let the slope run away.
    The posterior mean is a weighted ridge regression; I also return its uncertainty.
    s depends on the target, which is unknown: I replace it with the current estimate, over n_iter rounds.
    """
    n_all = len(A)
    pid = A["patient_id"].values; age = A["age"].values.astype(float)
    u = np.asarray(u, float); prior = np.asarray(prior, float)
    out = np.full((n_all, 5), np.nan)
    starts = np.r_[0, np.flatnonzero(pid[1:] != pid[:-1]) + 1, n_all]
    Pm = np.diag([1 / tau_a ** 2, 1 / tau_b ** 2])
    for s, e in zip(starts[:-1], starts[1:]):
        a = age[s:e]; ok = ~np.isnan(u[s:e]); a0 = a - a.mean()
        r = np.nan_to_num(u[s:e] - prior[s:e]); X = np.c_[np.ones(e - s), a0]
        est = np.clip(prior[s:e], 3, None)
        for _ in range(n_iter):
            w = np.where(ok, 1.0 / s_fun(est) ** 2, 0.0)
            M = (X.T * w) @ X + Pm
            beta = np.linalg.solve(M, (X.T * w) @ r)
            fit = prior[s:e] + X @ beta
            est = np.clip(fit, 3, None)
        cov = np.linalg.inv(M)
        out[s:e, 0] = fit
        out[s:e, 1] = np.sqrt(np.einsum("ij,jk,ik->i", X, cov, X))
        out[s:e, 2] = beta[0]; out[s:e, 3] = beta[1]; out[s:e, 4] = w.sum()
    return pd.DataFrame(out, columns=[f"eb_{c}" for c in ["fit", "psd", "delta", "gamma", "wsum"]], index=A.index)


# ----------------------------------------------------------------------------------------------
# 5) Small stacking tools
# ----------------------------------------------------------------------------------------------
def fit_oof(make_model, F, target, folds, target_fwd=None):
    """Trains one model per fold, returns the out-of-fold predictions and the models.
    The models are used later to predict new patients (average over the folds)."""
    fwd = target_fwd or (lambda v: v)
    oof = np.zeros(len(F)); models = []
    T = fwd(np.asarray(target, float))
    for tr, va in folds:
        m = make_model().fit(F.iloc[tr], T[tr])
        oof[va] = m.predict(F.iloc[va]); models.append(m)
    return oof, models


def predict_avg(models, F):
    return np.mean([m.predict(F) for m in models], axis=0)


def hgb(params, seed=0):
    return lambda: HistGradientBoostingRegressor(**params, random_state=seed)


# ----------------------------------------------------------------------------------------------
# 6) The full model (a scikit-learn estimator, so it can be used as is with Skore)
# ----------------------------------------------------------------------------------------------
class ParkinsonStack(RegressorMixin, BaseEstimator):
    """Takes the raw table (patient_id, cohort, sexM, gene, age_at_diagnosis, age, ledd, time_since_intake_on/off,
    rater_id, on, off) and returns the predicted true OFF. patient_id is only used to group the visits.

    Parameters: n_splits (groups of patients for the out-of-fold predictions), eb_tau_a / eb_tau_b (prior of the
    Bayesian line), use_xgb (adds XGBoost to the stack if it is installed), verbose.
    """

    def __init__(self, n_splits=5, eb_tau_a=EB_TAU_A, eb_tau_b=EB_TAU_B, use_xgb=True, verbose=True):
        self.n_splits = n_splits
        self.eb_tau_a = eb_tau_a
        self.eb_tau_b = eb_tau_b
        self.use_xgb = use_xgb
        self.verbose = verbose

    def _log(self, *a):
        if self.verbose:
            log(*a)

    @staticmethod
    def _sorted(X):
        """Sorts by (patient, age) and keeps the original order so it can be restored at the output."""
        X = pd.DataFrame(X).reset_index(drop=True)
        if "patient_id" not in X.columns:
            raise ValueError("X must contain 'patient_id' (only used as a grouping key).")
        codes = pd.factorize(X["patient_id"])[0]
        order = np.lexsort((X["age"].values, codes))
        return X.iloc[order].reset_index(drop=True), order

    def _adjusted_obs(self, A, rater_off_bias, rater_on_ratio):
        """off minus the bias of its rater; on divided by the coefficient of its rater (relative to the mean)."""
        r = A["rater_id"].values
        off_adj = A["off"].values - pd.Series(r).map(rater_off_bias).values
        scale = pd.Series(r).map(rater_on_ratio).values / self._on_ratio_mean
        on_adj = A["on"].values / scale
        return off_adj.astype(float), on_adj.astype(float)

    def _rater_stats(self, A, t, idx):
        """Bias of each rater, estimated on rows idx: mean gap of off to k*target, and mean on/target ratio."""
        d = pd.DataFrame({"r": A["rater_id"].values[idx], "off": A["off"].values[idx],
                          "on": A["on"].values[idx], "t": t[idx]})
        d["de"] = d["off"] - self._k_off * d["t"]
        d["qn"] = d["on"] / d["t"].clip(lower=5)
        return d.groupby("r")["de"].mean(), d.groupby("r")["qn"].mean()

    def _design(self, A, F, sig):
        """Assembles the final matrix. In fit, `sig` holds out-of-fold predictions; in predict, the average over the folds."""
        u = (sig["p0"] - self.alpha_) / self.R_
        E = empirical_bayes_line(A, u, sig["prior"], lambda t: np.interp(t, self.sx_, self.ss_),
                                 self.eb_tau_a, self.eb_tau_b)
        blocks = [F, E]
        for name, v in [("r", sig["p_raw"]), ("q", sig["p_sqrt"]), ("on", A["on"].values), ("off", A["off"].values),
                        ("u", u), ("aoff", sig["adj_off"]), ("aon", sig["adj_on"])]:
            blocks.append(smooth_signal(A, v, name))
        X = pd.concat(blocks, axis=1)
        for k, v in [("p_raw", sig["p_raw"]), ("p_sqrt", sig["p_sqrt"]), ("u", u), ("prior", sig["prior"]),
                     ("adj_off", sig["adj_off"]), ("adj_on", sig["adj_on"])]:
            X[k] = v
        return X

    def _base_models(self):
        """The models of the final stack: (factory, target transform, inverse transform)."""
        ms = {"hgb_a": (hgb(HGB_PARAMS, 0), None, None),
              # same family but on the square root of the target: gains nothing alone, adds diversity to the blend
              "hgb_sqrt": (hgb(HGB_PARAMS_B, 1), np.sqrt, np.square),
              # a Ridge: the blend gives it ~40% of the weight, a sign that the relationship is largely linear
              "ridge": (lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=30.0)),
                        None, None)}
        if self.use_xgb and HAS_XGB:
            ms["xgb"] = (lambda: XGBRegressor(n_estimators=700, learning_rate=0.03, max_depth=4, subsample=0.8,
                                              colsample_bytree=0.6, min_child_weight=20, reg_lambda=5.0,
                                              tree_method="hist", random_state=SEED, n_jobs=-1, verbosity=0),
                         None, None)
        return ms

    def fit(self, X, y):
        A, order = self._sorted(X)
        t = np.asarray(y, float)[order]
        n = len(A)
        F = make_base(A)
        groups = A["patient_id"].values
        # every split is BY PATIENT, otherwise the out-of-fold predictions would be too optimistic
        folds = list(GroupKFold(n_splits=self.n_splits).split(F, groups=groups))
        self._log(f"fit: {n} rows, {len(np.unique(groups))} patients, {self.n_splits} groups "
                  f"(XGBoost: {'yes' if (self.use_xgb and HAS_XGB) else 'no'})")

        # Steps A to C: four level-1 models. They only depend on F, so I can think of them as running in
        # parallel: none of them uses the output of another one.
        p0, self.m_meas_ = fit_oof(hgb(HGB_PARAMS), F[MEAS_COLS], t, folds)
        prior, self.m_prior_ = fit_oof(hgb(HGB_PARAMS), F[PRIOR_COLS], t, folds)
        p_raw, self.m_raw_ = fit_oof(hgb(HGB_PARAMS), F, t, folds)
        p_sqrt, self.m_sqrt_ = fit_oof(hgb(HGB_PARAMS), F, t, folds, np.sqrt)
        self._log(f"  level 1 (out-of-fold RMSE): measurement={rmse(p0, t):.3f}  prior={rmse(prior, t):.3f}  "
                  f"context={rmse(p_raw, t):.3f}")

        # De-attenuation. A prediction that looks at a single visit is too "shy": p0 = alpha + R*target with
        # R < 1 (about 0.77). If I smooth p0 as it is, the lines come out flattened. So I rescale: u = (p0 - alpha)/R.
        self.R_, self.alpha_ = np.polyfit(t, p0, 1)
        u = (p0 - self.alpha_) / self.R_
        # Noise profile of u by target level (it grows with the score); used as weights in the Bayesian line
        edges = [-1, 10, 20, 30, 40, 50, 60, 80, 1000]
        bins = pd.cut(t, edges)
        sx, ss = [], []
        for b in bins.categories:
            m = (bins == b)
            if m.sum() >= 30:
                sx.append(t[m].mean()); ss.append(max(np.std(u[m] - t[m]), 2.0))
        self.sx_, self.ss_ = np.array(sx), np.array(ss)

        # Step D: rater biases. For the training rows I estimate them without the fold of the row
        # (otherwise I would hand the target to the model); for new patients I use the whole training set.
        ok = ~np.isnan(A["off"].values)
        self._k_off = float((A["off"].values[ok] * t[ok]).sum() / (t[ok] ** 2).sum())
        okn = ~np.isnan(A["on"].values)
        self._on_ratio_mean = float(np.nanmean(A["on"].values[okn] / np.clip(t[okn], 5, None)))
        adj_off = np.full(n, np.nan); adj_on = np.full(n, np.nan)
        for tr, va in folds:
            b_off, b_on = self._rater_stats(A, t, tr)
            adj_off[va], adj_on[va] = self._adjusted_obs(A.iloc[va], b_off, b_on)
        self.rater_off_bias_, self.rater_on_ratio_ = self._rater_stats(A, t, np.arange(n))

        # Steps E and F: smoothing + Bayesian line, then the final matrix
        sig = dict(p0=p0, prior=prior, p_raw=p_raw, p_sqrt=p_sqrt, adj_off=adj_off, adj_on=adj_on)
        D = self._design(A, F, sig)
        self.cols_ = list(D.columns)
        self._log(f"  final matrix: {D.shape[1]} features")

        # Step G: stacking. The blend is a positive-coefficient regression on the out-of-fold predictions.
        self.models_, oofs = {}, {}
        for name, (mk, fwd, inv) in self._base_models().items():
            t0 = time.time()
            o, ms = fit_oof(mk, D, t, folds, fwd)
            o = inv(o) if inv else o
            oofs[name] = o; self.models_[name] = (ms, inv)
            self._log(f"  {name:9s} out-of-fold RMSE = {rmse(o, t):.4f}  ({time.time() - t0:.0f}s)")
        self.names_ = list(oofs)
        O = np.column_stack([oofs[k] for k in self.names_])
        self.blender_ = LinearRegression(positive=True).fit(O, t)
        self.oof_rmse_ = rmse(self.blender_.predict(O), t)
        self._log(f"  blend {dict(zip(self.names_, self.blender_.coef_.round(3)))} "
                  f"-> out-of-fold RMSE = {self.oof_rmse_:.4f}")
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else len(A.columns)
        return self

    def predict(self, X):
        A, order = self._sorted(X)
        F = make_base(A)
        adj_off, adj_on = self._adjusted_obs(A, self.rater_off_bias_, self.rater_on_ratio_)
        sig = dict(p0=predict_avg(self.m_meas_, F[MEAS_COLS]), prior=predict_avg(self.m_prior_, F[PRIOR_COLS]),
                   p_raw=predict_avg(self.m_raw_, F), p_sqrt=predict_avg(self.m_sqrt_, F),
                   adj_off=adj_off, adj_on=adj_on)
        D = self._design(A, F, sig).reindex(columns=self.cols_)
        cols = []
        for k in self.names_:
            ms, inv = self.models_[k]
            p = predict_avg(ms, D)
            cols.append(inv(p) if inv else p)
        pred_sorted = np.clip(self.blender_.predict(np.column_stack(cols)), 0, None)   # a score cannot be negative
        out = np.empty(len(A)); out[order] = pred_sorted                               # back to the original order
        return out


# ----------------------------------------------------------------------------------------------
# 7) Data and dress rehearsal
# ----------------------------------------------------------------------------------------------
def find_data_dir():
    cands = [os.environ.get("DATA_DIR"), "data", ".", "input", "/mnt/user-data/uploads", "/kaggle/input"]
    for c in cands:
        if c and os.path.exists(os.path.join(c, "X_train.csv")):
            return c
    raise FileNotFoundError("X_train.csv not found: put the CSVs in data/ or set DATA_DIR=/path")


def patient_holdout(X, frac=0.2):
    """Sets 20% of the PATIENTS aside: this is the dress rehearsal for Kaggle, whose test set is split by patient."""
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=SEED)
    return next(gss.split(X, groups=X["patient_id"].values))


# ----------------------------------------------------------------------------------------------
# 8) Skore Hub: connection, report, URL
#    The repo provides parkinson.hub.load_skore_credentials() (DAY1.md): I use it first.
#    If that module is not found, I read the .skore file myself.
# ----------------------------------------------------------------------------------------------
_KV = re.compile(r"""^\s*(?:export\s+)?([\w\.\-]+)\s*[:=]\s*["']?([^"'#\r\n]*?)["']?\s*(?:#.*)?$""")


def _pairs_from_text(txt):
    """Reads a config file without knowing its format: JSON (possibly nested), KEY=value, KEY: value or TOML."""
    try:
        js = json.loads(txt)
        out = []

        def walk(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    walk(v) if isinstance(v, (dict, list)) else out.append((str(k), str(v)))
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk(js)
        return out
    except Exception:
        pass
    out = []
    for line in txt.splitlines():
        m = _KV.match(line)
        if m and m.group(2) != "":
            out.append((m.group(1), m.group(2)))
    return out


def read_skore_config():
    """Looks for .skore (current folder, script folder, their parents, home) and extracts the workspace, API key and hub address.
    Secrets are never printed."""
    here = os.path.dirname(os.path.abspath(__file__))
    roots, seen = [], set()
    for base in (os.getcwd(), here):
        d = base
        for _ in range(4):
            if d not in seen:
                roots.append(d); seen.add(d)
            d = os.path.dirname(d)
    roots.append(os.path.expanduser("~"))
    cfg = dict(workspace=None, api_key=None, hub_uri=None, path=None, searched=[os.path.join(r, ".skore") for r in roots])
    for r in roots:
        p = os.path.join(r, ".skore")
        files = []
        if os.path.isfile(p):
            files = [p]
        elif os.path.isdir(p):
            for dp, _, fn in os.walk(p):
                files += [os.path.join(dp, f) for f in fn if os.path.getsize(os.path.join(dp, f)) < 100_000]
        for f in files:
            try:
                pairs = _pairs_from_text(open(f, encoding="utf-8").read())
            except Exception:
                continue
            for k, v in pairs:
                kl = k.lower()
                if cfg["workspace"] is None and "workspace" in kl:
                    cfg["workspace"] = v.strip()
                elif cfg["api_key"] is None and re.search(r"api[_\-]?key|token", kl):
                    cfg["api_key"] = v.strip()
                elif cfg["hub_uri"] is None and re.search(r"(uri|url|host)", kl) and v.strip().startswith("http"):
                    cfg["hub_uri"] = v.strip()
            if any(cfg[k] for k in ("workspace", "api_key", "hub_uri")):
                cfg["path"] = f
                return _finish_cfg(cfg)
    return _finish_cfg(cfg)


def _finish_cfg(cfg):
    if cfg["workspace"] is None:
        for env in ("SKORE_HUB_WORKSPACE", "SKORE_WORKSPACE"):
            v = os.environ.get(env, "")
            if v and "/" not in v and "\\" not in v:      # SKORE_WORKSPACE may point to a local folder: I ignore it then
                cfg["workspace"] = v
                break
    return cfg


def _short_tb():
    return " | ".join(traceback.format_exc().strip().splitlines()[-3:])


def skore_connect():
    """Connects to the hub, done RIGHT AT THE START of the script. Skore's docs ask for login() before anything else,
    and I would rather know in 5 seconds that it does not work than after ten minutes of computing."""
    st = dict(ok=False, project=None, evaluate=None, workspace=None, error=None)
    try:
        from skore import evaluate, Project, login
    except Exception as e:
        st["error"] = f"skore module not installed ({e}): `pip install -r requirements.txt` in the repo's .venv"
        log("[Skore] ERROR:", st["error"]); return st
    st["evaluate"] = evaluate

    # 1) credentials: the repo helper first, otherwise .skore read directly
    for extra in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    cfg = dict(workspace=None, api_key=None, hub_uri=None, path=None, searched=[])
    try:
        from parkinson.hub import load_skore_credentials
        got = load_skore_credentials() or {}
        cfg["workspace"] = got.get("workspace")
        cfg["api_key"] = got.get("api_key") or got.get("SKORE_HUB_API_KEY")
        cfg["hub_uri"] = got.get("hub_uri") or got.get("uri") or got.get("SKORE_HUB_URI")
        log(f"[Skore] credentials loaded via parkinson.hub.load_skore_credentials() (workspace: {'yes' if cfg['workspace'] else 'NO'})")
    except Exception as e:
        log(f"[Skore] parkinson.hub unavailable ({type(e).__name__}: {e}) -> reading .skore directly")
    if not cfg["workspace"]:
        fc = read_skore_config()
        for k in ("workspace", "api_key", "hub_uri"):
            cfg[k] = cfg[k] or fc[k]
        cfg["path"], cfg["searched"] = fc["path"], fc["searched"]
        if fc["path"]:
            log(f"[Skore] .skore read: {fc['path']}  (workspace: {'yes' if cfg['workspace'] else 'NO'}, "
                f"API key: {'yes' if cfg['api_key'] else 'NO'}, hub address: {'yes' if cfg['hub_uri'] else 'NO'})")
        else:
            log("[Skore] no .skore file found (searched in:", ", ".join(fc["searched"][:3]), "...)")
            log("[Skore] -> first run `python scripts/skore-agent` from the repo root (SETUP.md, step 5).")
    if cfg["api_key"] and not os.environ.get("SKORE_HUB_API_KEY"):
        os.environ["SKORE_HUB_API_KEY"] = cfg["api_key"]
    if cfg["hub_uri"] and not os.environ.get("SKORE_HUB_URI"):
        os.environ["SKORE_HUB_URI"] = cfg["hub_uri"]
    if not os.environ.get("SKORE_HUB_API_KEY"):
        log(f"[Skore] no API key: login() will open the browser (waiting at most {SKORE_LOGIN_TIMEOUT}s), sign in on the lab hub.")

    # 2) login, as in DAY1.md
    try:
        try:
            login(mode="hub", timeout=SKORE_LOGIN_TIMEOUT)
        except TypeError:                                  # skore versions without the timeout argument
            login(mode="hub")
        log("[Skore] login() OK")
    except Exception as e:
        log(f"[Skore] login() failed ({type(e).__name__}: {e}) -> I still try the project")

    # 3) the team workspace's project
    ws = cfg["workspace"]
    if ws is None and sys.stdin is not None and sys.stdin.isatty():
        ws = input("[Skore] workspace not found. Name of your team's workspace: ").strip() or None
    if ws is None:
        st["error"] = "workspace not found (.skore missing or incomplete). Set SKORE_HUB_WORKSPACE=<team workspace>"
        log("[Skore] ERROR:", st["error"]); return st
    st["workspace"] = ws
    try:
        try:
            st["project"] = Project(name=PROJECT_NAME, mode="hub", workspace=ws)
        except TypeError:                                  # older versions: "workspace/project" in the name
            st["project"] = Project(f"{ws}/{PROJECT_NAME}", mode="hub")
        st["ok"] = True
        log(f"[Skore] connected: project '{PROJECT_NAME}' in workspace '{ws}'")
    except Exception as e:
        st["error"] = f"Project(...) failed: {type(e).__name__}: {e}"
        log("[Skore] ERROR:", st["error"], "|", _short_tb())
        log("[Skore] -> check that the workspace has the name of the Kaggle team, that you were invited to it, and that `python -m pytest` passes.")
    return st


class _LogGrab(logging.Handler):
    """Keeps the logging messages emitted during put(): depending on the version, the report URL goes through here and not through print."""

    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.lines = []

    def emit(self, record):
        try:
            self.lines.append(record.getMessage())
        except Exception:
            pass


def _put_report(st, key, report):
    """Sends the report to the hub and finds the URL it prints (to paste in the Kaggle submission description).
    I capture both what is printed (stdout/stderr) and what goes through the logging module."""
    buf, grab = io.StringIO(), _LogGrab()
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(grab); root.setLevel(logging.INFO)
    try:
        with redirect_stdout(buf), redirect_stderr(buf):
            result = st["project"].put(key, report)
    finally:
        root.removeHandler(grab); root.setLevel(old_level)
    txt = buf.getvalue() + "\n" + "\n".join(grab.lines) + "\n" + (result if isinstance(result, str) else "")
    if buf.getvalue().strip():
        print(buf.getvalue(), flush=True)                  # I put back on screen what the hub printed
    urls = re.findall(r"https?://[^\s'\"\)\]>]+", txt)
    st.setdefault("urls", {})[key] = urls[-1] if urls else None
    log(f"[Skore] report '{key}' sent. URL: {st['urls'][key] or '(look for https://skore.probabl.ai/... in the output above)'}")


def skore_estimator_report(st, fitted_model, X_hold, y_hold, key):
    """EstimatorReport (the type the lab asks for): an already trained model, evaluated on patients it has never seen."""
    try:
        report = st["evaluate"](fitted_model, X_hold, y_hold, splitter="prefit")
    except Exception as e1:
        log(f"[Skore] evaluate(..., splitter='prefit') unavailable ({type(e1).__name__}: {e1}) -> direct EstimatorReport")
        from skore import EstimatorReport
        try:
            report = EstimatorReport(fitted_model, fit=False, X_test=X_hold, y_test=y_hold)
        except TypeError:
            report = EstimatorReport(fitted_model, X_test=X_hold, y_test=y_hold)
    _put_report(st, key, report)


def skore_cv_report(st, X, y, key):
    """Optional: cross-validation report by patient (precomputed splits, as in DAY2.md step 3)."""
    n = int(os.environ.get("SKORE_CV_SPLITS", "3"))
    splits = list(GroupKFold(n_splits=n).split(X, y, groups=X["patient_id"].values))
    log(f"[Skore] cross-validation report by patient ({n} splits = {n} full trainings)...")
    report = st["evaluate"](ParkinsonStack(verbose=False), X, y, splitter=splits)
    _put_report(st, key, report)


def skore_smoke_test(st, X, y):
    """Quick connection test: a small Ridge, an EstimatorReport on unseen patients, one put()."""
    cols = ["age", "age_at_diagnosis", "ledd", "on", "off", "time_since_intake_on", "time_since_intake_off", "sexM"]
    tr, va = patient_holdout(X)
    m = make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=10.0)).fit(X.iloc[tr][cols], y[tr])
    skore_estimator_report(st, m, X.iloc[va][cols], y[va], "00_connection_test")


# ----------------------------------------------------------------------------------------------
# 9) Main program
# ----------------------------------------------------------------------------------------------
def main():
    smoke = "--skore-test" in sys.argv or os.environ.get("SKORE_SMOKE_TEST") == "1"
    d = find_data_dir()
    Xtr = pd.read_csv(os.path.join(d, "X_train.csv"))
    ytr = pd.read_csv(os.path.join(d, "y_train.csv"))
    Xte = pd.read_csv(os.path.join(d, "X_test.csv"))
    assert (Xtr["Index"].values == ytr["Index"].values).all(), "X_train and y_train are not aligned"
    y = ytr["target"].values.astype(float)
    # Index = row number, not clinical information: I drop it. patient_id stays, but only to group.
    Xtr_f = Xtr.drop(columns=["Index"]); Xte_f = Xte.drop(columns=["Index"])
    assert not set(Xtr_f["patient_id"]) & set(Xte_f["patient_id"]), "some patients are in both the train and the test set"
    log(f"train {Xtr_f.shape}, test {Xte_f.shape}; patients: train={Xtr_f.patient_id.nunique()}, test={Xte_f.patient_id.nunique()}")

    # 0) Connect to Skore right away
    st = skore_connect() if (RUN_SKORE or smoke) else None
    if smoke:
        if st and st["ok"]:
            skore_smoke_test(st, Xtr_f, y)
            log("CONNECTION TEST PASSED: the report '00_connection_test' should appear in the project on the hub.")
        else:
            log("CONNECTION TEST FAILED:", (st or {}).get("error"))
        return

    # 1) Dress rehearsal: I train on 80% of the patients and score the remaining 20%, never seen
    holdout_rmse = None
    if RUN_VALIDATION or (st and st["ok"]):
        tr, va = patient_holdout(Xtr_f)
        m_hold = ParkinsonStack(verbose=True).fit(Xtr_f.iloc[tr], y[tr])
        holdout_rmse = rmse(m_hold.predict(Xtr_f.iloc[va]), y[va])
        log(f"==> PATIENT HOLDOUT ({len(np.unique(Xtr_f['patient_id'].values[va]))} unseen patients): "
            f"RMSE = {holdout_rmse:.4f}   (internal out-of-fold: {m_hold.oof_rmse_:.4f})")
        # 2) This model, evaluated on these patients, becomes the Skore report
        if st and st["ok"]:
            try:
                skore_estimator_report(st, m_hold, Xtr_f.iloc[va], y[va], REPORT_KEY)
            except Exception as e:
                st["error"] = f"sending the report failed: {type(e).__name__}: {e}"
                log("[Skore] ERROR:", st["error"], "|", _short_tb())

    # 3) Final model on the whole training set, then the CSV. It is written even if Skore failed.
    model = ParkinsonStack(verbose=True).fit(Xtr_f, y)
    pred = model.predict(Xte_f)
    os.makedirs(SUBMISSIONS_DIR, exist_ok=True)
    sub = pd.DataFrame({"Index": Xte["Index"].values, "target": pred})
    sample_path = os.path.join(d, "sample_submission.csv")
    if os.path.exists(sample_path):                        # I check that the file has exactly the expected format
        sample = pd.read_csv(sample_path)
        assert list(sample.columns) == ["Index", "target"], f"unexpected columns in sample_submission: {list(sample.columns)}"
        assert len(sample) == len(sub) and set(sample["Index"]) == set(sub["Index"]), "Index values differ from sample_submission.csv"
        sub = sample[["Index"]].merge(sub, on="Index", how="left")
        log("format checked against data/sample_submission.csv (same Index values, same order)")
    assert sub["target"].notna().all(), "the submission contains NaN values"
    sub.to_csv(SUBMISSION_FILE, index=False)
    log(f"{SUBMISSION_FILE} written: {sub.shape}, mean prediction {pred.mean():.2f} (train: {y.mean():.2f})")

    # 4) Optional: cross-validation report
    if st and st["ok"] and SKORE_CV_REPORT:
        try:
            skore_cv_report(st, Xtr_f, y, f"{REPORT_KEY}_cv")
        except Exception as e:
            log("[Skore] the cross-validation report failed:", f"{type(e).__name__}: {e}", "|", _short_tb())

    # 5) Summary: what to send to Kaggle
    url = (st or {}).get("urls", {}).get(REPORT_KEY) if st else None
    log("=" * 74)
    log(f"DONE | CSV to upload on Kaggle: {os.path.abspath(SUBMISSION_FILE)}  ({len(sub)} rows, Index,target)")
    if holdout_rmse is not None:
        log(f"     | RMSE on unseen patients: {holdout_rmse:.4f}  (my best estimate of the Kaggle score)")
    if st is None:
        log("     | Skore: disabled (RUN_SKORE=0)")
    elif url or REPORT_KEY in (st.get("urls") or {}):
        log(f"     | Skore: report '{REPORT_KEY}' sent -> URL to paste in the Kaggle submission description:")
        log(f"     |        {url or '(copy the URL https://skore.probabl.ai/... printed above)'}")
    else:
        log(f"     | Skore: NOT sent -> {st.get('error') or 'see the [Skore] messages above'}")
        log("     |        (the CSV is valid, but Kaggle will reject the submission without a report URL)")
    log("=" * 74)


if __name__ == "__main__":
    main()
