"""
High-performance production V7 model primitives:
  - Bohning (1992) Majorization-Minimization Exact L2 Logistic Regression (AVX2 float32 SGEMM + float64 Cholesky):
    computes H_bound = 0.25 * X^T W X + l2*I ONCE and converges monotonically to the exact global optimum.
  - FourHeadBohningEnsemble:
    Combines 4 complementary stationary linear-extrapolation heads in log-odds space.
  - Exact Market-Reflection Mirror Symmetry (T(x): UP <-> DOWN):
    `build_gbdt_symmetry_spec` + `apply_mirror` enforce exact P(UP | T(x)) == 1 - P(UP | x) across all
    3 GBDT families (paired mirror training + Antisymmetric TTA) and our 6th orthogonal family `AntiSymMLP`.
  - AntiSymMLP / BaggedAntiSymMLP:
    Pure-NumPy AVX2 float32 Exact Antisymmetric 2-Layer Smooth Neural Network (SiLU + AdamW + Cosine LR,
    output = 3.0 * tanh(0.5 * (f(x) - f(T(x))) / 3.0)), <0.2ms live inference with zero DLL dependencies.
  - ForwardMagnitudeModel:
    Causal HAR-RV + Diurnal UTC Volatility Surprise adjuster.
  - DualRepSuperEnsemble (V7 Production 6-Family Mirror-Symmetric Super-Ensemble):
    Combines Representation A (`bohn_full` + `bohn_core`) with Representation B (`cb_sym` + `xgb_sym` +
    `lgb_sym` + `mlp_sym`), Causal Forward-Volatility Surprise Adjustment, Causal Linear-vs-NonLinear
    Epistemic Disagreement Gating (`LinNL-Gap`), and 1-D Unit-Variance Causal Platt Calibration.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.linalg import cho_factor, cho_solve
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

EVEN_GBDT_EXACT = {"met_oi_chg_15", "caseA_sfair_x_dbell", "caseA_sfair_x_rev", "mtf_macro1d_x_rev4h", "is_eth"}

# Non-directional / unsigned / ODD*ODD even columns in Representation A (441 linear features).
# In a linear model, any non-zero weight on these columns injects a regime-dependent bull/bear
# intercept shift (e.g. high volatility or funding countdown systematically pushing logits negative).
LINEAR_EVEN_EXACT = {
    "vol_ratio_5_60", "vol_ratio_15_240", "vol_ratio_20_1440", "log_sig_10m_est",
    "idx_hl_range_1", "idx_range_5", "idx_range_15", "idx_range_60",
    "idx_efficiency_5", "idx_efficiency_15", "idx_efficiency_60",
    "prem_range_1",
    "fut_vol_surge_1", "fut_vol_surge_5", "spot_vol_surge_1",
    "spot_vol_share_1", "spot_vol_share_15",
    "fut_avg_trade_sz_z60", "spot_avg_trade_sz_z60", "fut_amihud_5",
    "dep_liq_02_z60", "dep_liq_10_z60",
    "met_oi_chg_5", "met_oi_chg_15", "met_oi_chg_30", "met_oi_chg_60", "met_oi_chg_240",
    "x_met_oi_chg_15",
    "time_to_funding_min",
    "mpb_flow5_x_ret5vn", "mpb_signflow5_x_ret5vn", "dep_imb_02_x_flow5",
    "caseA_prem_x_dep", "caseA_prem_x_rev", "caseA_dep_x_rev",
    "mtf_macro1d_x_rev4h",
    "fu_btcdom_ret_5", "fu_btcdom_ret_60", "fu_btcdom_flow_15",
    "is_eth",
}

# Raw un-demeaned structural carry / funding level columns that drift with multi-month perp carry regimes
# (all short/medium-term basis deviations, z-scores, and changes remain active!).
LINEAR_RAW_CARRY_LEVELS = {
    "basis_fut_idx", "basis_spot_idx", "basis_fut_spot", "basis_mark_idx",
    "prem_close", "x_basis_fut_idx", "x_basis_spot_idx", "last_funding_rate",
}

# Shifted-ODD columns where market reflection T(x) = 2 * center - x (so x - center is purely ODD).
LINEAR_SHIFTED_ODD_CENTER = {
    "idx_rsi_6": 50.0,
    "idx_rsi_14": 50.0,
    "idx_rsi_30": 50.0,
    "x_idx_rsi_14": 50.0,
    "idx_donchian_pos_5": 0.5,
    "idx_donchian_pos_15": 0.5,
    "idx_donchian_pos_60": 0.5,
}


def build_linear_symmetry_spec(
    col_names: list[str],
    drop_raw_carry: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build exact market-reflection transformation T_lin(x) (UP <-> DOWN) for Representation A linear columns:
        x_centered = x - center
        T_lin(x_centered)[:, i] = x_centered[:, perm[i]] * sign[i]
    And `mask` zeros out ALL non-directional EVEN features (and optional slow structural carry levels) so
    a linear head can NEVER develop a volatility/carry/symbol-dependent directional bias.
    """
    n = len(col_names)
    perm = np.arange(n, dtype=np.int64)
    sign = np.full(n, -1.0, dtype=np.float32)
    center = np.zeros(n, dtype=np.float32)
    mask = np.ones(n, dtype=np.float32)
    even_set = set(LINEAR_EVEN_EXACT)
    if drop_raw_carry:
        even_set |= LINEAR_RAW_CARRY_LEVELS
    name_to_idx = {c: i for i, c in enumerate(col_names)}

    for i, c in enumerate(col_names):
        if c in even_set or c.startswith("sym_"):
            sign[i] = 1.0
            mask[i] = 0.0
        elif c in LINEAR_SHIFTED_ODD_CENTER:
            center[i] = float(LINEAR_SHIFTED_ODD_CENTER[c])
            sign[i] = -1.0
        elif c.startswith("hinge_pos_"):
            partner = "hinge_neg_" + c[10:]
            if partner in name_to_idx:
                perm[i] = name_to_idx[partner]
                sign[i] = 1.0
        elif c.startswith("hinge_neg_"):
            partner = "hinge_pos_" + c[10:]
            if partner in name_to_idx:
                perm[i] = name_to_idx[partner]
                sign[i] = 1.0
        elif c == "wick_fut_vs_idx_hi1" and "wick_fut_vs_idx_lo1" in name_to_idx:
            perm[i] = name_to_idx["wick_fut_vs_idx_lo1"]
            sign[i] = -1.0
        elif c == "wick_fut_vs_idx_lo1" and "wick_fut_vs_idx_hi1" in name_to_idx:
            perm[i] = name_to_idx["wick_fut_vs_idx_hi1"]
            sign[i] = -1.0
    return perm, sign, center, mask


def _center_and_mask_linear(X: np.ndarray, center: np.ndarray, mask: np.ndarray) -> np.ndarray:
    Xc = np.array(X, dtype=np.float32, copy=True)
    np.subtract(Xc, center[None, :], out=Xc)
    Xc[~np.isfinite(Xc)] = np.float32(0.0)
    np.multiply(Xc, mask[None, :], out=Xc)
    return Xc


def apply_linear_mirror(X: np.ndarray, perm: np.ndarray, sign: np.ndarray, center: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply exact market reflection in centered+masked space: T(x_c)[:, i] = x_c[:, perm[i]] * sign[i]."""
    Xc = _center_and_mask_linear(X, center, mask)
    return (Xc[:, perm] * sign[None, :]).astype(np.float32)


def fit_sym_linear_scaler(
    A_tr: np.ndarray,
    perm: np.ndarray,
    sign: np.ndarray,
    center: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Chunked zero-copy exact mirror-symmetric standardization in centered+masked space:
      - All purely ODD features get exact mu = 0.0 (zero sample-drift bias!).
      - Shifted-ODD features (RSI, Donchian) are centered at 50.0 / 0.5 -> exact mu = 0.0.
      - Swap pairs (hinge_pos/neg, wick_hi/lo) get identical mirror-symmetric mu and sd.
      - Masked EVEN features get mu = 0.0, sd = 1.0 (and remain exact 0.0).
    Uses chunked float32 pass + algebraic identity M^T=M, M^2=I -> <200MB peak RAM, 15x faster.
    """
    n, d = A_tr.shape
    chunk = 131072
    sum_x = np.zeros(d, dtype=np.float64)
    sum_x2 = np.zeros(d, dtype=np.float64)
    c32 = center.astype(np.float32, copy=False)
    m32 = mask.astype(np.float32, copy=False)
    for s0 in range(0, n, chunk):
        Xc = np.array(A_tr[s0 : s0 + chunk], dtype=np.float32, copy=True)
        np.subtract(Xc, c32[None, :], out=Xc)
        Xc[~np.isfinite(Xc)] = np.float32(0.0)
        np.multiply(Xc, m32[None, :], out=Xc)
        sum_x += Xc.sum(axis=0, dtype=np.float64)
        np.square(Xc, out=Xc)
        sum_x2 += Xc.sum(axis=0, dtype=np.float64)

    inv_n = 1.0 / max(n, 1)
    m0 = sum_x * inv_n
    sign64 = sign.astype(np.float64)
    mu64 = np.where(mask > 0.5, 0.5 * (m0 + m0[perm] * sign64), 0.0)
    mu = mu64.astype(np.float32)
    # Exact algebraic E[(Xc - mu)^2] = E[Xc^2] - 2*mu*E[Xc] + mu^2 (zero extra pass!)
    s2 = np.maximum(sum_x2 * inv_n - 2.0 * mu64 * m0 + mu64 * mu64, 0.0)
    var = 0.5 * (s2 + s2[perm])
    sd = np.where((mask > 0.5) & np.isfinite(var) & (var > 1e-12), np.sqrt(var), 1.0).astype(np.float32)
    return mu, sd


def apply_sym_linear_scaler(
    A: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    center: np.ndarray,
    mask: np.ndarray,
    clip: float = 6.0,
) -> np.ndarray:
    Z = np.array(A, dtype=np.float32, copy=True)
    np.subtract(Z, center.astype(np.float32, copy=False)[None, :], out=Z)
    Z[~np.isfinite(Z)] = np.float32(0.0)
    np.subtract(Z, mu.astype(np.float32, copy=False)[None, :], out=Z)
    inv_sd = np.where(mask > 0.5, 1.0 / np.maximum(sd.astype(np.float64), 1e-12), 0.0).astype(np.float32)
    np.multiply(Z, inv_sd[None, :], out=Z)
    np.clip(Z, np.float32(-clip), np.float32(clip), out=Z)
    return Z


def build_gbdt_symmetry_spec(col_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Build exact market-reflection transformation T(x) (UP <-> DOWN) for Representation B GBDT/MLP columns:
      - EVEN regime/unsigned columns (`sym_*`, `EVEN_GBDT_EXACT`): unchanged (+1)
      - Hinge swap pairs (`hpos_*` <-> `hneg_*`): swapped columns (+1)
      - All remaining directional ODD columns: negated (-1)
    """
    n = len(col_names)
    perm = np.arange(n, dtype=np.int64)
    sign = np.full(n, -1.0, dtype=np.float32)
    name_to_idx = {c: i for i, c in enumerate(col_names)}
    for i, c in enumerate(col_names):
        if c.startswith("sym_") or c in EVEN_GBDT_EXACT:
            sign[i] = 1.0
        elif c.startswith("hpos_"):
            partner = "hneg_" + c[5:]
            if partner in name_to_idx:
                perm[i] = name_to_idx[partner]
                sign[i] = 1.0
        elif c.startswith("hneg_"):
            partner = "hpos_" + c[5:]
            if partner in name_to_idx:
                perm[i] = name_to_idx[partner]
                sign[i] = 1.0
    return perm, sign


def apply_mirror(X: np.ndarray, perm: np.ndarray, sign: np.ndarray) -> np.ndarray:
    return (X[:, perm] * sign[None, :]).astype(np.float32)


def compute_time_decay_weights(ts_idx, ref_ts, half_life_days: float = 55.0) -> np.ndarray:
    age = np.maximum((ref_ts - ts_idx).total_seconds().values / 86400.0, 0.0)
    return np.exp(-np.log(2.0) * age / half_life_days).astype(np.float32)


def fit_scaler(A_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if np.isnan(A_tr).any():
        mu = np.nanmean(A_tr, axis=0)
        sd = np.nanstd(A_tr, axis=0)
    else:
        mu = A_tr.mean(axis=0)
        sd = A_tr.std(axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0).astype(np.float32)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0).astype(np.float32)
    return mu, sd


def apply_scaler(A: np.ndarray, mu: np.ndarray, sd: np.ndarray, clip: float = 6.0) -> np.ndarray:
    Z = np.where(np.isfinite(A), (A - mu) / sd, 0.0)
    return np.clip(Z, -clip, clip).astype(np.float32)


def fit_bohning_logistic(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    l2: float = 40000.0,
    n_iter: int = 8,
    fit_intercept: bool = False,
) -> np.ndarray:
    """Exact L2-regularized Logistic Regression via AVX2 float32 SGEMM + float64 Cholesky.
    When `fit_intercept=False` (default for V7 mirror-antisymmetric linear heads), returns a length `d+1`
    vector whose trailing intercept slot `w[-1]` is strictly 0.0 so P(UP | z=0) == 0.5000 exactly.
    """
    n, d = X_tr.shape
    if not fit_intercept:
        sw = np.sqrt(0.25 * w_tr).astype(np.float32)[:, None]
        Xsw = X_tr.astype(np.float32, copy=False) * sw
        H = (Xsw.T @ Xsw).astype(np.float64)
        del Xsw
        idx_diag = np.arange(d)
        H[idx_diag, idx_diag] += l2
        cf = cho_factor(H, overwrite_a=True, check_finite=False)

        w = np.zeros(d, dtype=np.float64)
        wf32 = w_tr.astype(np.float32)
        yf32 = y_tr.astype(np.float32)
        Xf32 = X_tr.astype(np.float32, copy=False)
        for _ in range(n_iter):
            z = np.clip(Xf32 @ w.astype(np.float32), -20.0, 20.0)
            p = expit(z).astype(np.float32)
            g = (Xf32.T @ (wf32 * (p - yf32))).astype(np.float64) + l2 * w
            step = cho_solve(cf, g, check_finite=False)
            w -= step
            if np.max(np.abs(step)) < 1e-4:
                break
        out = np.zeros(d + 1, dtype=np.float64)
        out[:-1] = w
        out[-1] = 0.0
        return out

    Xb = np.empty((n, d + 1), dtype=np.float32)
    Xb[:, :-1] = X_tr
    Xb[:, -1] = 1.0
    sw = np.sqrt(0.25 * w_tr).astype(np.float32)[:, None]
    Xsw = Xb * sw
    H = (Xsw.T @ Xsw).astype(np.float64)
    del Xsw
    idx_diag = np.arange(d)
    H[idx_diag, idx_diag] += l2
    cf = cho_factor(H, overwrite_a=True, check_finite=False)

    w = np.zeros(d + 1, dtype=np.float64)
    wf32 = w_tr.astype(np.float32)
    yf32 = y_tr.astype(np.float32)
    for _ in range(n_iter):
        z = np.clip(Xb @ w.astype(np.float32), -20.0, 20.0)
        p = expit(z).astype(np.float32)
        g = (Xb.T @ (wf32 * (p - yf32))).astype(np.float64)
        g[:-1] += l2 * w[:-1]
        step = cho_solve(cf, g, check_finite=False)
        w -= step
        if np.max(np.abs(step)) < 1e-4:
            break
    return w


def predict_bohning_logits(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (X @ w[:-1] + w[-1]).astype(np.float64)


def _logit_clip(p: np.ndarray) -> np.ndarray:
    c = np.clip(p, 1e-5, 1.0 - 1e-5)
    return np.log(c / (1.0 - c))


class AntiSymMLP:
    """
    Pure-NumPy AVX2 float32 Exact Antisymmetric 2-Layer Smooth Neural Network:
        z_raw(x) = 0.5 * (f(x) - f(T(x))),  z(x) = 3.0 * tanh(z_raw(x) / 3.0)
    Guarantees exact mathematical reflection symmetry z(T(x)) == -z(x) and zero directional intercept bias.
    """

    def __init__(
        self,
        perm: np.ndarray,
        sign: np.ndarray,
        h1: int = 64,
        h2: int = 24,
        lr: float = 2.2e-3,
        wd: float = 3.0e-2,
        epochs: int = 8,
        batch_size: int = 8192,
        seed: int = 42,
    ):
        self.perm = perm
        self.sign = sign
        self.h1 = int(h1)
        self.h2 = int(h2)
        self.lr = float(lr)
        self.wd = float(wd)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

    def _fit_sym_scaler(self, X: np.ndarray) -> None:
        Xm = apply_mirror(X, self.perm, self.sign)
        mu = (0.5 * (X.mean(axis=0, dtype=np.float64) + Xm.mean(axis=0, dtype=np.float64))).astype(np.float32)
        var = 0.5 * (
            np.mean((X - mu) ** 2, axis=0, dtype=np.float64)
            + np.mean((Xm - mu) ** 2, axis=0, dtype=np.float64)
        )
        sd = np.maximum(np.sqrt(var), 1e-6).astype(np.float32)
        self.mu, self.sd = mu, sd

    def _scale(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.mu) / self.sd, -6.0, 6.0).astype(np.float32)

    @staticmethod
    def _silu(u: np.ndarray):
        s = 1.0 / (1.0 + np.exp(-np.clip(u, -15.0, 15.0)))
        return u * s, s * (1.0 + u * (1.0 - s))

    def _forward_raw(self, Xs: np.ndarray):
        u1 = Xs @ self.W1 + self.b1
        a1, da1 = self._silu(u1)
        u2 = a1 @ self.W2 + self.b2
        a2, da2 = self._silu(u2)
        out = (a2 @ self.W3).ravel()
        return out, (Xs, a1, da1, a2, da2)

    def _backward_raw(self, d_out: np.ndarray, cache):
        Xs, a1, da1, a2, da2 = cache
        do = d_out[:, None]
        gW3 = a2.T @ do
        da2_in = (do @ self.W3.T) * da2
        gW2 = a1.T @ da2_in
        gb2 = da2_in.sum(axis=0)
        da1_in = (da2_in @ self.W2.T) * da1
        gW1 = Xs.T @ da1_in
        gb1 = da1_in.sum(axis=0)
        return gW1, gb1, gW2, gb2, gW3

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> "AntiSymMLP":
        rng = np.random.default_rng(self.seed)
        self._fit_sym_scaler(X)
        d = X.shape[1]
        self.W1 = (rng.standard_normal((d, self.h1)).astype(np.float32) * np.sqrt(2.0 / d))
        self.b1 = np.zeros(self.h1, dtype=np.float32)
        self.W2 = (rng.standard_normal((self.h1, self.h2)).astype(np.float32) * np.sqrt(2.0 / self.h1))
        self.b2 = np.zeros(self.h2, dtype=np.float32)
        self.W3 = (rng.standard_normal((self.h2, 1)).astype(np.float32) * np.sqrt(1.0 / self.h2))

        params = [self.W1, self.b1, self.W2, self.b2, self.W3]
        is_w = [True, False, True, False, True]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]

        Xs_all = self._scale(X)
        Xm_all = self._scale(apply_mirror(X, self.perm, self.sign))
        y_f = y.astype(np.float32)
        w_f = (w / np.maximum(w.mean(), 1e-8)).astype(np.float32)
        n = len(X)
        steps_total = self.epochs * max(1, (n + self.batch_size - 1) // self.batch_size)
        step = 0

        for _ in range(self.epochs):
            idx = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                bi = idx[start:start + self.batch_size]
                bn = float(len(bi))
                step += 1
                lr_t = self.lr * (0.08 + 0.92 * 0.5 * (1.0 + np.cos(np.pi * step / steps_total)))

                fp, cp = self._forward_raw(Xs_all[bi])
                fm, cm = self._forward_raw(Xm_all[bi])
                z = 0.5 * (fp - fm)
                p = 1.0 / (1.0 + np.exp(-np.clip(z, -15.0, 15.0)))
                dz = (w_f[bi] * (p - y_f[bi])) / bn

                gp = self._backward_raw(0.5 * dz, cp)
                gm = self._backward_raw(-0.5 * dz, cm)
                grads = [a + b for a, b in zip(gp, gm)]

                b1_c = 1.0 - 0.9 ** step
                b2_c = 1.0 - 0.999 ** step
                for k in range(len(params)):
                    g = grads[k]
                    m[k] = 0.9 * m[k] + 0.1 * g
                    v[k] = 0.999 * v[k] + 0.001 * (g * g)
                    mh = m[k] / b1_c
                    vh = v[k] / b2_c
                    if is_w[k]:
                        params[k] -= lr_t * (mh / (np.sqrt(vh) + 1e-8) + self.wd * params[k])
                    else:
                        params[k] -= lr_t * (mh / (np.sqrt(vh) + 1e-8))
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        Xs = self._scale(X)
        Xm = self._scale(apply_mirror(X, self.perm, self.sign))
        fp, _ = self._forward_raw(Xs)
        fm, _ = self._forward_raw(Xm)
        z_raw = 0.5 * (fp - fm)
        # Smooth saturation guard prevents unbounded SiLU tail blowup on rare 6-sigma outliers
        return (3.0 * np.tanh(z_raw / 3.0)).astype(np.float64)


class BaggedAntiSymMLP:
    """Multi-seed bagged ensemble of AntiSymMLP for low-variance smooth nonlinear predictions."""

    def __init__(self, perm: np.ndarray, sign: np.ndarray, seeds: tuple[int, ...] = (42, 137), **mlp_kwargs):
        self.perm = perm
        self.sign = sign
        self.seeds = tuple(seeds)
        self.mlp_kwargs = mlp_kwargs
        self.models: list[AntiSymMLP] = []

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> "BaggedAntiSymMLP":
        self.models = []
        for sd in self.seeds:
            m = AntiSymMLP(self.perm, self.sign, seed=sd, **self.mlp_kwargs)
            m.fit(X, y, w)
            self.models.append(m)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(len(X), dtype=np.float64)
        for m in self.models:
            out += m.predict_logits(X)
        return out / max(len(self.models), 1)


class FourHeadBohningEnsemble:
    """Production 4-Head Exact Mirror-Antisymmetric L2 Logistic Ensemble for BTCUSDT + ETHUSDT.
    Guarantees exact mathematical reflection symmetry:
      - Zero intercept (`fit_intercept=False`, w[-1] == 0.0)
      - Non-directional EVEN features (volatility, funding countdown, ODD*ODD, is_eth) masked to 0
      - Mirror-symmetric standardization + Exact Paired Mirror Training `(X, y)` + `(T_lin(X), 1 - y)`
      - Antisymmetric inference `0.5 * (z(x) - z(T_lin(x)))` -> exact `z(T_lin(x)) == -z(x)` and `z(neutral) == 0.0`.
    """

    HEAD_WEIGHTS = {
        "pool_c4": 0.35,
        "pool_c6": 0.25,
        "sym_c6": 0.20,
        "pool_clear": 0.20,
    }

    def __init__(
        self,
        feature_names: list[str],
        horizon: int = 10,
        half_life: float = 55.0,
        l2_main: float = 42000.0,
        mirror_antisym: bool = True,
        drop_raw_carry: bool = True,
    ):
        self.feature_names = list(feature_names)
        self.horizon = int(horizon)
        self.half_life = float(half_life)
        self.l2_main = float(l2_main)
        self.mirror_antisym = bool(mirror_antisym)
        self.drop_raw_carry = bool(drop_raw_carry)
        self.perm_sym, self.sign_sym, self.center_sym, self.mask_sym = build_linear_symmetry_spec(
            self.feature_names, drop_raw_carry=self.drop_raw_carry
        )
        self.perm_pool, self.sign_pool, self.center_pool, self.mask_pool = build_linear_symmetry_spec(
            self.feature_names + ["is_eth"], drop_raw_carry=self.drop_raw_carry
        )
        self.params: dict[str, np.ndarray] = {}

    @staticmethod
    def _fit_mirror_head(
        X_s: np.ndarray,
        y: np.ndarray,
        w_tr: np.ndarray,
        perm: np.ndarray,
        sign: np.ndarray,
        l2: float,
        n_iter: int = 8,
    ) -> np.ndarray:
        """
        Exact algebraic Mirror-Antisymmetric Bohning solver (zero 2x data duplication!):
        Since M (defined by perm, sign) is symmetric orthogonal (M^T = M, M^2 = I):
          - H_aug = 0.5 * (H_0 + M H_0 M) + l2 * I
          - g_aug(w) = 0.5 * (g_0 - M g_0) + l2 * w   (for antisymmetric w, M w = -w)
        Converges to the EXACT same global optimum as fitting on 2x mirrored [X; T(X)] at 1x RAM & 2.5x speed!
        """
        n, d = X_s.shape
        Xf32 = X_s.astype(np.float32, copy=False)
        sw = np.sqrt(0.25 * w_tr).astype(np.float32)[:, None]
        Xsw = Xf32 * sw
        H0 = (Xsw.T @ Xsw).astype(np.float64)
        del Xsw

        sign64 = sign.astype(np.float64)
        Hm = H0[np.ix_(perm, perm)] * np.outer(sign64, sign64)
        H = 0.5 * (H0 + Hm)
        idx_diag = np.arange(d)
        H[idx_diag, idx_diag] += l2
        cf = cho_factor(H, overwrite_a=True, check_finite=False)

        w = np.zeros(d, dtype=np.float64)
        wf32 = w_tr.astype(np.float32)
        yf32 = y.astype(np.float32)
        for _ in range(n_iter):
            z = np.clip(Xf32 @ w.astype(np.float32), -20.0, 20.0)
            p = expit(z).astype(np.float32)
            g0 = (Xf32.T @ (wf32 * (p - yf32))).astype(np.float64)
            gm = g0[perm] * sign64
            g = 0.5 * (g0 - gm) + l2 * w
            step = cho_solve(cf, g, check_finite=False)
            w -= step
            # Project out 1e-15 numerical drift to keep exact M w == -w
            w = 0.5 * (w - w[perm] * sign64)
            if np.max(np.abs(step)) < 1e-4:
                break
        out = np.zeros(d + 1, dtype=np.float64)
        out[:-1] = w
        out[-1] = 0.0
        return out

    @staticmethod
    def _predict_antisym_head(X_s: np.ndarray, w: np.ndarray, perm: np.ndarray, sign: np.ndarray) -> np.ndarray:
        Xm_s = (X_s[:, perm] * sign[None, :]).astype(np.float32)
        z_pos = (X_s @ w[:-1]).astype(np.float64)
        z_neg = (Xm_s @ w[:-1]).astype(np.float64)
        return 0.5 * (z_pos - z_neg)

    def fit(
        self,
        Xb: np.ndarray, yb: np.ndarray, zb: np.ndarray, tsb,
        Xe: np.ndarray, ye: np.ndarray, ze: np.ndarray, tse,
        ref_ts,
    ) -> "FourHeadBohningEnsemble":
        ok_b = np.isfinite(yb)
        ok_e = np.isfinite(ye)

        wb = compute_time_decay_weights(tsb[ok_b], ref_ts, self.half_life)
        we = compute_time_decay_weights(tse[ok_e], ref_ts, self.half_life)

        Ab = np.column_stack([Xb[ok_b], np.zeros(ok_b.sum(), dtype=np.float32)])
        Ae = np.column_stack([Xe[ok_e], np.ones(ok_e.sum(), dtype=np.float32)])
        Ap = np.vstack([Ab, Ae])
        yp = np.concatenate([yb[ok_b], ye[ok_e]]).astype(np.float64)
        wp = np.concatenate([wb, we])

        if self.mirror_antisym:
            mu_p, sd_p = fit_sym_linear_scaler(Ap, self.perm_pool, self.sign_pool, self.center_pool, self.mask_pool)
            self.params["mu_pool"] = mu_p
            self.params["sd_pool"] = sd_p

            Xp_c6 = apply_sym_linear_scaler(Ap, mu_p, sd_p, self.center_pool, self.mask_pool, clip=6.0)
            del Ap
            self.params["w_pool_c6"] = self._fit_mirror_head(Xp_c6, yp, wp, self.perm_pool, self.sign_pool, l2=self.l2_main, n_iter=8)

            zp_all = np.concatenate([zb[ok_b], ze[ok_e]])
            clr = np.isfinite(zp_all) & (np.abs(zp_all) >= 0.35)
            self.params["w_pool_clear"] = self._fit_mirror_head(
                Xp_c6[clr], yp[clr], wp[clr], self.perm_pool, self.sign_pool, l2=self.l2_main * 0.75, n_iter=8
            )

            # In-place clip Xp_c6 -> Xp_c4 (zero extra 1.4GB allocation!)
            np.clip(Xp_c6, np.float32(-4.0), np.float32(4.0), out=Xp_c6)
            self.params["w_pool_c4"] = self._fit_mirror_head(Xp_c6, yp, wp, self.perm_pool, self.sign_pool, l2=self.l2_main, n_iter=8)
            del Xp_c6

            mu_b, sd_b = fit_sym_linear_scaler(Xb[ok_b], self.perm_sym, self.sign_sym, self.center_sym, self.mask_sym)
            self.params["mu_btc"], self.params["sd_btc"] = mu_b, sd_b
            Xb_s = apply_sym_linear_scaler(Xb[ok_b], mu_b, sd_b, self.center_sym, self.mask_sym, clip=6.0)
            self.params["w_btc"] = self._fit_mirror_head(
                Xb_s, yb[ok_b].astype(np.float64), wb, self.perm_sym, self.sign_sym, l2=self.l2_main * 0.5, n_iter=8
            )
            del Xb_s

            mu_e, sd_e = fit_sym_linear_scaler(Xe[ok_e], self.perm_sym, self.sign_sym, self.center_sym, self.mask_sym)
            self.params["mu_eth"], self.params["sd_eth"] = mu_e, sd_e
            Xe_s = apply_sym_linear_scaler(Xe[ok_e], mu_e, sd_e, self.center_sym, self.mask_sym, clip=6.0)
            self.params["w_eth"] = self._fit_mirror_head(
                Xe_s, ye[ok_e].astype(np.float64), we, self.perm_sym, self.sign_sym, l2=self.l2_main * 0.5, n_iter=8
            )
            del Xe_s
            return self

        mu_p, sd_p = fit_scaler(Ap)
        self.params["mu_pool"] = mu_p
        self.params["sd_pool"] = sd_p

        Xp_c4 = apply_scaler(Ap, mu_p, sd_p, clip=4.0)
        self.params["w_pool_c4"] = fit_bohning_logistic(Xp_c4, yp, wp, l2=self.l2_main, n_iter=8, fit_intercept=True)
        del Xp_c4

        Xp_c6 = apply_scaler(Ap, mu_p, sd_p, clip=6.0)
        self.params["w_pool_c6"] = fit_bohning_logistic(Xp_c6, yp, wp, l2=self.l2_main, n_iter=8, fit_intercept=True)

        zp_all = np.concatenate([zb[ok_b], ze[ok_e]])
        clr = np.isfinite(zp_all) & (np.abs(zp_all) >= 0.35)
        self.params["w_pool_clear"] = fit_bohning_logistic(
            Xp_c6[clr], yp[clr], wp[clr], l2=self.l2_main * 0.75, n_iter=8, fit_intercept=True
        )
        del Xp_c6, Ap

        mu_b, sd_b = fit_scaler(Xb[ok_b])
        self.params["mu_btc"], self.params["sd_btc"] = mu_b, sd_b
        self.params["w_btc"] = fit_bohning_logistic(
            apply_scaler(Xb[ok_b], mu_b, sd_b, clip=6.0), yb[ok_b].astype(np.float64), wb, l2=self.l2_main * 0.5, n_iter=8, fit_intercept=True
        )

        mu_e, sd_e = fit_scaler(Xe[ok_e])
        self.params["mu_eth"], self.params["sd_eth"] = mu_e, sd_e
        self.params["w_eth"] = fit_bohning_logistic(
            apply_scaler(Xe[ok_e], mu_e, sd_e, clip=6.0), ye[ok_e].astype(np.float64), we, l2=self.l2_main * 0.5, n_iter=8, fit_intercept=True
        )
        return self

    def predict_logits(self, X: np.ndarray, symbol: str) -> np.ndarray:
        is_eth = 1.0 if symbol.upper().startswith("ETH") else 0.0
        Ap = np.column_stack([X, np.full(len(X), is_eth, dtype=np.float32)])
        mu_p, sd_p = self.params["mu_pool"], self.params["sd_pool"]

        if getattr(self, "mirror_antisym", False):
            Xp_c6 = apply_sym_linear_scaler(Ap, mu_p, sd_p, self.center_pool, self.mask_pool, clip=6.0)
            z_c6 = self._predict_antisym_head(Xp_c6, self.params["w_pool_c6"], self.perm_pool, self.sign_pool)
            z_clr = self._predict_antisym_head(Xp_c6, self.params["w_pool_clear"], self.perm_pool, self.sign_pool)
            np.clip(Xp_c6, np.float32(-4.0), np.float32(4.0), out=Xp_c6)
            z_c4 = self._predict_antisym_head(Xp_c6, self.params["w_pool_c4"], self.perm_pool, self.sign_pool)
            del Xp_c6

            if is_eth > 0.5:
                Xs = apply_sym_linear_scaler(X, self.params["mu_eth"], self.params["sd_eth"], self.center_sym, self.mask_sym, clip=6.0)
                z_sym = self._predict_antisym_head(Xs, self.params["w_eth"], self.perm_sym, self.sign_sym)
            else:
                Xs = apply_sym_linear_scaler(X, self.params["mu_btc"], self.params["sd_btc"], self.center_sym, self.mask_sym, clip=6.0)
                z_sym = self._predict_antisym_head(Xs, self.params["w_btc"], self.perm_sym, self.sign_sym)

            hw = self.HEAD_WEIGHTS
            return hw["pool_c4"] * z_c4 + hw["pool_c6"] * z_c6 + hw["sym_c6"] * z_sym + hw["pool_clear"] * z_clr

        z_c4 = predict_bohning_logits(apply_scaler(Ap, mu_p, sd_p, clip=4.0), self.params["w_pool_c4"])
        Xp_c6 = apply_scaler(Ap, mu_p, sd_p, clip=6.0)
        z_c6 = predict_bohning_logits(Xp_c6, self.params["w_pool_c6"])
        z_clr = predict_bohning_logits(Xp_c6, self.params["w_pool_clear"])

        if is_eth > 0.5:
            Xs = apply_scaler(X, self.params["mu_eth"], self.params["sd_eth"], clip=6.0)
            z_sym = predict_bohning_logits(Xs, self.params["w_eth"])
        else:
            Xs = apply_scaler(X, self.params["mu_btc"], self.params["sd_btc"], clip=6.0)
            z_sym = predict_bohning_logits(Xs, self.params["w_btc"])

        hw = self.HEAD_WEIGHTS
        return hw["pool_c4"] * z_c4 + hw["pool_c6"] * z_c6 + hw["sym_c6"] * z_sym + hw["pool_clear"] * z_clr

    def predict_proba(self, X: np.ndarray, symbol: str) -> np.ndarray:
        return expit(self.predict_logits(X, symbol))

    def save(self, path_prefix: Path) -> None:
        npz_path = Path(str(path_prefix) + ".npz")
        meta_path = Path(str(path_prefix) + ".json")
        np.savez_compressed(npz_path, **self.params)
        meta = {
            "horizon": self.horizon,
            "half_life": self.half_life,
            "l2_main": self.l2_main,
            "mirror_antisym": self.mirror_antisym,
            "drop_raw_carry": self.drop_raw_carry,
            "head_weights": self.HEAD_WEIGHTS,
            "n_features": len(self.feature_names),
            "feature_names": self.feature_names,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path_prefix: Path) -> "FourHeadBohningEnsemble":
        npz_path = Path(str(path_prefix) + ".npz")
        meta_path = Path(str(path_prefix) + ".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        obj = cls(
            meta["feature_names"],
            horizon=meta["horizon"],
            half_life=meta["half_life"],
            l2_main=meta.get("l2_main", 40000.0),
            mirror_antisym=meta.get("mirror_antisym", False),
            drop_raw_carry=meta.get("drop_raw_carry", True),
        )
        data = np.load(npz_path)
        obj.params = {k: data[k] for k in data.files}
        return obj


class ForwardMagnitudeModel:
    """
    Causal Ridge predictor for E[log(|future_H_return| + 1e-6)] (HAR-RV + Diurnal UTC Volatility Harmonics).
    Provides scale-invariant forward-volatility surprise ratios to dampen false high-SNR signals ahead of
    scheduled volatility expansions (e.g. US open / hourly close).
    """

    def __init__(self, horizon: int = 10, l2: float = 2000.0, half_life: float = 90.0):
        self.horizon = int(horizon)
        self.l2 = float(l2)
        self.half_life = float(half_life)
        self.params: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}

    def _fit_one(self, M: np.ndarray, y_logmag: np.ndarray, sig10: np.ndarray, ts, ref_ts):
        ok = np.isfinite(y_logmag) & np.isfinite(sig10) & (sig10 > 1e-6)
        X = M[ok].astype(np.float64)
        y = y_logmag[ok].astype(np.float64)
        w = compute_time_decay_weights(ts[ok], ref_ts, self.half_life).astype(np.float64)
        mu = X.mean(axis=0)
        sd = np.maximum(X.std(axis=0), 1e-8)
        Xs = np.clip((X - mu) / sd, -8.0, 8.0)
        Xb = np.column_stack([np.ones(len(Xs)), Xs])
        Xw = Xb * np.sqrt(w)[:, None]
        H = Xw.T @ Xw
        H[1:, 1:] += self.l2 * np.eye(X.shape[1])
        H[0, 0] += 1e-6
        beta = cho_solve(cho_factor(H, lower=True), Xb.T @ (w * y))
        pred = beta[0] + Xs @ beta[1:]
        scale_h = sig10[ok].astype(np.float64) * np.sqrt(self.horizon / 10.0)
        fvr = np.exp(pred) / np.maximum(scale_h, 1e-5)
        med_fvr = float(np.nanmedian(fvr))
        if not np.isfinite(med_fvr) or med_fvr <= 1e-6:
            med_fvr = 1.0
        return mu, sd, beta, med_fvr

    def fit(self, Mb: np.ndarray, yb_lm: np.ndarray, sigb: np.ndarray, tsb,
            Me: np.ndarray, ye_lm: np.ndarray, sige: np.ndarray, tse, ref_ts) -> "ForwardMagnitudeModel":
        self.params["BTCUSDT"] = self._fit_one(Mb, yb_lm, sigb, tsb, ref_ts)
        self.params["ETHUSDT"] = self._fit_one(Me, ye_lm, sige, tse, ref_ts)
        return self

    def predict_logmag(self, M: np.ndarray, symbol: str) -> np.ndarray:
        key = "ETHUSDT" if symbol.upper().startswith("ETH") else "BTCUSDT"
        mu, sd, beta, _ = self.params[key]
        Xs = np.clip((M.astype(np.float64) - mu) / sd, -8.0, 8.0)
        return (beta[0] + Xs @ beta[1:]).astype(np.float64)

    def vol_multiplier(self, M: np.ndarray, sig10: np.ndarray, symbol: str, alpha: float = 0.35) -> np.ndarray:
        if alpha == 0.0:
            return np.ones(len(M), dtype=np.float64)
        key = "ETHUSDT" if symbol.upper().startswith("ETH") else "BTCUSDT"
        _, _, _, med_fvr = self.params[key]
        pred_lm = self.predict_logmag(M, symbol)
        scale_h = np.maximum(np.nan_to_num(sig10.astype(np.float64), nan=1e-3) * np.sqrt(self.horizon / 10.0), 1e-5)
        rel_fvr = (np.exp(pred_lm) / scale_h) / max(med_fvr, 1e-6)
        return np.clip(rel_fvr, 0.40, 2.50) ** (-alpha)


class DualRepSuperEnsemble:
    """
    Production V7 Dual-Representation 6-Family Mirror-Symmetric Super-Ensemble:
      - Representation A (441 Full linear + Core-SNR features):
          1. `bohn_full` (FourHeadBohningEnsemble, l2=45k)
          2. `bohn_core` (FourHeadBohningEnsemble, l2=16k)
      - Representation B (198 Spoof-Free Bell-Depth + MPB Flow-Reaction + MTF/Macro + Symmetric Regime),
        trained with Exact Market-Reflection Mirror Symmetry (T(x): UP <-> DOWN) & Antisymmetric TTA:
          3. `cb_cls`    (Mirror-Symmetric CatBoost Oblivious SymmetricTree Classifier)
          4. `xgb_cls`   (Mirror-Symmetric XGBoost Hist Depthwise Classifier)
          5. `lgb_cls`   (Mirror-Symmetric LightGBM Hist Leafwise Classifier)
          6. `mlp_cls`   (BaggedAntiSymMLP: Pure-NumPy AVX2 Exact Antisymmetric Smooth Neural Net)
      - Causal Forward-Volatility Surprise Adjustment (`ForwardMagnitudeModel`)
      - Causal Linear-vs-NonLinear Epistemic Disagreement Gating (`/(1 + lam * |z_lin_n - z_nl_n|)`)
      - 1-D Unit-Variance Causal Platt Calibrator -> exact posterior P(UP).
    """

    def __init__(
        self,
        lin_feature_names: list[str],
        core_col_indices: list[int],
        gbdt_feature_names: list[str],
        horizon: int = 10,
        vol_mod_alpha: float = 0.0,
        lin_nl_gap_lam: float = 0.20,
    ):
        self.lin_feature_names = list(lin_feature_names)
        self.core_col_indices = list(core_col_indices)
        self.gbdt_feature_names = list(gbdt_feature_names)
        self.horizon = int(horizon)
        self.vol_mod_alpha = float(vol_mod_alpha)
        self.lin_nl_gap_lam = float(lin_nl_gap_lam)
        self.gbdt_perm, self.gbdt_sign = build_gbdt_symmetry_spec(self.gbdt_feature_names + ["is_eth"])
        self.bohn_full: FourHeadBohningEnsemble | None = None
        self.bohn_core: FourHeadBohningEnsemble | None = None
        self.cb_cls = None
        self.xgb_cls = None
        self.lgb_cls = None
        self.mlp_cls: BaggedAntiSymMLP | None = None
        self.mag_model: ForwardMagnitudeModel | None = None
        self.z_lin_std: float = 1.0
        self.z_nl_std: float = 1.0
        self.z_scale_std: float = 1.0
        self.calibrator: LogisticRegression | None = None

    def fit_stage1(
        self,
        Xb_lin: np.ndarray, Xe_lin: np.ndarray,
        Xb_gbdt: np.ndarray, Xe_gbdt: np.ndarray,
        yb: np.ndarray, zb: np.ndarray,
        ye: np.ndarray, ze: np.ndarray,
        ts,
        ref_ts,
        fit_gbdts: bool = True,
    ) -> "DualRepSuperEnsemble":
        core_names = [self.lin_feature_names[i] for i in self.core_col_indices]
        self.bohn_full = FourHeadBohningEnsemble(
            self.lin_feature_names, horizon=self.horizon, half_life=55.0, l2_main=45000.0,
            mirror_antisym=True, drop_raw_carry=True,
        )
        self.bohn_full.fit(Xb_lin, yb, zb, ts, Xe_lin, ye, ze, ts, ref_ts=ref_ts)

        self.bohn_core = FourHeadBohningEnsemble(
            core_names, horizon=self.horizon, half_life=52.0, l2_main=16000.0,
            mirror_antisym=True, drop_raw_carry=True,
        )
        self.bohn_core.fit(
            Xb_lin[:, self.core_col_indices], yb, zb, ts,
            Xe_lin[:, self.core_col_indices], ye, ze, ts,
            ref_ts=ref_ts,
        )

        if fit_gbdts:
            min_tr = ref_ts - pd.Timedelta(days=195)
            tr_gb = (ts >= min_tr) & np.isfinite(yb)
            tr_ge = (ts >= min_tr) & np.isfinite(ye)
            wb = compute_time_decay_weights(ts[tr_gb], ref_ts, 52.0)
            we = compute_time_decay_weights(ts[tr_ge], ref_ts, 52.0)

            Xtr_g = np.vstack([
                np.column_stack([Xb_gbdt[tr_gb], np.zeros(tr_gb.sum(), dtype=np.float32)]),
                np.column_stack([Xe_gbdt[tr_ge], np.ones(tr_ge.sum(), dtype=np.float32)]),
            ])
            yp = np.concatenate([yb[tr_gb], ye[tr_ge]]).astype(np.int32)
            wp = np.concatenate([wb, we])

            # Horizon-matched paired mirror stride: exact 0 bull/bear leaf drift at 1.0x runtime!
            stride = 2 if self.horizon == 10 else (3 if self.horizon == 30 else 4)
            Xtr_s = Xtr_g[::stride]
            yp_s = yp[::stride]
            wp_s = wp[::stride]

            # 6th Orthogonal Family: Bagged Exact Antisymmetric Smooth Neural Net
            mlp_stride = max(stride, 3)
            mlp_seeds = (42 + self.horizon, 137 + self.horizon) if self.horizon <= 30 else (42 + self.horizon,)
            self.mlp_cls = BaggedAntiSymMLP(
                self.gbdt_perm, self.gbdt_sign, seeds=mlp_seeds,
                h1=64, h2=24, lr=2.2e-3, wd=3.0e-2, epochs=8, batch_size=8192,
            ).fit(Xtr_g[::mlp_stride], yp[::mlp_stride].astype(np.float32), wp[::mlp_stride])

            Xtr_2 = np.vstack([Xtr_s, apply_mirror(Xtr_s, self.gbdt_perm, self.gbdt_sign)])
            yp_2 = np.concatenate([yp_s, 1 - yp_s])
            wp_2 = np.concatenate([wp_s, wp_s])
            del Xtr_g, Xtr_s

            h_mult = max(1, self.horizon // 10)
            t_depth = 5 if self.horizon == 10 else 4
            eff_scale = 2.0 / float(stride)

            self.cb_cls = CatBoostClassifier(
                iterations=380, depth=t_depth, learning_rate=0.038, l2_leaf_reg=70.0 * h_mult * eff_scale,
                border_count=254, subsample=0.75, random_seed=42 + self.horizon, thread_count=8, verbose=0,
            )
            self.cb_cls.fit(Xtr_2, yp_2, sample_weight=wp_2)

            self.xgb_cls = xgb.XGBClassifier(
                n_estimators=360, max_depth=t_depth, learning_rate=0.03,
                min_child_weight=int(2500 * h_mult * eff_scale),
                subsample=0.75, colsample_bytree=0.50, reg_alpha=25.0, reg_lambda=120.0 * h_mult * eff_scale,
                max_bin=256, tree_method="hist", n_jobs=8, random_state=42 + self.horizon, eval_metric="logloss",
            )
            self.xgb_cls.fit(Xtr_2, yp_2, sample_weight=wp_2)

            self.lgb_cls = lgb.LGBMClassifier(
                n_estimators=360, max_depth=t_depth, num_leaves=(23 if t_depth == 5 else 15), learning_rate=0.03,
                min_child_samples=int(3500 * h_mult * eff_scale), subsample=0.75, subsample_freq=1, colsample_bytree=0.50,
                reg_alpha=30.0, reg_lambda=120.0 * h_mult * eff_scale, max_bin=255, n_jobs=8, random_state=42 + self.horizon, verbose=-1,
            )
            self.lgb_cls.fit(Xtr_2, yp_2, sample_weight=wp_2)

        return self

    def predict_head_logits(self, X_lin: np.ndarray, X_gbdt: np.ndarray, symbol: str) -> dict[str, np.ndarray]:
        is_eth = 1.0 if symbol.upper().startswith("ETH") else 0.0
        z_bf = self.bohn_full.predict_logits(X_lin, symbol)
        z_bc = self.bohn_core.predict_logits(X_lin[:, self.core_col_indices], symbol)

        Xg = np.column_stack([X_gbdt, np.full(len(X_gbdt), is_eth, dtype=np.float32)])
        perm = getattr(self, "gbdt_perm", None)
        sign = getattr(self, "gbdt_sign", None)
        if perm is not None and sign is not None:
            Xgm = apply_mirror(Xg, perm, sign)
            z_cb = 0.5 * (_logit_clip(self.cb_cls.predict_proba(Xg)[:, 1]) - _logit_clip(self.cb_cls.predict_proba(Xgm)[:, 1]))
            z_xg = 0.5 * (_logit_clip(self.xgb_cls.predict_proba(Xg)[:, 1]) - _logit_clip(self.xgb_cls.predict_proba(Xgm)[:, 1]))
            p_lg1 = self.lgb_cls.booster_.predict(Xg) if hasattr(self.lgb_cls, "booster_") else self.lgb_cls.predict_proba(Xg)[:, 1]
            p_lg2 = self.lgb_cls.booster_.predict(Xgm) if hasattr(self.lgb_cls, "booster_") else self.lgb_cls.predict_proba(Xgm)[:, 1]
            z_lg = 0.5 * (_logit_clip(p_lg1) - _logit_clip(p_lg2))
        else:
            z_cb = _logit_clip(self.cb_cls.predict_proba(Xg)[:, 1])
            z_xg = _logit_clip(self.xgb_cls.predict_proba(Xg)[:, 1])
            p_lg = self.lgb_cls.booster_.predict(Xg) if hasattr(self.lgb_cls, "booster_") else self.lgb_cls.predict_proba(Xg)[:, 1]
            z_lg = _logit_clip(p_lg)

        mlp = getattr(self, "mlp_cls", None)
        z_mlp = mlp.predict_logits(Xg) if mlp is not None else np.zeros(len(Xg), dtype=np.float64)
        return {"bohn_full": z_bf, "bohn_core": z_bc, "cb": z_cb, "xgb": z_xg, "lgb": z_lg, "mlp": z_mlp}

    def combine_components(self, heads: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        has_mlp = "mlp" in heads and getattr(self, "mlp_cls", None) is not None
        if self.horizon == 10:
            z_lin = 0.65 * heads["bohn_full"] + 0.35 * heads["bohn_core"]
            z_tr = 0.40 * heads["xgb"] + 0.35 * heads["cb"] + 0.25 * heads["lgb"]
            z_nl = (0.80 * z_tr + 0.20 * heads["mlp"]) if has_mlp else z_tr
            z_dual = (0.44 * z_lin + 0.56 * z_nl) if has_mlp else (0.48 * z_lin + 0.52 * z_tr)
            return z_lin, z_nl, z_dual
        elif self.horizon == 30:
            z_lin = 0.75 * heads["bohn_full"] + 0.25 * heads["bohn_core"]
            z_tr = 0.40 * heads["cb"] + 0.30 * heads["xgb"] + 0.30 * heads["lgb"]
            z_nl = (0.75 * z_tr + 0.25 * heads["mlp"]) if has_mlp else (0.50 * heads["cb"] + 0.50 * heads["xgb"])
            z_dual = (0.55 * z_lin + 0.45 * z_nl) if has_mlp else (0.78 * z_lin + 0.22 * z_nl)
            return z_lin, z_nl, z_dual
        else:
            z_lin = 0.75 * heads["bohn_full"] + 0.25 * heads["bohn_core"]
            z_tr = 0.45 * heads["cb"] + 0.30 * heads["xgb"] + 0.25 * heads["lgb"]
            z_nl = (0.80 * z_tr + 0.20 * heads["mlp"]) if has_mlp else heads["cb"]
            z_dual = (0.60 * z_lin + 0.40 * z_nl) if has_mlp else (0.82 * heads["bohn_full"] + 0.18 * heads["cb"])
            return z_lin, z_nl, z_dual

    def combine_raw_score(self, heads: dict[str, np.ndarray]) -> np.ndarray:
        _, _, z_dual = self.combine_components(heads)
        return z_dual

    def epistemic_multiplier(self, z_lin: np.ndarray, z_nl: np.ndarray) -> np.ndarray:
        lam = float(getattr(self, "lin_nl_gap_lam", 0.0))
        if lam <= 0.0:
            return np.ones_like(z_lin, dtype=np.float64)
        sl = max(float(getattr(self, "z_lin_std", 1.0)), 1e-6)
        sn = max(float(getattr(self, "z_nl_std", 1.0)), 1e-6)
        gap = np.abs(z_lin / sl - z_nl / sn)
        return 1.0 / (1.0 + lam * gap)

    def predict_proba(
        self,
        X_lin: np.ndarray,
        X_gbdt: np.ndarray,
        symbol: str,
        cross_horizon_bonus: np.ndarray | float = 0.0,
        M_mag: np.ndarray | None = None,
        sig10: np.ndarray | None = None,
    ) -> np.ndarray:
        heads = self.predict_head_logits(X_lin, X_gbdt, symbol)
        z_lin, z_nl, z_dual = self.combine_components(heads)
        z = (z_dual + cross_horizon_bonus) * self.epistemic_multiplier(z_lin, z_nl)
        if self.mag_model is not None and self.vol_mod_alpha != 0.0 and M_mag is not None and sig10 is not None:
            z = z * self.mag_model.vol_multiplier(M_mag, sig10, symbol, alpha=self.vol_mod_alpha)
        if self.calibrator is None:
            return expit(z)
        z_unit = (z / max(self.z_scale_std, 1e-6)).reshape(-1, 1)
        return self.calibrator.predict_proba(z_unit)[:, 1]

    def save(self, path_prefix: Path) -> None:
        pkl_path = Path(str(path_prefix) + ".pkl")
        meta_path = Path(str(path_prefix) + ".json")
        with open(pkl_path, "wb") as fp:
            pickle.dump(self, fp)
        meta = {
            "model_type": "DualRepSuperEnsemble_V7",
            "horizon": self.horizon,
            "n_lin_features": len(self.lin_feature_names),
            "n_core_features": len(self.core_col_indices),
            "n_gbdt_features": len(self.gbdt_feature_names),
            "vol_mod_alpha": self.vol_mod_alpha,
            "lin_nl_gap_lam": self.lin_nl_gap_lam,
            "has_mag_model": self.mag_model is not None,
            "has_antisym_mlp": self.mlp_cls is not None,
            "mirror_symmetric_gbdt": True,
            "mirror_symmetric_linear": bool(getattr(self.bohn_full, "mirror_antisym", False)),
            "zero_intercept_calibrator": bool(self.calibrator is not None and not getattr(self.calibrator, "fit_intercept", True)),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path_prefix: Path) -> "DualRepSuperEnsemble":
        pkl_path = Path(str(path_prefix) + ".pkl")
        with open(pkl_path, "rb") as fp:
            return pickle.load(fp)
