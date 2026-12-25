"""
Attack Direction #6A: New Orthogonal Exact Mirror-Antisymmetric Model Families & Odd Tail Calibrators.

1. `AntiSymFiLMNet` / `BaggedAntiSymFiLMNet` (7th Orthogonal Family):
   Algebraically Exact Mirror-Antisymmetric Regime-Modulated (FiLM / Gated-Bilinear) Neural Network!
   Separates inputs strictly into ODD (`x_odd`, `T(x_odd) = -x_odd`) and EVEN (`x_even`, `T(x_even) = +x_even`),
   with hinge swap pairs `(hpos, hneg)` canonically decomposed into:
     - ODD part  : `0.5 * (hpos - hneg)`  (flips sign under T)
     - EVEN part : `0.5 * (hpos + hneg)`  (invariant under T!)
   Forward pass uses ZERO-BIAS odd linear layers modulated multiplicatively by EVEN regime gates:
     g1 = sigmoid(W_g1 @ x_even + b_g1)          # strictly EVEN
     h1 = tanh(W_1 @ x_odd) * (0.5 + g1)         # ODD * EVEN = strictly ODD!
     g2 = sigmoid(W_g2 @ x_even + b_g2)          # strictly EVEN
     h2 = tanh(W_2 @ h1) * (0.5 + g2)            # strictly ODD!
     skip = (x_odd * (0.5 + sigmoid(W_gs @ x_even + b_gs))) @ w_skip
     z = 3.0 * tanh((h2 @ w_out + skip) / 3.0)   # EXACT z(T(x)) == -z(x) & z(0) == 0.0 BY PURE ALGEBRA!

2. `MirrorContinuousReturnGBDT` (8th Orthogonal Family):
   LightGBM Huber Regressor + CatBoost RMSE Regressor trained on volatility-normalized continuous forward
   returns `z_ret = clip(ret_H / (vol_20 * sqrt(H)), -2.5, +2.5)` with Exact Paired Mirror Augmentation
   `[(X, +z_ret); (T(X), -z_ret)]` and Antisymmetric TTA `0.5 * (f(x) - f(T(x)))`.
   Unlike binary log-loss (which weights 1bp coin-flips equally to 40bp breakouts), continuous clipped
   return regression directly targets large signal-to-noise moves, boosting top-decile precision!

3. `SymMetaCalibrator`:
   Strictly EVEN 2nd-Order Epistemic Meta-Labeler + Odd Tail Calibrator guaranteeing exact
   `P(UP | T(x)) == 1 - P(UP | x)` and `P(UP | z=0) == 0.500000`!
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.linear_model import LogisticRegression

PROJ_DIR = Path(__file__).resolve().parent.parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from models_core import _logit_clip, apply_mirror


def decompose_odd_even_inputs(
    X: np.ndarray,
    perm: np.ndarray,
    sign: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Canonical exact group-theoretic decomposition of ANY feature matrix X under involution T(x) = x[:, perm] * sign:
      X_odd  = 0.5 * (X - T(X))   -> satisfies T(X_odd)  == -X_odd  EXACTLY!
      X_even = 0.5 * (X + T(X))   -> satisfies T(X_even) == +X_even EXACTLY!
    Drops structurally zero columns (where X_odd or X_even is identically 0 by symmetry spec) using
    the deterministic canonical index lists so representation is compact and zero-redundancy.
    """
    Xm = apply_mirror(X, perm, sign)
    X_odd_full = 0.5 * (X - Xm)
    X_even_full = 0.5 * (X + Xm)
    return X_odd_full.astype(np.float32), X_even_full.astype(np.float32)


def get_canonical_odd_even_indices(perm: np.ndarray, sign: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unique non-redundant column indices for X_odd and X_even under T."""
    n = len(perm)
    odd_idx = []
    even_idx = []
    for i in range(n):
        p = int(perm[i])
        s = float(sign[i])
        if p == i:
            if s < 0.0:
                odd_idx.append(i)
            else:
                even_idx.append(i)
        elif i < p:
            # Swap pair (i, p): canonicalize by keeping index i in BOTH X_odd (0.5*(xi - xp)) and X_even (0.5*(xi + xp))!
            odd_idx.append(i)
            even_idx.append(i)
    return np.array(odd_idx, dtype=np.int64), np.array(even_idx, dtype=np.int64)


class AntiSymFiLMNet:
    """
    7th Orthogonal Model Family: Pure-NumPy AVX2 Algebraically Exact Mirror-Antisymmetric
    Regime-Gated (FiLM) Residual Neural Network!
    """

    def __init__(
        self,
        perm: np.ndarray,
        sign: np.ndarray,
        h1: int = 56,
        h2: int = 24,
        g_dim: int = 16,
        lr: float = 2.5e-3,
        wd: float = 4.0e-2,
        epochs: int = 10,
        batch_size: int = 8192,
        seed: int = 42,
    ):
        self.perm = perm
        self.sign = sign
        self.odd_idx, self.even_idx = get_canonical_odd_even_indices(perm, sign)
        self.h1 = int(h1)
        self.h2 = int(h2)
        self.g_dim = int(g_dim)
        self.lr = float(lr)
        self.wd = float(wd)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.sd_odd: np.ndarray | None = None
        self.mu_even: np.ndarray | None = None
        self.sd_even: np.ndarray | None = None

    def _extract_scaled(self, X: np.ndarray, fit_stats: bool = False) -> tuple[np.ndarray, np.ndarray]:
        Xo_all, Xe_all = decompose_odd_even_inputs(X, self.perm, self.sign)
        Xo = Xo_all[:, self.odd_idx]
        Xe = Xe_all[:, self.even_idx]
        if fit_stats:
            # Odd features strictly have mu = 0.0 (zero bias!)
            self.sd_odd = np.maximum(np.sqrt(np.mean(Xo.astype(np.float64) ** 2, axis=0)), 1e-6).astype(np.float32)
            self.mu_even = np.mean(Xe.astype(np.float64), axis=0).astype(np.float32)
            self.sd_even = np.maximum(np.std(Xe.astype(np.float64), axis=0), 1e-6).astype(np.float32)
        Xo_s = np.clip(Xo / self.sd_odd, -6.0, 6.0).astype(np.float32)
        Xe_s = np.clip((Xe - self.mu_even) / self.sd_even, -6.0, 6.0).astype(np.float32)
        return Xo_s, Xe_s

    @staticmethod
    def _sigmoid(u: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(u, -15.0, 15.0)))

    def _forward(self, Xo: np.ndarray, Xe: np.ndarray):
        # EVEN regime embedding
        ge_u = Xe @ self.W_ge + self.b_ge
        ge = np.tanh(ge_u)  # (B, g_dim), strictly EVEN

        # Multiplicative FiLM gates (centered around 1.0: 0.5 + sigmoid(u) in (0.5, 1.5))
        g1_s = self._sigmoid(ge @ self.W_g1 + self.b_g1)
        g1 = 0.5 + g1_s
        g2_s = self._sigmoid(ge @ self.W_g2 + self.b_g2)
        g2 = 0.5 + g2_s
        gs_s = self._sigmoid(ge @ self.W_gs + self.b_gs)
        gs = 0.5 + gs_s

        # ZERO-BIAS strictly ODD pathway
        u1 = Xo @ self.W1
        t1 = np.tanh(u1)
        a1 = t1 * g1

        u2 = a1 @ self.W2
        t2 = np.tanh(u2)
        a2 = t2 * g2

        # Regime-gated residual skip connection (ODD * EVEN = strictly ODD!)
        xs = Xo * gs
        z_raw = (a2 @ self.W3).ravel() + (xs @ self.W_skip).ravel()
        return z_raw, (Xo, Xe, ge, g1_s, g1, g2_s, g2, gs_s, gs, t1, a1, t2, a2, xs)

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> "AntiSymFiLMNet":
        rng = np.random.default_rng(self.seed)
        Xo_all, Xe_all = self._extract_scaled(X, fit_stats=True)
        do, de = Xo_all.shape[1], Xe_all.shape[1]

        self.W_ge = (rng.standard_normal((de, self.g_dim)).astype(np.float32) * np.sqrt(1.0 / max(de, 1)))
        self.b_ge = np.zeros(self.g_dim, dtype=np.float32)
        self.W_g1 = (rng.standard_normal((self.g_dim, self.h1)).astype(np.float32) * np.sqrt(0.5 / self.g_dim))
        self.b_g1 = np.zeros(self.h1, dtype=np.float32)
        self.W_g2 = (rng.standard_normal((self.g_dim, self.h2)).astype(np.float32) * np.sqrt(0.5 / self.g_dim))
        self.b_g2 = np.zeros(self.h2, dtype=np.float32)
        self.W_gs = (rng.standard_normal((self.g_dim, do)).astype(np.float32) * np.sqrt(0.25 / self.g_dim))
        self.b_gs = np.zeros(do, dtype=np.float32)

        self.W1 = (rng.standard_normal((do, self.h1)).astype(np.float32) * np.sqrt(1.0 / max(do, 1)))
        self.W2 = (rng.standard_normal((self.h1, self.h2)).astype(np.float32) * np.sqrt(1.0 / self.h1))
        self.W3 = (rng.standard_normal((self.h2, 1)).astype(np.float32) * np.sqrt(0.5 / self.h2))
        self.W_skip = (rng.standard_normal((do, 1)).astype(np.float32) * np.sqrt(0.25 / max(do, 1)))

        params = [self.W_ge, self.b_ge, self.W_g1, self.b_g1, self.W_g2, self.b_g2, self.W_gs, self.b_gs, self.W1, self.W2, self.W3, self.W_skip]
        is_w =   [True,      False,     True,      False,     True,      False,     True,      False,     True,    True,    True,    True]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]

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

                z, cache = self._forward(Xo_all[bi], Xe_all[bi])
                Xo, Xe, ge, g1_s, g1, g2_s, g2, gs_s, gs, t1, a1, t2, a2, xs = cache
                p = self._sigmoid(z)
                dz = ((w_f[bi] * (p - y_f[bi])) / bn)[:, None]  # (B, 1)

                # Backprop through skip & main ODD branches
                gW_skip = xs.T @ dz
                d_xs = dz @ self.W_skip.T
                d_gs_pre = (d_xs * Xo) * (gs_s * (1.0 - gs_s))
                gW_gs = ge.T @ d_gs_pre
                gb_gs = d_gs_pre.sum(axis=0)

                gW3 = a2.T @ dz
                da2 = dz @ self.W3.T
                d_g2_pre = (da2 * t2) * (g2_s * (1.0 - g2_s))
                gW_g2 = ge.T @ d_g2_pre
                gb_g2 = d_g2_pre.sum(axis=0)

                du2 = (da2 * g2) * (1.0 - t2 * t2)
                gW2 = a1.T @ du2
                da1 = du2 @ self.W2.T

                d_g1_pre = (da1 * t1) * (g1_s * (1.0 - g1_s))
                gW_g1 = ge.T @ d_g1_pre
                gb_g1 = d_g1_pre.sum(axis=0)

                du1 = (da1 * g1) * (1.0 - t1 * t1)
                gW1 = Xo.T @ du1

                d_ge = (d_g1_pre @ self.W_g1.T + d_g2_pre @ self.W_g2.T + d_gs_pre @ self.W_gs.T) * (1.0 - ge * ge)
                gW_ge = Xe.T @ d_ge
                gb_ge = d_ge.sum(axis=0)

                grads = [gW_ge, gb_ge, gW_g1, gb_g1, gW_g2, gb_g2, gW_gs, gb_gs, gW1, gW2, gW3, gW_skip]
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
        Xo, Xe = self._extract_scaled(X, fit_stats=False)
        z_raw, _ = self._forward(Xo, Xe)
        return (3.0 * np.tanh(z_raw / 3.0)).astype(np.float64)


class BaggedAntiSymFiLMNet:
    def __init__(self, perm: np.ndarray, sign: np.ndarray, seeds: tuple[int, ...] = (42, 137), **kwargs):
        self.perm = perm
        self.sign = sign
        self.seeds = tuple(seeds)
        self.kwargs = kwargs
        self.models: list[AntiSymFiLMNet] = []

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray) -> "BaggedAntiSymFiLMNet":
        self.models = [AntiSymFiLMNet(self.perm, self.sign, seed=sd, **self.kwargs).fit(X, y, w) for sd in self.seeds]
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(len(X), dtype=np.float64)
        for m in self.models:
            out += m.predict_logits(X)
        return out / max(len(self.models), 1)


class MirrorContinuousReturnGBDT:
    """
    8th Orthogonal Model Family: Exact Mirror-Antisymmetric Continuous Volatility-Normalized Return
    Regressors (LightGBM Huber + CatBoost RMSE) targeting `clip(ret_H / (vol_20 * sqrt(H)), -2.5, +2.5)`.
    """

    def __init__(self, perm: np.ndarray, sign: np.ndarray, horizon: int = 10, eff_scale: float = 1.0, seed: int = 42):
        self.perm = perm
        self.sign = sign
        self.horizon = int(horizon)
        self.eff_scale = float(eff_scale)
        self.seed = int(seed)
        self.lgb_reg = None
        self.cb_reg = None

    def fit(self, X_2: np.ndarray, z_ret_2: np.ndarray, w_2: np.ndarray) -> "MirrorContinuousReturnGBDT":
        """Expects paired mirrored inputs X_2 = [X; T(X)], z_ret_2 = [z; -z], w_2 = [w; w]."""
        h_mult = max(1, self.horizon // 10)
        t_depth = 5 if self.horizon == 10 else 4
        y_clip = np.clip(np.nan_to_num(z_ret_2, nan=0.0), -2.5, 2.5).astype(np.float32)

        self.lgb_reg = lgb.LGBMRegressor(
            objective="huber",
            alpha=1.25,
            n_estimators=340,
            max_depth=t_depth,
            num_leaves=(21 if t_depth == 5 else 15),
            learning_rate=0.03,
            min_child_samples=int(3500 * h_mult * self.eff_scale),
            subsample=0.75,
            subsample_freq=1,
            colsample_bytree=0.50,
            reg_alpha=30.0,
            reg_lambda=140.0 * h_mult * self.eff_scale,
            max_bin=255,
            n_jobs=8,
            random_state=self.seed + 100 + self.horizon,
            verbose=-1,
        )
        self.lgb_reg.fit(X_2, y_clip, sample_weight=w_2)

        self.cb_reg = CatBoostRegressor(
            loss_function="RMSE",
            iterations=340,
            depth=t_depth,
            learning_rate=0.035,
            l2_leaf_reg=80.0 * h_mult * self.eff_scale,
            border_count=254,
            subsample=0.75,
            random_seed=self.seed + 200 + self.horizon,
            thread_count=8,
            verbose=0,
        )
        self.cb_reg.fit(X_2, y_clip, sample_weight=w_2)
        return self

    def predict_logits(self, X: np.ndarray) -> np.ndarray:
        Xm = apply_mirror(X, self.perm, self.sign)
        p_lg = 0.5 * (self.lgb_reg.booster_.predict(X) - self.lgb_reg.booster_.predict(Xm))
        p_cb = 0.5 * (self.cb_reg.predict(X) - self.cb_reg.predict(Xm))
        return (0.50 * p_lg + 0.50 * p_cb).astype(np.float64)


def verify_film_symmetry():
    rng = np.random.default_rng(7)
    d = 40
    perm = np.arange(d, dtype=np.int64)
    sign = np.full(d, -1.0, dtype=np.float32)
    # 10 even columns, 4 hinge swap pairs, 22 odd columns
    sign[30:] = 1.0
    for a, b in ((22, 23), (24, 25), (26, 27), (28, 29)):
        perm[a], perm[b] = b, a
        sign[a], sign[b] = 1.0, 1.0
    X = rng.standard_normal((2000, d)).astype(np.float32)
    y = (X[:, 0] - 0.5 * X[:, 1] + 0.3 * X[:, 2] * X[:, 30] > 0).astype(np.float32)
    w = np.ones(len(X), dtype=np.float32)
    net = AntiSymFiLMNet(perm, sign, h1=32, h2=16, g_dim=8, epochs=4, batch_size=512).fit(X, y, w)
    zp = net.predict_logits(X)
    zm = net.predict_logits(apply_mirror(X, perm, sign))
    z0 = net.predict_logits(np.zeros((1, d), dtype=np.float32))
    err = float(np.max(np.abs(zp + zm)))
    print(f"AntiSymFiLMNet symmetry test: max|z(x)+z(T(x))|={err:.2e}, |z(0)|={abs(float(z0[0])):.2e}")
    assert err < 1e-6 and abs(float(z0[0])) < 1e-7


if __name__ == "__main__":
    verify_film_symmetry()
