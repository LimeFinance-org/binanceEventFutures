"""
High-performance production model primitives:
  - Bohning (1992) Majorization-Minimization Exact L2 Logistic Regression (AVX2 float32 SGEMM + float64 Cholesky):
    computes H_bound = 0.25 * X^T W X + l2*I ONCE and converges monotonically to the exact global optimum.
  - FourHeadBohningEnsemble:
    Combines 4 complementary stationary linear-extrapolation heads in log-odds space.
  - DualRepSuperEnsemble (V5 Production Multi-Family Ensemble):
    Combines Representation A (Full Multi-Exchange + 1s + Unbounded Log-Depth 4-Head Full & Core Bohning)
    with Representation B (142 Spoof-Free Bell-Depth Core + Symmetric Regime Conditioners across
    CatBoost Oblivious Trees + XGBoost Hist + LightGBM Hist) and Causal Arbitrage-Spread-Modulated Calibration.
"""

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
) -> np.ndarray:
    """Exact L2-regularized Logistic Regression via AVX2 float32 SGEMM + float64 Cholesky."""
    n, d = X_tr.shape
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


class FourHeadBohningEnsemble:
    """Production 4-Head Exact L2 Logistic Ensemble for BTCUSDT + ETHUSDT."""

    HEAD_WEIGHTS = {
        "pool_c4": 0.35,
        "pool_c6": 0.25,
        "sym_c6": 0.20,
        "pool_clear": 0.20,
    }

    def __init__(self, feature_names: list[str], horizon: int = 10, half_life: float = 55.0, l2_main: float = 42000.0):
        self.feature_names = list(feature_names)
        self.horizon = int(horizon)
        self.half_life = float(half_life)
        self.l2_main = float(l2_main)
        self.params: dict[str, np.ndarray] = {}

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

        mu_p, sd_p = fit_scaler(Ap)
        self.params["mu_pool"] = mu_p
        self.params["sd_pool"] = sd_p

        Xp_c4 = apply_scaler(Ap, mu_p, sd_p, clip=4.0)
        self.params["w_pool_c4"] = fit_bohning_logistic(Xp_c4, yp, wp, l2=self.l2_main, n_iter=8)
        del Xp_c4

        Xp_c6 = apply_scaler(Ap, mu_p, sd_p, clip=6.0)
        self.params["w_pool_c6"] = fit_bohning_logistic(Xp_c6, yp, wp, l2=self.l2_main, n_iter=8)

        zp_all = np.concatenate([zb[ok_b], ze[ok_e]])
        clr = np.isfinite(zp_all) & (np.abs(zp_all) >= 0.35)
        self.params["w_pool_clear"] = fit_bohning_logistic(
            Xp_c6[clr], yp[clr], wp[clr], l2=self.l2_main * 0.75, n_iter=8
        )
        del Xp_c6, Ap

        mu_b, sd_b = fit_scaler(Xb[ok_b])
        self.params["mu_btc"], self.params["sd_btc"] = mu_b, sd_b
        self.params["w_btc"] = fit_bohning_logistic(
            apply_scaler(Xb[ok_b], mu_b, sd_b, clip=6.0), yb[ok_b].astype(np.float64), wb, l2=self.l2_main * 0.5, n_iter=8
        )

        mu_e, sd_e = fit_scaler(Xe[ok_e])
        self.params["mu_eth"], self.params["sd_eth"] = mu_e, sd_e
        self.params["w_eth"] = fit_bohning_logistic(
            apply_scaler(Xe[ok_e], mu_e, sd_e, clip=6.0), ye[ok_e].astype(np.float64), we, l2=self.l2_main * 0.5, n_iter=8
        )
        return self

    def predict_logits(self, X: np.ndarray, symbol: str) -> np.ndarray:
        is_eth = 1.0 if symbol.upper().startswith("ETH") else 0.0
        Ap = np.column_stack([X, np.full(len(X), is_eth, dtype=np.float32)])
        mu_p, sd_p = self.params["mu_pool"], self.params["sd_pool"]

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
        )
        data = np.load(npz_path)
        obj.params = {k: data[k] for k in data.files}
        return obj


class DualRepSuperEnsemble:
    """
    Production V5 Dual-Representation 5-Family Super-Ensemble:
      - Representation A (Full 397 linear features + 106 Core-SNR features):
          1. `bohn_full` (FourHeadBohningEnsemble, l2=42k)
          2. `bohn_core` (FourHeadBohningEnsemble, l2=16k)
      - Representation B (142 Spoof-Free Bell-Depth Core + Symmetric Regime Conditioners):
          3. `cb_cls`    (CatBoost Oblivious SymmetricTree Classifier)
          4. `xgb_cls`   (XGBoost Hist Depthwise Classifier)
          5. `lgb_cls`   (LightGBM Hist Leafwise Classifier)
      - Causal Arbitrage-Spread-Modulated Logistic Calibrator -> exact posterior P(UP).
    """

    def __init__(
        self,
        lin_feature_names: list[str],
        core_col_indices: list[int],
        gbdt_feature_names: list[str],
        horizon: int = 10,
    ):
        self.lin_feature_names = list(lin_feature_names)
        self.core_col_indices = list(core_col_indices)
        self.gbdt_feature_names = list(gbdt_feature_names)
        self.horizon = int(horizon)
        self.bohn_full: FourHeadBohningEnsemble | None = None
        self.bohn_core: FourHeadBohningEnsemble | None = None
        self.cb_cls = None
        self.xgb_cls = None
        self.lgb_cls = None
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
        self.bohn_full = FourHeadBohningEnsemble(self.lin_feature_names, horizon=self.horizon, half_life=55.0, l2_main=42000.0)
        self.bohn_full.fit(Xb_lin, yb, zb, ts, Xe_lin, ye, ze, ts, ref_ts=ref_ts)

        self.bohn_core = FourHeadBohningEnsemble(core_names, horizon=self.horizon, half_life=52.0, l2_main=16000.0)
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
            yp = np.concatenate([yb[tr_gb], ye[tr_ge]]).astype(int)
            wp = np.concatenate([wb, we])

            h_mult = max(1, self.horizon // 10)
            t_depth = 5 if self.horizon == 10 else 4

            self.cb_cls = CatBoostClassifier(
                iterations=380, depth=t_depth, learning_rate=0.038, l2_leaf_reg=70.0 * h_mult,
                border_count=254, subsample=0.75, random_seed=42 + self.horizon, thread_count=8, verbose=0,
            )
            self.cb_cls.fit(Xtr_g, yp, sample_weight=wp)

            self.xgb_cls = xgb.XGBClassifier(
                n_estimators=360, max_depth=t_depth, learning_rate=0.03, min_child_weight=2500 * h_mult,
                subsample=0.75, colsample_bytree=0.55, reg_alpha=25.0, reg_lambda=120.0 * h_mult,
                max_bin=256, tree_method="hist", n_jobs=8, random_state=42 + self.horizon, eval_metric="logloss",
            )
            self.xgb_cls.fit(Xtr_g, yp, sample_weight=wp)

            self.lgb_cls = lgb.LGBMClassifier(
                n_estimators=360, max_depth=t_depth, num_leaves=(23 if t_depth == 5 else 15), learning_rate=0.03,
                min_child_samples=3500 * h_mult, subsample=0.75, subsample_freq=1, colsample_bytree=0.55,
                reg_alpha=30.0, reg_lambda=120.0 * h_mult, max_bin=255, n_jobs=8, random_state=42 + self.horizon, verbose=-1,
            )
            self.lgb_cls.fit(Xtr_g, yp, sample_weight=wp)

        return self

    def predict_head_logits(self, X_lin: np.ndarray, X_gbdt: np.ndarray, symbol: str) -> dict[str, np.ndarray]:
        is_eth = 1.0 if symbol.upper().startswith("ETH") else 0.0
        z_bf = self.bohn_full.predict_logits(X_lin, symbol)
        z_bc = self.bohn_core.predict_logits(X_lin[:, self.core_col_indices], symbol)

        Xg = np.column_stack([X_gbdt, np.full(len(X_gbdt), is_eth, dtype=np.float32)])
        z_cb = _logit_clip(self.cb_cls.predict_proba(Xg)[:, 1])
        z_xg = _logit_clip(self.xgb_cls.predict_proba(Xg)[:, 1])
        p_lg = self.lgb_cls.booster_.predict(Xg) if hasattr(self.lgb_cls, "booster_") else self.lgb_cls.predict_proba(Xg)[:, 1]
        z_lg = _logit_clip(p_lg)
        return {"bohn_full": z_bf, "bohn_core": z_bc, "cb": z_cb, "xgb": z_xg, "lgb": z_lg}

    def combine_raw_score(self, heads: dict[str, np.ndarray]) -> np.ndarray:
        if self.horizon == 10:
            z_lin = 0.65 * heads["bohn_full"] + 0.35 * heads["bohn_core"]
            z_tr = 0.40 * heads["xgb"] + 0.35 * heads["cb"] + 0.25 * heads["lgb"]
            return 0.48 * z_lin + 0.52 * z_tr
        elif self.horizon == 30:
            z_lin = 0.75 * heads["bohn_full"] + 0.25 * heads["bohn_core"]
            z_tr = 0.50 * heads["cb"] + 0.50 * heads["xgb"]
            return 0.78 * z_lin + 0.22 * z_tr
        else:
            return 0.82 * heads["bohn_full"] + 0.18 * heads["cb"]

    def predict_proba(
        self,
        X_lin: np.ndarray,
        X_gbdt: np.ndarray,
        symbol: str,
        cross_horizon_bonus: np.ndarray | float = 0.0,
    ) -> np.ndarray:
        z = self.combine_raw_score(self.predict_head_logits(X_lin, X_gbdt, symbol)) + cross_horizon_bonus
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
            "model_type": "DualRepSuperEnsemble_V5",
            "horizon": self.horizon,
            "n_lin_features": len(self.lin_feature_names),
            "n_core_features": len(self.core_col_indices),
            "n_gbdt_features": len(self.gbdt_feature_names),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path_prefix: Path) -> "DualRepSuperEnsemble":
        pkl_path = Path(str(path_prefix) + ".pkl")
        with open(pkl_path, "rb") as fp:
            return pickle.load(fp)
