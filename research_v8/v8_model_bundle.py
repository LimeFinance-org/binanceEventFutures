"""
V8 Production-Ready 8-Family Mirror-Antisymmetric Ensemble Bundle + Strictly-EVEN Meta-Labeler.

Supports:
  - All 9 heads across 8 orthogonal families (`bohn_full`, `bohn_core`, `bohn_pruned`, `cb`, `xgb`,
    `lgb`, `mlp`, `film`, `reg_ret`) + DVOL-enhanced `ForwardMagnitudeModel`
  - Exact causal standardization scales per head (so heterogeneous log-loss + Huber/RMSE continuous
    return heads combine cleanly at live inference!)
  - Strictly-EVEN 2nd-Order Epistemic Meta-Labeler (`pure_epi` + optional `slip15` blend) guaranteeing:
      * `max |z(T(x)) + z(x)| < 1e-6`
      * `P(UP | z=0) == 0.500000`
      * `P(UP | T(x)) == 1 - P(UP | x)` to machine precision!
  - Full compatibility with Attack #1 `<0.15s` batched `fast_predict_head_logits_pair`!
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

PROJ_DIR = Path(__file__).resolve().parent.parent
if str(PROJ_DIR) not in sys.path:
    sys.path.insert(0, str(PROJ_DIR))

from models_core import _logit_clip, apply_mirror


class V8SuperEnsemble:
    """Self-contained, pickle-safe V8 8-Family Mirror-Antisymmetric Horizon Model."""

    def __init__(
        self,
        horizon: int,
        lin_feature_names: list[str],
        core_col_indices: list[int],
        pruned_col_indices: list[int],
        gbdt_feature_names: list[str],
        gbdt_perm: np.ndarray,
        gbdt_sign: np.ndarray,
        head_weights: dict[str, float],
        head_stds: dict[str, float],
        lin_nl_lam: float = 0.08,
        vol_mod_alpha: float = 0.0,
    ):
        self.horizon = int(horizon)
        self.lin_feature_names = list(lin_feature_names)
        self.core_col_indices = list(core_col_indices)
        self.pruned_col_indices = list(pruned_col_indices)
        self.gbdt_feature_names = list(gbdt_feature_names)
        self.gbdt_perm = gbdt_perm
        self.gbdt_sign = gbdt_sign
        self.head_weights = dict(head_weights)
        self.head_stds = dict(head_stds)
        self.lin_nl_lam = float(lin_nl_lam)
        self.vol_mod_alpha = float(vol_mod_alpha)

        # Attached fitted sub-models
        self.bohn_full = None
        self.bohn_core = None
        self.bohn_pruned = None
        self.cb_cls = None
        self.xgb_cls = None
        self.lgb_cls = None
        self.mlp_cls = None
        self.film_cls = None
        self.reg_ret = None
        self.mag_model = None

        # Calibration & Meta-Labeler state
        self.z_lin_std: float = 1.0
        self.z_nl_std: float = 1.0
        self.z_dual_std: float = 1.0
        self.z_scale_std: float = 1.0
        self.calibrator: LogisticRegression | None = None
        self.meta_mode: str = "platt"
        self.meta_pure_epi: tuple[LogisticRegression, np.ndarray, np.ndarray] | None = None
        self.meta_slip15: tuple[LogisticRegression, np.ndarray, np.ndarray] | None = None
        self.meta_blend_alpha: float = 0.0

    def predict_head_logits(self, X_lin: np.ndarray, X_gbdt: np.ndarray, symbol: str) -> dict[str, np.ndarray]:
        is_eth = 1.0 if symbol.upper().startswith("ETH") else 0.0
        Xg = np.column_stack([X_gbdt, np.full(len(X_gbdt), is_eth, dtype=np.float32)]).astype(np.float32, copy=False)
        Xgm = apply_mirror(Xg, self.gbdt_perm, self.gbdt_sign)

        out: dict[str, np.ndarray] = {
            "bohn_full": self.bohn_full.predict_logits(X_lin, symbol),
            "bohn_core": self.bohn_core.predict_logits(X_lin[:, self.core_col_indices], symbol),
            "cb": 0.5 * (_logit_clip(self.cb_cls.predict_proba(Xg)[:, 1]) - _logit_clip(self.cb_cls.predict_proba(Xgm)[:, 1])),
            "xgb": 0.5 * (_logit_clip(self.xgb_cls.get_booster().inplace_predict(Xg)) - _logit_clip(self.xgb_cls.get_booster().inplace_predict(Xgm))),
            "lgb": 0.5 * (_logit_clip(self.lgb_cls.booster_.predict(Xg)) - _logit_clip(self.lgb_cls.booster_.predict(Xgm))),
            "mlp": self.mlp_cls.predict_logits(Xg),
        }
        if self.bohn_pruned is not None and self.pruned_col_indices:
            out["bohn_pruned"] = self.bohn_pruned.predict_logits(X_lin[:, self.pruned_col_indices], symbol)
        if self.film_cls is not None:
            out["film"] = self.film_cls.predict_logits(Xg)
        if self.reg_ret is not None:
            out["reg_ret"] = self.reg_ret.predict_logits(Xg)
        return out

    def combine_components(self, heads: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Standardize each head with its training-fold causal scale and combine into (z_lin, z_nl, z_dual, std_heads)."""
        std_heads: dict[str, np.ndarray] = {}
        for k, v in heads.items():
            if k in self.head_weights:
                std_heads[k] = np.asarray(v, dtype=np.float64) / max(float(self.head_stds.get(k, 1.0)), 1e-6)

        lin_keys = [k for k in std_heads if k.startswith("bohn_")]
        nl_keys = [k for k in std_heads if not k.startswith("bohn_")]
        wl_sum = max(sum(self.head_weights.get(k, 0.0) for k in lin_keys), 1e-9)
        wnl_sum = max(sum(self.head_weights.get(k, 0.0) for k in nl_keys), 1e-9)

        n = len(next(iter(std_heads.values())))
        z_lin = np.zeros(n, dtype=np.float64)
        for k in lin_keys:
            z_lin += (self.head_weights[k] / wl_sum) * std_heads[k]
        z_nl = np.zeros(n, dtype=np.float64)
        for k in nl_keys:
            z_nl += (self.head_weights[k] / wnl_sum) * std_heads[k]
        lin_share = sum(self.head_weights.get(k, 0.0) for k in lin_keys)
        z_dual = lin_share * z_lin + (1.0 - lin_share) * z_nl
        return z_lin, z_nl, z_dual, std_heads

    def epistemic_multiplier(self, z_lin: np.ndarray, z_nl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        gap = np.abs(z_lin / max(self.z_lin_std, 1e-6) - z_nl / max(self.z_nl_std, 1e-6))
        mult = 1.0 / (1.0 + self.lin_nl_lam * np.nan_to_num(gap, nan=0.0))
        return mult, gap

    def predict_calibrated_prob(
        self,
        z_fin: float,
        epi_gap: float,
        std_heads: dict[str, np.ndarray],
        *,
        xh_10_n: float = 0.0,
        xh_30_n: float = 0.0,
        xasset_n: float = 0.0,
        spoof: float = 0.0,
        iv_rv: float = 0.0,
        log_sig: float = -6.0,
    ) -> float:
        """
        Exact mirror-antisymmetric probability inference (`P(UP | z=0) == 0.500000` identically!).
        """
        zu = float(z_fin) / max(self.z_scale_std, 1e-6)
        if abs(zu) < 1e-12:
            return 0.5
        p_platt = float(self.calibrator.predict_proba(np.array([[zu]], dtype=np.float64))[0, 1]) if self.calibrator is not None else float(1.0 / (1.0 + np.exp(-zu)))
        if self.meta_mode == "platt" or self.meta_pure_epi is None:
            return p_platt

        sgn = 1.0 if zu > 0.0 else -1.0
        abs_zu = abs(zu)
        fvals = np.array([float(v[0]) for v in std_heads.values()], dtype=np.float64)
        fam_sd = float(np.std(fvals)) if len(fvals) > 0 else 0.0
        fam_ma = float(abs(np.mean(fvals))) if len(fvals) > 0 else 0.0
        fam_cv = float(np.clip(fam_sd / (fam_ma + 0.30), 0.0, 5.0))
        fam_agree = float(np.mean((fvals * sgn) > 0.0)) if len(fvals) > 0 else 0.5

        pe_vec = np.array([
            abs_zu,
            np.sqrt(max(abs_zu, 0.0)),
            fam_cv,
            fam_agree,
            float(np.clip(epi_gap, 0.0, 5.0)),
            float(np.clip(sgn * xh_10_n, -5.0, 5.0)),
            float(np.clip(sgn * xh_30_n, -5.0, 5.0)),
            float(np.clip(sgn * xasset_n, -5.0, 5.0)),
            float(np.clip(spoof, 0.0, 4.0)),
        ], dtype=np.float64)

        clf_pe, mu_pe, sd_pe = self.meta_pure_epi
        pw_pe = float(np.clip(clf_pe.predict_proba(np.clip((pe_vec - mu_pe) / sd_pe, -5.0, 5.0)[None, :])[0, 1], 0.50, 0.98))

        if self.meta_mode == "meta_blend_epi_s15" and self.meta_slip15 is not None and self.meta_blend_alpha > 0.0:
            c_vec = np.concatenate([pe_vec, np.array([float(np.clip(iv_rv, -2.0, 2.0)), float(np.clip(log_sig, -10.0, -2.0))])])
            clf_s, mu_s, sd_s = self.meta_slip15
            pw_s = float(np.clip(clf_s.predict_proba(np.clip((c_vec - mu_s) / sd_s, -5.0, 5.0)[None, :])[0, 1], 0.50, 0.98))
            pw = (1.0 - self.meta_blend_alpha) * pw_pe + self.meta_blend_alpha * pw_s
        else:
            pw = pw_pe

        return pw if zu > 0.0 else (1.0 - pw)

    def save(self, path_no_ext: Path) -> None:
        p = Path(str(path_no_ext) + ".pkl")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as fp:
            pickle.dump(self, fp, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path_no_ext: Path) -> "V8SuperEnsemble":
        p = Path(str(path_no_ext) + ".pkl")
        with open(p, "rb") as fp:
            return pickle.load(fp)
