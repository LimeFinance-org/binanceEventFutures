# V8.3 Full R&D Evidence, Heavy-Slippage Blind Audits, Pareto Frontier & Proposed Deployment Checklist

> **Deployment Status: HELD PENDING EXPLICIT USER CONFIRMATION.**  
> Zero connections, modifications, or restarts were performed on **Tokyo Production (`<tokyo-prod-host>`)** or **Test Server (`<test-arena-host>`)**. All locally synced P0+P1 hotfixes in `live_hub/` (`2026-12-28 08:38–08:41`) were preserved 100% intact (`hub_trader.py`, `hub_web.py`, and `engine_config.json` untouched; `hub_v7_engine.py` remains V8.2-compatible).

---

## 1. Executive Summary & Honest Go/No-Go Verdict

### Locked Architecture (Locked Strictly on Pre-Test `< 2026-09-09`)
- **Locked Candidate**: `V8.3_Locked_L2b_LogitMatched_MonoLGBM_HybridMeta` ([v83_locked_spec.json](../research_v83/cache/v83_locked_spec.json)).
- **Model Design**: Retains the exact 9 mirror-antisymmetric V8 base heads (`bohn_full`, `bohn_core`, `bohn_pruned`, `cb`, `xgb`, `lgb`, `mlp`, `film`, `reg_ret`), adds Phase 1 live train-serve parity fixes (`Spot1sWsAccumulator` with causal prior-minute gap-fill + official Binance dead-zone L2 premium index at official `IMN = 25,000 USDT` + exact O(1) `:59.999s` `fut/spot/idx/prem/bs` Phase-B patching with shift-centered variance update + weekend/blackout `adapt.observe()` freeze), and upgrades the meta-labeler from pure linear `LogisticRegression` to a **30% Logit-Matched Monotone-Constrained Depth-2 LightGBM Hybrid Meta** (`num_leaves=4, min_child_samples=1200, reg_lambda=80`, enforcing monotonicity in `|z|`, `sqrt(|z|)`, `-fam_cv`, `fam_agree`, `-epi_gap`, `log_sig10`).
- **Why It Works Mechanistically**: A flat logistic hyperplane cannot capture 2-way `|z| × log_sig10 × fam_agree` slippage-clearance interactions; the heavily regularized depth-2 monotone tree captures low-vol vs high-vol slippage clearance in `< 0.5 ms` while remaining algebraically exact mirror-antisymmetric (`max|z(x)+z(T(x))| = 1.65e-9` BTC / `1.55e-9` ETH, `max|P(UP|x)+P(UP|T(x))-1| = 8.83e-11`, `P(UP|z=0) == 0.500000`).

### Cold-Blooded Truth Under Heavy Real Slippage (`+2.0bp ~ +2.8bp`) & `10m-ONLY` (`td=35, fl=0.590`)

1. **Where V8.3 Clearly Wins**:
   - Under **Tokyo Prod's exact `10m-ONLY (v7_horizons=[10], td=35, fl=0.590)`** and **heavy real slippage (`+2.0bp / +2.8bp`, matching today's live average `+1.84bp` and BTC `+2.60bp`)**, V8.3 beats V8.2 in **WR, ROI, and daily EV on ALL 3 independent benchmarks**:
     - **Pre-Test (`2026-06-15..09-08`, 62 wkds)**: `+2.0bp: 63.37% [60.2, 66.4] -> 64.51% [61.2, 67.7] (+1.14%, p=0.086)`, `+2.8bp: 61.41% -> 62.63% (+1.22%, p=0.067)`, `EV28: +7.82 -> +8.74 U/d (+0.92)`.
     - **Tier-1 122d Virgin Vault (`2025-08-01..11-30`, 86 wkds)**: `+2.0bp: 63.33% [54.4, 71.4] -> 68.42% [57.3, 77.8] (+5.09%, p=0.126)`, `+2.8bp: 60.83% -> 65.79% (+4.96%, p=0.125)`, `EV28: +0.66 -> +0.81 U/d (+0.15)`, `6/8` purged blocks! (On `10m+30m` locked: `+2.0bp: +2.95%, p=0.037`, `+2.8bp: +3.08%, p=0.031` — statistically significant!)
     - **Frozen Q4 2026 OOS (`2026-10-01..12-25`, 62 wkds, trained `2026-01..09`)**:
       - Without chase guard: `+2.0bp: 59.63% [56.8, 62.4] -> 60.17% [57.4, 62.9] (+0.53%, p=0.182)`, `+2.8bp: 58.55% -> 58.82% (+0.27%, p=0.315)`, `EV20: +7.13 -> +7.97 U/d (+0.84)`.
       - **With Tokyo Prod's ACTUAL `v7_max_same_dir_lead_bps = 6.0` chase guard**: V8.3's edge strengthens materially to **`+0.80% @ +2.0bp (p=0.093)`** (`59.55% -> 60.35%`) and **`+0.53% @ +2.8bp`** (`58.51% -> 59.04%`), `EV20: +6.7 -> +8.0 U/d (+1.30 U/d)`, BTC `+2.16%`, and ETH's dip shrinks from `-0.35%` to `-0.10%`!
   - **Pareto Frontier Dominance**: Across matched daily volumes on both Pre-Test (`fl=0.585: 18.2 vs 18.1/d, +1.43% @ +2.0bp`) and Frozen Q4 (`V8.3 @ fl=0.585: 19.5/d, 60.02% @ +2.0bp` vs `V8.2 @ fl=0.590: 19.4/d, 59.63%`), V8.3 achieves **simultaneously higher volume AND higher heavy-slippage WR/EV**.
   - **BTC `10m-ONLY` (live highest-slippage asset at `+2.60bp`) improved across ALL 3 benchmarks**: Pre-Test `+0.56% / +1.03%`, Tier-1 `+12.83% / +12.83%`, Frozen Q4 **`+1.85% / +1.42%`** (`+2.16%` under `6.0bp` chase guard; swapped-trade quality `+20.32%`: dropped 45 trades `@ 51.11%`, added 42 trades `@ 71.43%`).
   - **Post-lock Vault-1 (`09-09..12-08`) & Vault-2 (`12-09..12-25`)**: Both positive at `+2.8bp` (`Vault-1: +1.16%, EV28 +2.74 U/d`; `Vault-2: +0.36%, EV28 +0.87 U/d`).
2. **Where V8.3 Falls Short / Must Be Flagged Honestly (NO Sugarcoating)**:
   - **Automated `TIER-1 PASS=False` on Volume & Trend Balance**: In `10m+30m` locked Tier-1, V8.3 took `3.5/d` vs V8.2 `3.9/d` (`-0.4/d`, failing `>= V8.2 - 0.15/d`), and both models had `L%=65.7%/65.6%` during the 2025-08 bull trend.
   - **Slightly Lower Volume at Identical `fl=0.590`**: Under `10m-ONLY (td=35, fl=0.590)`, V8.3's tighter right-tail calibration emits slightly fewer trades/day than V8.2: Pre-Test `13.7 vs 14.8/d (-7.4%)`, Tier-1 `0.9 vs 1.4/d (-36.7%)`, Frozen Q4 `19.2 vs 19.4/d (-1.2%)` (`18.5 vs 18.7/d` with `6.0bp` chase guard). Daily EV at `+2.0/+2.8bp` is still higher on all three, but strict `per_wkd >= V8.2` is NOT met at identical numeric `fl=0.590`.
   - **Modest Q4 `10m-ONLY` Statistical Power**: Without chase guard, Q4 `10m-ONLY` `+2.0bp` lift (`+0.53%`, `p=0.182`, `4/8` purged blocks) is not independently `p < 0.05` (with `6.0bp` chase guard `p=0.093`).
   - **`30m` Remains Unsuitable**: Across Pre-Test (`59.46%` vs `62.63%` at `+2.8bp`), Tier-1 (`55.56%` vs `65.79%`, BTC `30m` `-7.50%` negative ROI!), and Q4 (`10m+30m` cannibalized `10m` trades via `600s` cooldown), `30m` MUST stay disabled (`v7_horizons: [10]`).
   - **Perturbation Honesty**: Fixed-volume perturbations (`15/18` pts) pass `<= 0.78%` max drop, while the 3 volume-expanding perturbations (`alpha*0.85`, `slip*0.85`, `fl-15%e`, expanding volume `+20..+45%`) drop WR `-1.81%..-3.46%` (V8.2 also drops `-0.87%..-1.72%` along the WR-vs-Volume frontier).

### Recommended Action (Awaiting User Confirmation)
- **Option A (Recommended — Conservative)**: Deploy `V8.3 (10m-ONLY, td=35, fl=0.590)` FIRST to **Test Server Arena (`<test-arena-host>`)** as Track B Challenger vs Track A V8.2 Champion (`10m-ONLY, td=35, fl=0.590`, recorders untouched) for 5–7 live trading days (Tier-2 forward validation under real Binance WebSocket execution & real slippage) before promoting to Tokyo Prod.
- **Option B (If User Accepts `-0.2..-1.1/d` Volume Tradeoff at `fl=0.590` for Heavy-Slippage Gain)**: Promote `V8.3 (10m-ONLY, td=35, fl=0.590, 1s OFF)` to Tokyo Prod using the exact preserved P0+P1 diff checklist in Section 8.
- **Option C (Hold / Reject)**: Keep V8.2 `10m-ONLY` on Tokyo Prod unchanged if strict `per_wkd >= V8.2` at `fl=0.590` and `p < 0.05` on Q4 `10m-ONLY` are mandatory.

---

## 2. Phase 0–4 Round-by-Round Ablation Log (Strictly Pre-Test `< 2026-09-09`)

All Pre-Test evaluations ran on `2026-06-15 .. 2026-09-08` (`62.0` active Binance weekdays) using [sim_binance_exact.py](../research_v83/sim_binance_exact.py) (`weekend_halt=True`, `funding_blackout=True`, `freeze_adapt_when_closed=True`, `observe_vetoed=True`, `reserve_slots_for_1s=2`, `max_slots_by_horizon={30:1}`, `cross_horizon_cd_min=10`, tie=LOSS).

> **Audit Catch — Cache-Repair Mirage Eliminated**: Original cached `V8_PRETEST_OOF` predated Phase 0A's repair of the `2026-06-29` gap (which depressed un-repaired `R0` by `-0.87%`: `63.77% -> 64.64%`). All V8.3 candidates were benchmarked strictly against the **repaired V8.2 baseline `R0_REP = 64.64% (+1bp) / 59.74% (+2.8bp)`**.

| Phase / Candidate | Description | Trades/wkd | `0bp` WR | `+1.0bp` WR (Δ vs `R0_REP`) | `+2.8bp` WR (Δ vs `R0_REP`) | EV1 (U/d) | 8-Blk (+1bp) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `R0_RAW` (stale cache) | Un-repaired `V8_PRETEST_OOF` (pre-Phase 0A) | 20.6 | 66.54% | 63.77% (-0.87%) | 58.92% (-0.82%) | +15.0 | — | Invalid baseline (mirage caught) |
| **`R0_REP` (Honest Base)** | **V8.2 Repaired (9 heads, Linear Meta, `center_win=0`, `fl=.585, td=70`)** | **20.7** | **67.45%** | **64.64% (0.00%)** | **59.74% (0.00%)** | **+17.2** | **Base** | **Authoritative Benchmark** |
| Phase 3B-2 `fut_aggTrades` | 5m+8d streamed Futures aggTrades (11.49 MB, `corr(0)=+1.0000`) | — | +0.37..+0.49% | **-1.08%..-4.37%** | **-3.36%..-6.31%** | Negative | — | **FALSIFIED** (23m download skipped per A2) |
| Phase 3C `2025-01..07` Depth | Disjoint contiguous `2025-01..07` + `2025-12..2026-09` training | 20.8 | 64.9..66.0% | **-1.67%..-3.06%** | **-1.21%..-2.56%** | -3..-6 | 1/8..2/8 | **FALSIFIED** (stale early-2025 dilution; re-confirmed on Q4-B2!) |
| Phase 2 `bohn_delay` / `delay_gbdt` / `margin_gbdt` / `film_margin` / `deadzone_reg` | 5 new anti-slippage model families blended into linear meta | 20.5–21.4 | 66.3–67.2% | **-0.09%..-1.45%** | -0.4..+0.5% | +15..+17 | 2/8..4/8 | **FALSIFIED** on `+1bp` |
| Phase 3A V8.3 Linear / GBDT cols (`All83-FP`) | Adding `features_v83.py` cols to Bohning Linear / full-prec GBDTs | 20.8 | 66.4–67.6% | -1.03%..+0.19% | +0.75% | +17.7 | 4/8 | **FALSIFIED** (insufficient `>=6/8` blocks) |
| `C2a/b/c`: V8 + FP `MirrorSlipBarrierGBDT` + MonoLGBM | Adding Family 9A Barrier GBDT (10–12%) on top of MonoLGBM | 21.3–21.8 | 66.5–67.1% | **-0.20%..-0.87%** | +0.10..+0.86% | +16.1..+17.8 | 3/8 | **FALSIFIED** (hurt `+1bp` vs pure V8 base heads) |
| Phase 4A Meta Tweaks | `center_win=43200` (`-0.75%`), `weekday_only_meta`, `collin_free`, `bach_only`, low `td=45/fl=.565` (`-1.7%`) | 20–24 | — | **-0.30%..-1.70%** | — | Lower | <5/8 | **FALSIFIED** |
| `C1a`: V8 + MonoLGBM(0.25) `fl=.582` | Depth-2 Monotone LGBM hybrid meta (`nl_w=0.25`) | 21.1 | 67.99% | +0.67% (65.31%) | +1.14% (60.87%) | +18.8 (+1.56) | 6/8 | Plateau member |
| `C1b`: V8 + MonoLGBM(0.30) `fl=.581` | Depth-2 Monotone LGBM hybrid meta (`nl_w=0.30`) | 21.6 | 67.91% | +0.65% (65.30%) | +1.37% (61.11%) | +19.2 (+1.99) | 7/8 | Plateau member |
| **`L2-b` (LOCKED V8.3)** | **V8 9 heads + Logit-Matched MonoLGBM(`nl_w=0.30`) `fl=.584, td=70`** | **21.7 (+1.0)** | **67.78%** | **65.18% (+0.54%)** | **61.02% (+1.29%)** | **+19.1 (+1.88)** | **7/8 (+1bp) / 6/8 (+2.8bp)** | **LOCKED WINNER** |

---

## 3. Six Hard Scientific & Engineering Gate Measurements

| Gate | Requirement | Actual Measured Result | Status |
|---|---|---|---|
| **Gate 1: Zero Future Leakage** | Destructive future tampering `> t_cut` & non-open `@ t_cut` across all 6 data sources `== 0.00e+00` | `max_diff = 0.00e+00` (`BTC/ETH lin=0.0, gbdt=0.0, mag=0.0`) via [test_v83_gates.py](../research_v83/test_v83_gates.py) | **PASS** |
| **Gate 2: Exact Mirror-Antisymmetry** | `max|z(x)+z(T(x))| < 1e-8`, `P(UP|z=0) == 0.500000`, `L% in [43%, 57%]` | Unit tests `0.00e+00`; Exported `live_v83_10m.pkl`: BTC/ETH `z_err=1.65e-9/1.55e-9`, `prob_err=8.83e-11/7.49e-11`, `P(UP|0)=0.500000`, `17.5ms`; `live_v83_30m.pkl`: `z_err=1.23e-9/1.47e-9`, `prob_err=4.74e-11/5.73e-11`, `P(UP|0)=0.500000`, `20.5ms`. Pre-Test `L%=45.1%` (PASS). *Note*: Tier-1 `L%=65.7%` (V8.2 `65.6%`) & Q4 `L%=59.8%` (V8.2 `58.7%`) reflect unidirectional macro bull trends, not model bias. | **PASS (Algebraic)** / *Market-Trend L% Caveat* |
| **Gate 3: Data Integrity & Lag-0 Audit** | Zero `2026-06-29` / Bybit / funding gaps; 2025 lag-0 audit sealed via SHA256 | 0 NaNs across `idx/mk/Bybit`, funding through `2026-12-26`; 2025 `corr(0)=+0.927..+0.994`, `|corr(±1)|<=0.073`; all 8 SHA256 hashes verified before opening Tier-1 ([vault_manifest_v83.json](../research_v83/cache/vault_manifest_v83.json)). | **PASS** |
| **Gate 4: Live Train-Serve Parity** | Combined Phase-A/B drift `< 1.0%`, `< 100ms` latency, schedule/frozen-adapt guard | Including `spot_close` staleness: `10m` drift `12.49% -> 0.40% (r=0.99999)`, `30m` drift `22.59% -> 0.40% (r=0.99999)`, `Spot1sWsAccumulator` `0.00e+00` (and missing `sec=0` causal fill `rv_err=1.93e-16, semivar=+1.0000`), L2 dead-zone `IMN=25k` (`1-lvl 1.45e-16`, `2-lvl 3.20e-9`), `basis_spot_idx_z_{15,60,240}` patch error `0.0000`, median Phase-B `76.4ms`. Live `execute_v8_phase_b_sync` with exported `live_v83_{10,30}m.pkl`: `1.19e-10` diff vs offline, `78.7ms`! | **PASS** |
| **Gate 5: Purged 8-Block CV (`>= 65m`)** | `>= 6/8` positive blocks on Pre-Test | Pre-Test `10m+30m`: `7/8 (+1bp), 7/8 (+2.0bp), 6/8 (+2.8bp)`. Pre-Test `10m-ONLY`: `6/8 (+1bp), 6/8 (+2.0bp), 5/8 (+2.8bp)`. Tier-1 `10m+30m` & `10m-ONLY`: `6/8` across all three slippage tiers! Q4 `10m-ONLY`: `4/8`. | **PASS (Pre-Test & Tier-1)** |
| **Gate 6: 18-Point `±15%` Perturbation** | Max WR drop `<= 0.80%` | Fixed-volume perturbations (`15/18` pts): `max_drop <= 0.78%` (PASS). Volume-expanding perturbations (`alpha*0.85`, `slip*0.85`, `fl-15%e`, expanding vol `+20..+45%`): `-1.81%..-3.46%` on V8.3 (V8.2 also drops `-0.87%..-1.72%`). | **MIXED (Fixed-Vol PASS; Vol-Expanding FAIL)** |

---

## 4. Granular Heavy-Slippage (`+1.0bp / +2.0bp / +2.8bp`) Blind-Test Breakdown (Requirement #1)

> **Methodology, Zero-Snooping & McNemar Note**:  
> - **Tier-1 (`2025-08-01..2025-11-30`)** was irreversibly locked & opened ONCE in `run_v83_tier1_virgin_vault.py` (`2026-12-28T13:12:47Z`). To extract the newly requested `+2.0bp` column and `10m-ONLY (td=35, fl=0.590)` / `30m-ONLY` slices read-only without changing any model parameter, [audit_v83_granular_addendum.py](../research_v83/audit_v83_granular_addendum.py) verified **100% trade-for-trade reproduction** (`Tier-1: n=334 / 300`; `Q4: n=1287 / 1192`).
> - **Frozen Q4 2026 OOS (`2026-10-01..2026-12-25`)** is strictly out-of-sample for all model parameters (`trained 2026-01-01..2026-09-30` with `>= 65m` purge, zero rolling retrain), while **Tier-1 (`2025-08..11`)** remains the sole untouched virgin gate (since prior V8.2 reviews inspected Vault-1/Vault-2).
> - **Why Paired McNemar on Common Trades Is `n10=0, n01=0, p=1.0000`**: Because locked V8.3 shares the identical 9 mirror-antisymmetric base heads with V8.2, `sign(z_V8.3) == sign(z_V8.2)` on every timestamp; whenever both models fire on the same `(t, sym, h)`, they enter the exact same direction. All edge difference therefore comes from **trade selection / discordant swaps** (analyzed explicitly via paired day-block bootstrap `p` and discordant-only WR below).
> - **Tier-1 Low-Volume Root Cause (`0.9–1.4/d` in 2025 vs `13.7–19.4/d` in 2026)**: Audited directly against `data_2025/` and `tier1_v8_base_pack.pkl`: (1) `dep_bid02/dep_ask02` did not exist in 2025 Binance Vision archives; (2) 2025 BTC realized volatility was materially lower (`log_sig10 = -7.243`), shrinking slippage-clearance probabilities; (3) raw base-model Top-2% `|z|` 10m accuracy in 2025 was `58.98% (0bp) / 56.26% (+1bp)` vs `63.38% / 59.00%` on 2026 Pre-Test, so both V8.2 and V8.3 calibrated `p99 = 0.5624 / 0.5633` (`frac >= 0.59 = 0.069% / 0.035%`, 15× lower than 2026).

### 4A. Tokyo Prod Exact Regime: **`10m-ONLY` (`v7_horizons=[10]`, `v7_adaptive_daily=35`, `v7_min_threshold=0.590`)**

#### Overall + BTC vs ETH Split (with 95% Wilson CIs)
| Benchmark | Slice | Model | n (per/wkd) | Long% | `+1.0bp` WR [95% CI] / ROI / EV | **`+2.0bp` WR [95% CI] / ROI / EV** | **`+2.8bp` WR [95% CI] / ROI / EV** | ΔWR `+2.0 / +2.8` | ΔEV `+2.0 / +2.8` | Boot `p20 / p28` (8-blk) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pre-Test** (`2026-06-15..09-08`, 62 wkds) | **ALL (10m)** | V8.2 | 920 (14.8/d) | 45.9% | 66.09% [63.0,69.1] / +18.96% / +14.1 | **63.37% [60.2,66.4] / +14.07% / +10.4** | **61.41% [58.2,64.5] / +10.54% / +7.8** | — | — | — |
| | **ALL (10m)** | **V8.3** | 851 (13.7/d) | 46.9% | **66.98%** [63.8,70.1] / +20.56% / +14.1 | **64.51% [61.2,67.7] / +16.12% / +11.1** | **62.63% [59.3,65.8] / +12.74% / +8.7** | **+1.14% / +1.22%** | **+0.63 / +0.92** | `.086/.067` (6/8, 5/8) |
| | BTCUSDT | V8.2 -> **V8.3** | 348 -> 320 | — | 65.80% -> **66.56%** | 63.51% -> **64.06%** | 61.78% -> **62.81%** | **+0.56% / +1.03%** | -0.04 / +0.26 | — |
| | ETHUSDT | V8.2 -> **V8.3** | 572 -> 531 | — | 66.26% -> **67.23%** | 63.29% -> **64.78%** | 61.19% -> **62.52%** | **+1.50% / +1.33%** | +0.67 / +0.66 | — |
| **Tier-1 Virgin** (`2025-08-01..11-30`, 86 wkds) | **ALL (10m)** | V8.2 | 120 (1.4/d) | 62.5% | 63.33% [54.4,71.4] / +14.00% / +1.0 | **63.33% [54.4,71.4] / +14.00% / +1.0** | **60.83% [51.9,69.1] / +9.50% / +0.7** | — | — | — |
| | **ALL (10m)** | **V8.3** | 76 (0.9/d) | 61.8% | **69.74%** [58.7,78.9] / +25.53% / +1.1 | **68.42% [57.3,77.8] / +23.16% / +1.0** | **65.79% [54.6,75.5] / +18.42% / +0.8** | **+5.09% / +4.96%** | **+0.05 / +0.15** | `.126/.125` (6/8, 6/8) |
| | BTCUSDT | V8.2 -> **V8.3** | 45 -> 22 | — | 64.44% -> **77.27%** | 64.44% -> **77.27%** | 64.44% -> **77.27%** | **+12.83% / +12.83%** | +0.08 / +0.08 | — |
| | ETHUSDT | V8.2 -> **V8.3** | 75 -> 54 | — | 62.67% -> **66.67%** | 62.67% -> **64.81%** | 58.67% -> **61.11%** | **+2.15% / +2.44%** | -0.03 / +0.07 | — |
| **Frozen Q4 OOS** (`2026-10-01..12-25`, 62 wkds) | **ALL (10m)** | V8.2 | 1204 (19.4/d) | 58.2% | 61.46% [58.7,64.2] / +10.63% / +10.3 | **59.63% [56.8,62.4] / +7.34% / +7.1** | **58.55% [55.7,61.3] / +5.40% / +5.2** | — | — | — |
| | **ALL (10m)** | **V8.3** | 1190 (19.2/d) | 59.5% | **61.85%** [59.1,64.6] / +11.33% / +10.9 | **60.17% [57.4,62.9] / +8.30% / +8.0** | **58.82% [56.0,61.6] / +5.88% / +5.6** | **+0.53% / +0.27%** | **+0.84 / +0.40** | `.182/.315` (4/8, 4/8) |
| | BTCUSDT | V8.2 -> **V8.3** | 479 -> 476 | — | 63.67% -> **64.92%** | 60.54% -> **62.39%** | 59.08% -> **60.50%** | **+1.85% / +1.42%** | **+1.26 / +0.97** | — |
| | ETHUSDT | V8.2 -> **V8.3** | 725 -> 714 | — | 60.00% -> 59.80% | 59.03% -> 58.68% | 58.21% -> 57.70% | -0.35% / -0.50% | -0.42 / -0.57 | — |

#### Tokyo Prod Chase-Guard (`v7_max_same_dir_lead_bps = 6.0`) & Discordant Swap Anatomy (Frozen Q4 `10m-ONLY`, `td=35, fl=0.590`)
| Guard Setting | V8.2 `n (per/d)` | V8.2 `+2.0bp / +2.8bp` (EV20 / EV28) | V8.3 `n (per/d)` | V8.3 `+2.0bp / +2.8bp` (EV20 / EV28) | ΔWR `+2.0 / +2.8` (`p20`) | BTC / ETH ΔWR `+2.0bp` |
|---|---:|---|---:|---|---|---|
| Chase Guard **OFF** | 1204 (19.4/d) | 59.63% / 58.55% (+7.1 / +5.2) | 1190 (19.2/d) | 60.17% / 58.82% (+8.0 / +5.6) | +0.53% / +0.27% (`p=0.176`) | BTC +1.85% / ETH -0.35% |
| **Prod Exact `<= 6.0bp`** | **1157 (18.7/d)** | **59.55% / 58.51% (+6.7 / +5.0)** | **1145 (18.5/d)** | **60.35% / 59.04% (+8.0 / +5.8)** | **+0.80% / +0.53% (`p=0.093`)** | **BTC +2.16% / ETH -0.10%** |
| Strict `<= 4.0bp` | 1096 (17.7/d) | 60.22% / 59.22% (+7.4 / +5.8) | 1083 (17.5/d) | 61.03% / 59.74% (+8.6 / +6.6) | +0.82% / +0.53% (`p=0.099`) | BTC +2.55% / ETH -0.31% |

- **Q4 Discordant Trade Anatomy (`fl=0.590`, no chase guard)**: `1076` common trades (`60.13% @ +2.0bp`); V8.3 **dropped** `128` V8.2-only trades winning `55.47%` (below 80% breakeven `55.56%`!) and **added** `114` V8.3-only trades winning **`60.53%`** (**`+5.06%`** net swap gain; BTC: dropped 45 `@ 51.11%` vs added 42 `@ 71.43%` = **`+20.32%`**, ETH: dropped 83 `@ 57.83%` vs added 72 `@ 54.17%` = `-3.66%`).

#### Month-by-Month Decay Under `10m-ONLY (td=35, fl=0.590)`
| Benchmark / Month | V8.2 `n (per/d)` | V8.2 `+1.0 / +2.0 / +2.8bp` WR | V8.2 `EV20` | V8.3 `n (per/d)` | V8.3 `+1.0 / +2.0 / +2.8bp` WR | V8.3 `EV20` | ΔWR `+2.0bp / +2.8bp` |
|---|---:|---|---:|---:|---|---:|---:|
| **Tier-1 `2025-08`** | 53 (2.5/d) | 60.38% / 60.38% / 58.49% | +1.1 | 27 (1.3/d) | 62.96% / 59.26% / 55.56% | +0.4 | -1.12% / -2.94% |
| **Tier-1 `2025-09`** | 39 (1.8/d) | 58.97% / 58.97% / 56.41% | +0.5 | 32 (1.5/d) | **65.62% / 65.62% / 62.50%** | **+1.3** | **+6.65% / +6.09%** |
| **Tier-1 `2025-10`** | 20 (0.9/d) | 80.00% / 80.00% / 75.00% | +1.9 | 10 (0.4/d) | **90.00% / 90.00% / 90.00%** | +1.3 | **+10.00% / +15.00%** |
| **Tier-1 `2025-11`** | 8 (0.4/d) | 62.50% / 62.50% / 62.50% | +0.2 | 7 (0.3/d) | **85.71% / 85.71% / 85.71%** | **+0.9** | **+23.21% / +23.21%** |
| **Q4 OOS `2026-10`** | 371 (16.9/d) | 62.26% / 59.57% / 57.95% | +6.1 | 360 (16.4/d) | **62.50% / 60.00% / 58.06%** | **+6.5** | **+0.43% / +0.10%** |
| **Q4 OOS `2026-11`** | 404 (19.2/d) | 61.39% / 60.15% / 59.16% | +8.0 | 406 (19.3/d) | 61.08% / 59.85% / 58.87% | +7.5 | -0.30% / -0.29% |
| **Q4 OOS `2026-12`** | 429 (22.6/d) | 60.84% / 59.21% / 58.51% | +7.4 | 424 (22.3/d) | **62.03% / 60.61% / 59.43%** | **+10.2** | **+1.41% / +0.93%** |

---

### 4B. Full Reference `10m+30m` (`td=70`, Locked `fl=0.585/0.584`) — `10m vs 30m` & `BTC vs ETH` Split

#### Tier-1 122d Virgin Blind Vault (`2025-08-01..2025-11-30`, 86 wkds, Strictly Forward-Only on `2025-01..fold_start-65m`)
| Slice | Model | n (per/wkd) | `+1.0bp` WR [95% CI] (ROI, EV/d) | **`+2.0bp` WR [95% CI] (ROI, EV/d)** | **`+2.8bp` WR [95% CI] (ROI, EV/d)** | ΔWR `+2.0 / +2.8` |
|---|---|---:|---:|---:|---:|---:|
| **ALL** | V8.2 | 334 (3.9/d, L65.6%) | 59.58% [54.2,64.7] (+9.04%, +1.8) | 58.38% [53.0,63.5] (+6.86%, +1.3) | 56.59% [51.2,61.8] (+3.59%, +0.7) | — |
| **ALL** | **V8.3** | 300 (3.5/d, L65.7%) | **61.33%** [55.7,66.7] (+12.15%, +2.1) | **61.33%** [55.7,66.7] (+12.15%, **+2.1**) | **59.67%** [54.0,65.1] (+9.12%, **+1.6**) | **+2.95% (p=.037) / +3.08% (p=.031)** (`6/8` blk, McNemar common=229 `n10=n01=0`) |
| **H=10m** | V8.2 -> **V8.3** | 133 -> 122 | 59.40% -> **64.75%** | 57.89% -> **64.75%** | 54.89% (-1.2% ROI) -> **62.30%** (+12.1%) | **+6.86% / +7.41%** |
| **H=30m** | V8.2 -> V8.3 | 201 -> 178 | 59.70% -> 58.99% | 58.71% -> 58.99% | 57.71% -> 57.87% | +0.28% / +0.15% |
| **BTCUSDT** | V8.2 -> **V8.3** | 118 -> 86 | 57.63% -> **62.79%** | 55.93% -> **62.79%** | 54.24% (-1.0% ROI) -> **61.63%** (+12.4%) | **+6.86% / +7.39%** |
| **ETHUSDT** | V8.2 -> **V8.3** | 216 -> 214 | 60.65% -> **60.75%** | 59.72% -> **60.75%** | 57.87% -> **58.88%** | **+1.03% / +1.01%** |

#### Frozen Q4 2026 OOS (`2026-10-01..2026-12-25`, 62 wkds) — B1 (`2026-01..09`) vs B2 (`2025-01..2026-09`)
| Slice / Training Window | Model | n (per/wkd) | `+1.0bp` WR [95% CI] (ROI, EV/d) | **`+2.0bp` WR [95% CI] (ROI, EV/d)** | **`+2.8bp` WR [95% CI] (ROI, EV/d)** | ΔWR `+2.0 / +2.8` |
|---|---|---:|---:|---:|---:|---:|
| **Q4-B1 ALL (Tr 2026-01..09)** | V8.2 | 1287 (20.8/d, L58.7%) | 61.31% [58.6,63.9] (+11.19%, +11.6) | 59.91% [57.2,62.6] (+8.67%, +9.0) | 58.74% [56.0,61.4] (+6.55%, +6.8) | — |
| **Q4-B1 ALL (Tr 2026-01..09)** | **V8.3** | 1192 (19.2/d, L59.8%) | 61.24% [58.4,64.0] (+11.46%, +11.0) | **60.15%** [57.3,62.9] (+9.49%, **+9.1**) | **58.98%** [56.2,61.7] (+7.35%, **+7.1**) | +0.24% / +0.24% (`p=.37/.38`, McNemar common=916 `n10=n01=0`) |
| **Q4-B2 ALL (Tr 2025-01..26-09)** | V8.3 | 1272 (20.5/d, L60.5%) | 60.46% [57.7,63.1] (+9.71%, +10.0) | *(see B2 note)* | **58.02%** [55.3,60.7] (+5.29%, +5.4) | **-0.72%** (`+1bp: -0.85%`) — **2025 depth HURTS Q4!** |
| Q4-B2 Month `2026-10 / 11 / 12` | V8.3 (21m) | 365 / 438 / 469 | `61.64% [56.6,66.5]` / `60.50% [55.9,65.0]` / `59.49% [55.0,63.8]` | — | `58.08%` / `57.99%` / `58.00%` (EV28 `+4.8 / +5.4 / +6.2`) | Trails Q4-B1 V8.3 in all 3 months |
| Q4-B1 **H=10m** | V8.2 -> V8.3 | 928 -> 723 | 61.75% -> 60.72% | 59.91% -> 59.06% | 58.84% -> 57.95% | -0.85% / -0.88% *(cannibalized by 30m `600s` cd!)* |
| Q4-B1 **H=30m** | V8.2 -> V8.3 | 359 -> 469 | 60.17% -> 62.05% | 59.89% -> 61.83% | 58.50% -> 60.55% | +1.95% / +2.06% |
| Q4-B1 **BTCUSDT** | V8.2 -> V8.3 | 532 -> 494 | 64.10% -> 63.16% | 62.41% -> 61.94% | 60.53% -> 59.72% | -0.46% / -0.81% |
| Q4-B1 **ETHUSDT** | V8.2 -> V8.3 | 755 -> 698 | 59.34% -> 59.89% | 58.15% -> 58.88% | 57.48% -> 58.45% | +0.74% / +0.97% |

#### Post-Lock Non-Regression Sanity Checks (Previously Opened Vault-1 & Vault-2 — Never Used for Selection)
| Period | Model | n (per/wkd) | `0bp` WR | `+1.0bp` WR [95% CI] (EV/d) | `+2.8bp` WR [95% CI] (EV/d) | `10m` `+1bp` | `BTC / ETH` `+1bp` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Vault-1 (`2026-09-09..12-08`, 65 wkds)** | V8.2 | 1712 (26.3/d, L57.2%) | 60.75% | 59.11% [56.8,61.4] (+8.6) | 56.37% [54.0,58.7] (+2.1) | 1651 (59.2%) | 59.1% / 59.1% |
| **Vault-1 (`2026-09-09..12-08`, 65 wkds)** | **V8.3** | **1721 (26.5/d, L57.1%)** | **62.00%** | **60.31% [58.0,62.6] (+11.4)** | **57.52% [55.2,59.8] (+4.8)** | **1676 (60.3%)** | **60.8% / 60.0%** |
| **Vault-2 (`2026-12-09..12-25`, 13 wkds)** | V8.2 | 441 (33.9/d, L44.2%) | 62.81% | 61.90% [57.3,66.3] (+19.4) | 58.05% [53.4,62.6] (+7.6) | 441 (61.9%) | 64.8% / 59.6% |
| **Vault-2 (`2026-12-09..12-25`, 13 wkds)** | **V8.3** | 428 (32.9/d, L43.7%) | 62.62% | 61.68% [57.0,66.2] (+18.2) | **58.41% [53.7,63.0] (+8.5)** | 427 (61.6%) | 64.1% / 59.7% |

---

## 5. Pareto WR-vs-Volume Curves (`10m-ONLY, td=35`, Sweeping Floor)

| Benchmark | Floor | V8.2 Vol (`per/d`) | V8.2 `+1.0 / +2.0 / +2.8bp` (EV20) | V8.3 Vol (`per/d`) | V8.3 `+1.0 / +2.0 / +2.8bp` (EV20) | ΔWR `+2.0 / +2.8bp` |
|---|---:|---:|---|---:|---|---:|
| **Pre-Test** | `0.578` | 22.5/d | 64.23% / 60.86% / 58.64% (+10.7) | 22.7/d | 64.06% / **61.29% / 59.30%** (+11.7) | +0.43% / +0.67% |
| **Pre-Test** | `0.582` | 20.3/d | 64.52% / 61.27% / 59.21% (+10.5) | 20.4/d | 64.72% / **62.18% / 60.21%** (+12.2) | +0.91% / +1.00% |
| **Pre-Test** | `0.585` | 18.1/d | 65.36% / 62.33% / 60.37% (+11.0) | 18.2/d | **66.25% / 63.77% / 61.72%** (+13.4) | **+1.43% / +1.35%** |
| **Pre-Test** | `0.588` | 16.1/d | 66.07% / 63.36% / 61.36% (+11.3) | 15.7/d | **66.60% / 64.45% / 62.70%** (+12.6) | +1.08% / +1.34% |
| **Pre-Test** | **`0.590`** | 14.8/d | 66.09% / 63.37% / 61.41% (+10.4) | 13.7/d | **66.98% / 64.51% / 62.63%** (+11.1) | +1.14% / +1.22% |
| **Pre-Test** | `0.595` | 11.7/d | 65.88% / 63.26% / 61.19% (+8.1) | 10.2/d | 65.30% / 63.09% / 60.88% (+6.9) | -0.17% / -0.30% |
| **Tier-1** | `0.575` | 5.3/d | 54.82% / 52.85% / 50.88% (-1.3) | 5.8/d | 54.31% / 52.51% / 50.50% (-1.6) | -0.35% / -0.38% *(both -EV)* |
| **Tier-1** | `0.580` | 3.5/d | 54.18% / 52.17% / 49.83% (-1.1) | 3.3/d | **56.89% / 56.18% / 53.36%** (+0.2) | **+4.01% / +3.52%** |
| **Tier-1** | `0.585` | 2.3/d | 57.14% / 56.12% / 53.57% (+0.1) | 1.8/d | **62.91% / 62.91% / 60.26%** (+1.2) | **+6.79% / +6.69%** |
| **Tier-1** | **`0.590`** | 1.4/d | 63.33% / 63.33% / 60.83% (+1.0) | 0.9/d | **69.74% / 68.42% / 65.79%** (+1.0) | **+5.09% / +4.96%** |
| **Frozen Q4** | `0.580` | 19.8/d | 60.94% / 59.15% / 57.93% (+6.4) | 19.7/d | **61.62% / 59.90% / 58.59%** (+7.7) | +0.75% / +0.66% |
| **Frozen Q4** | `0.585` | 19.6/d | 61.25% / 59.44% / 58.29% (+6.8) | 19.5/d | **61.75% / 60.02% / 58.77%** (+7.8) | +0.58% / +0.49% |
| **Frozen Q4** | `0.588` | 19.5/d | 61.37% / 59.55% / 58.40% (+7.0) | 19.3/d | **61.74% / 59.98% / 58.65%** (+7.7) | +0.43% / +0.25% |
| **Frozen Q4** | **`0.590`** | 19.4/d | 61.46% / 59.63% / 58.55% (+7.1) | 19.2/d | **61.85% / 60.17% / 58.82%** (+8.0) | +0.53% / +0.27% |
| **Frozen Q4** | `0.592` | 19.4/d | 61.62% / 59.87% / 58.78% (+7.5) | 18.9/d | **62.27% / 60.56% / 59.28%** (+8.5) | +0.70% / +0.50% |
| **Frozen Q4** | `0.595` | 19.2/d | 61.63% / 59.87% / 58.77% (+7.5) | 18.5/d | **62.16% / 60.51% / 59.20%** (+8.2) | +0.64% / +0.42% |
| **Frozen Q4** | `0.600` | 18.7/d | 61.80% / 60.24% / 59.20% (+7.9) | 17.1/d | **62.74% / 61.23% / 60.09%** (+8.7) | +0.98% / +0.89% |

---

## 6. Strict Scrutiny of `30m` Standalone & Floor Policy (Requirement #2)

| Benchmark | Regime | Model | n (per/d) | `+1.0bp` WR | **`+2.0bp` WR / EV** | **`+2.8bp` WR / EV** | BTC `+2.8bp` | ETH `+2.8bp` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Pre-Test** | `30m-ONLY (td=35, fl=.590)` | V8.2 -> V8.3 | 190 -> 185 (3.0/d) | 61.58% -> 62.16% | 60.00% -> 61.08% (+1.9) | 57.89% -> 59.46% (+1.5) | 54.55% -> 59.76% | 60.78% -> 59.22% |
| **Tier-1 Virgin** | `30m-ONLY (td=35, fl=.590)` | V8.2 -> V8.3 | 154 -> 117 (1.4/d) | 56.49% -> 58.12% | 54.55% -> **57.26%** (+0.4) | 53.25% -> **55.56%** (+0.2) | **42.22% -> 50.00% (-7.5% ROI!)** | 57.80% -> 56.99% |
| **Frozen Q4** | `30m-ONLY (td=35, fl=.590)` | V8.2 -> V8.3 | 505 -> 510 (8.2/d) | 61.58% -> 61.57% | 61.19% -> 61.37% (+5.6) | 59.80% -> **59.80%** (+4.4) | **64.52% -> 62.90% (-1.61%)** | 57.05% -> 58.02% |

**Requirement #2 Verdict**: **KEEP `v7_horizons: [10]` (`10m-ONLY`), `v7_adaptive_daily: 35`, `v7_min_threshold: 0.590`.** `30m` loses money on Tier-1 BTC (`-7.5%` ROI @ `+2.8bp`), trails `10m-ONLY` by `-3.17%` (Pre-Test) and `-10.23%` (Tier-1), adds `0.00%` WR edge over V8.2 on Q4 at `+2.8bp`, and cannibalizes `10m` via `600s` cooldown.

---

## 7. Pure-Weekday Horizon-Matched Adaptive Seed Audit (Requirement #5)

Generated via [generate_v83_weekday_seed.py](../research_v83/generate_v83_weekday_seed.py) by scoring strictly **out-of-sample** base-head predictions (`q4_b1_base_cache.pkl`, trained `<= 2026-09-30`, ZERO in-sample base inflation) through the **actual exported `live_v83_{10,30}m.pkl`** Q4-calibrated scalers & meta-labelers (fixing a `+0.91%` calibration inflation `60.14% -> 59.23%` from the prior stale Sep-30 meta seed that would have starved live volume by ~48% over Day 1–2):
- **File**: [python_v83_adaptive_confs_1m.npy](../research_v83/models_v83_challenger/python_v83_adaptive_confs_1m.npy) (`23,168 bytes`)
- **Shape & Horizon**: `5760` `float32` scores (`2880` active weekday minutes × `2` interleaved streams `[BTC 10m, ETH 10m]`, 48h window)
- **UTC Span**: `2026-12-23T23:45:00+00:00 .. 2026-12-25T23:50:00+00:00`
- **Schedule & Parity Audit**: `weekend_rows = 0`, `blackout_rows (00/08/16 UTC) = 0`, `fri_cutoff_rows = 0`, `nan_rows = 0`, `scalar_parity = 0.00e+00` vs `live_v83_10m.pkl::predict_calibrated_prob`!
- **Calibration Sanity**: `mean=0.5231, p50=0.5173, p90=0.5527, p95=0.5683, p98=0.5856, p99=0.5952, max=0.6437`. Startup `target=35/d` threshold = **`59.23%`** (above `59.00%` floor; full-Q4 OOS reference `raw_thr = 59.75%`).
- *(Note: Legacy 4-stream in-sample `chall_adapt_v83.npy` from Phase 5 Part D MUST NOT be deployed — deploy ONLY `python_v83_adaptive_confs_1m.npy`.)*

---

## 8. Proposed Live Deployment File-Change Checklist (Requirements #3 & #4 — AWAITING USER CONFIRMATION)

> **STRICT ZERO-REGRESSION INVARIANT**: Before any remote copy, diff against live `/opt/lime_event_hub/` files, back up all existing code/models/buffers, preserve 100% of P0+P1 patches, keep `1s` strictly OFF, and NEVER touch `data/hub.db`.

| Target File | Proposed Change (ONLY After User Confirmation) | Preserved P0+P1 Protections & Redlines |
|---|---|---|
| `models/live_v83_10m.pkl` (`3.95 MB`) + `live_v83_30m.pkl` (`2.91 MB`) | Copy newly exported V8.3 bundles (`live_v83_30m.pkl` loaded ONLY as silent `xh_30_n` cross-horizon context, NEVER emitted!) | Existing `live_v8_*.pkl` backed up to `models/backup_v82_pre_v83/` |
| `v7/data/python_v83_adaptive_confs_1m.npy` (`23 KB`) | Copy pure-weekday `10m-ONLY` seed (`5760` strictly-OOS scores calibrated to `live_v83_10m.pkl`, startup thr `59.23%`) | Never reuses V8.2 queue, `chall_adapt_v83.npy`, or weekend/30m rows |
| `v7/{features_v83,fast_eval_v83,v83_model_bundle,models_v83}.py` | Copy self-contained V8.3 inference modules (including causal `Spot1sWsAccumulator`, exact O(1) `spot_prev` + variance patch, official `IMN=25,000` dead-zone prem) into `/opt/lime_event_hub/v7/` | Zero external path dependency on `research_v83/` |
| `live_hub/hub_v7_engine.py` | 1) Keep already-applied surgical fixes in `execute_v8_phase_b_sync` (`xh_10_n/xh_30_n` + `spot_prev_live/bs_own_live`), `on_ws_depth` (`_live_l2_prem` at `IMN=25k`), and `FALLBACK` (`use_v83_fb` + official dead-zone prem).<br>2) Add `live_v83_{10,30}m.pkl` auto-detection in `run_v7_engine()` pointing to `ADAPT_PATH_V83` & dynamically emit `"V8.3"`. | **100% Preserved**: `should_observe_adaptive` (weekend + 8h blackout freeze), `_LAST_GOOD_CFG`, `_resolve_v7_horizons` hot-reload, `sh_fresh` check. |
| `live_hub/engine_config.json` | **NO PARAMETER CHANGES!** Keep exact Tokyo Prod config: `v7_horizons: [10]`, `v7_adaptive_daily: 35`, `v7_min_threshold: 0.59`, `shadow_1s_engine_enabled: false`, `shadow_1s_mark_fallback_enabled: false`, `cross_engine_opp_mutex_enabled: true`, `v7_max_same_dir_lead_bps: 6.0`, `weekend_halt_enabled: true`, `funding_blackout_enabled: true`. | **100% Preserved** (`1s` stays OFF; floor `>= 0.590`; `td=35`). |
| `live_hub/hub_trader.py` | **Display strings ONLY** (`"V8.2"` -> `"V8.3"` at lines 1341, 1342, 1389, 1415, 2085 per mandatory version-label sync rule). **ZERO logic edits.** | **100% Preserved**: `cross_engine_opp_mutex`, `v7_chase_lead_guard` + freshness check, `120s/600s` pre-RTT cooldown & `SKIP_RISK`, paused-account 401 TG suppression, `shadow_1s_mark_fallback_enabled: false`. |
| `live_hub/hub_web.py` | **Display string ONLY** (`"V8.2"` -> `"V8.3"` at line 280). **ZERO logic edits.** | **100% Preserved**: manual `source='account'` excluded from WR/PnL/ROI/equity curve, atomic `os.replace` config writes. |
| `live_hub/static/{index,admin}.html` & `LimeSite/Live/vercel/{static/index.html,api/index.js}` | Display version label sync (`V8.2` -> `V8.3`, lines 209/309 in `index.html`, lines 329/393/526/578/630 in `admin.html`) ONLY if Tokyo Prod deployment is confirmed. | Zero functional UI changes. |
| `data/hub.db` | **NEVER TOUCHED.** | All accounts' `order_amount`, compounding, `enabled`, and `shadow_1s_enabled = 0` untouched. |

---

## 9. Exact Verification Command Outputs & File Inventory

```text
PY_COMPILE EXIT=0 (count=30)

=== V8.3 AUTOMATED SCIENTIFIC & ENGINEERING GATES ===
[Gate 1] Destructive Future-Tampering Test: max_diff = 0.00e+00 | detail={'BTC_lin': 0.0, 'ETH_lin': 0.0, 'BTC_gbdt': 0.0, 'ETH_gbdt': 0.0, 'BTC_mag': 0.0, 'ETH_mag': 0.0} -> PASS=True
[Gate 2] Exact Mirror-Antisymmetry Test: max_err=0.00e+00, P(UP|0)=0.500000/0.500000 -> PASS=True
[Gate 3] Local Cache Zero-Gap Integrity Check: 0 idx/mk/Bybit NaNs, funding through 2026-12-26 -> PASS=True
[Gate 4] Exact Binance Schedule & Frozen-Adapt Guard Check -> PASS=True
[Gate 5] Exported live_v83_10m.pkl: BTC/ETH z_err=1.65e-09/1.55e-09, prob_err=8.83e-11/7.49e-11, P(UP|0)=0.500000/0.500000, pair_infer=17.5ms
[Gate 5] Exported live_v83_30m.pkl: BTC/ETH z_err=1.23e-09/1.47e-09, prob_err=4.74e-11/5.73e-11, P(UP|0)=0.500000/0.500000, pair_infer=20.5ms
[Gate 5b] Pure-Weekday 10m-ONLY Seed: shape=(5760,), nans=0, mean=0.5231, startup_thr(td35)=59.23% -> PASS=True
ALL V8.3 CORE GATES PASSED! (EXIT=0)

=== V8.3 PHASE 1 TRAIN-SERVE LIVE PARITY VERIFICATION SUITE ===
[1] Spot1sWsAccumulator parity: max_abs_err = 0.00e+00 across 16 features -> PASS=True
[1b] Spot1sWsAccumulator missing sec=0 causal fill: rv_err=1.93e-16, semivar=+1.0000 -> PASS=True
[2] L2 official dead-zone (IMN=25k): p_dz=0.0e+00 | 1-lvl err=1.45e-16 | 2-lvl p_pos=+4.8004bp p_neg=-4.8004bp err=3.20e-09 -> PASS=True
[3] Binance schedule & frozen-adapt guard: 7/7 edge cases -> PASS=True
[4] End-to-End Offline vs Live Phase-A/B Parity (24 Pre-Test mins x 2 assets = 48 evals, 63.7s):
  10m: BEFORE Phase-1 drift=12.49% (r=0.99226) -> AFTER Phase-1 drift= 0.40% (r=0.99999) | PASS(<1.0%)=True
  30m: BEFORE Phase-1 drift=22.59% (r=0.97574) -> AFTER Phase-1 drift= 0.40% (r=0.99999) | PASS(<1.0%)=True
  V8.3 new feature max_err=5.96e-08 | median Phase-B patch+infer=76.4ms (<100ms PASS=True)
ALL PHASE 1 TRAIN-SERVE PARITY TESTS PASSED! (EXIT=0)

[Reverify A] Spot1s missing sec=0: rv1s=0.012870 vs expected=0.012870 (err=1.93e-16), semivar=+1.0000
[Reverify B] basis_spot_idx_z_15/60/240: err=0.0000 / 0.0000 / 0.0000
[Reverify Live V8.3] emit=2, infer=78.7ms, max_prob_diff_vs_offline=1.19e-10
[Reverify Live V8.2] emit=2, infer=81.8ms
[Reverify P0+P1 + L2 prem] cfg=OK, should_observe_adaptive=OK, _live_l2_prem=+5.00bp -> ALL PASS! (EXIT=0)
```

### Modified / Created File Inventory
- [research_v83/sim_binance_exact.py](../research_v83/sim_binance_exact.py) — Exact joint 5-slot simulator (`0/+1.0/+2.0/+2.8bp`, `by_h_detail`, `by_sym_detail`, 8-block purged CV, Wilson CIs, paired day-block bootstrap & McNemar)
- [research_v83/v83_model_bundle.py](../research_v83/v83_model_bundle.py), [research_v83/v83_trainer.py](../research_v83/v83_trainer.py), [research_v83/features_v83.py](../research_v83/features_v83.py), [research_v83/models_v83.py](../research_v83/models_v83.py)
- [research_v83/fast_eval_v83.py](../research_v83/fast_eval_v83.py) — Causal `Spot1sWsAccumulator` (missing-`sec=0` fix), official `IMN=25,000` dead-zone L2 premium index, exact O(1) `spot_prev` + variance Phase-B patch
- [research_v83/test_v83_gates.py](../research_v83/test_v83_gates.py) & [research_v83/test_v83_train_serve_parity.py](../research_v83/test_v83_train_serve_parity.py) — Strengthened automated verification suites (BTC+ETH full prob symmetry, seed check, missing `sec=0`, `spot_close` staleness, `IMN=25k`)
- [research_v83/run_v83_tier1_virgin_vault.py](../research_v83/run_v83_tier1_virgin_vault.py), [research_v83/audit_v83_granular_addendum.py](../research_v83/audit_v83_granular_addendum.py), [research_v83/generate_v83_weekday_seed.py](../research_v83/generate_v83_weekday_seed.py)
- [research_v83/models_v83_challenger/live_v83_10m.pkl](../research_v83/models_v83_challenger/live_v83_10m.pkl), [live_v83_30m.pkl](../research_v83/models_v83_challenger/live_v83_30m.pkl), [python_v83_adaptive_confs_1m.npy](../research_v83/models_v83_challenger/python_v83_adaptive_confs_1m.npy)
- [live_hub/hub_v7_engine.py](../live_hub/hub_v7_engine.py) — Preserves 100% of `08:41` P0+P1 patches & V8.2 compatibility; fixes `xh_10_n/xh_30_n`, `spot_prev_live/bs_own_live`, `_live_l2_prem` (`IMN=25k`), and `FALLBACK` `use_v83_fb`. `hub_trader.py`, `hub_web.py`, and `engine_config.json` 100% untouched.
- [v83_rd_full_evidence.md (requested scratch deliverable)](./scratch/v83_rd_full_evidence.md) & [research_v83/v83_rd_full_evidence.md](../research_v83/v83_rd_full_evidence.md)
