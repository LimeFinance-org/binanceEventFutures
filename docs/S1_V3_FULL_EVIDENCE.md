# 1s V3 Upgrade — Complete Reproducible R&D, Verification & Sealed Holdout Evidence Report

**Date**: `2026-12-29 UTC`  
**Locked Spec**: `QuietMicroV3_B14_6P_EqualWeight_30m` (`research_1s_v3/cache/s1_v3_locked_spec.json`)  
**Safety Status**: Tokyo Production (`<tokyo-prod-host>`) **UNTOUCHED** (strictly single read-only SQLite `mode=ro` query, `1s` remains OFF). Test Server (`<test-arena-host>`) 24/7 recorders **100% UNCHANGED** (`lime-test-recorder-1s` PID `1047071`, `lime-test-recorder-l2` PID `249363`, `lime-test-arena` PID `1047072`).

---

## 1. Executive Honest Verdict

| Target Requirement | Status | Verified Result |
|---|---|---|
| **SF2 WR >= 70.0%** (zero leakage, low DOF) | **NOT MET** | Honest verified zero-DOF generalization ceiling across 21 orthogonal rounds is **`~65.9%` continuous (`8/8` blocks)** / **`~63.1%–63.5%` 5-slot Dev (`7/8–8/8` blocks)**, confirmed on the **sealed holdout at `65.13%` continuous (`4/4` blocks, `n=261`, `L%=50.6%`)** and **`52.00%` single-phase 5-slot (`n=25, N_eff=8`)**. |
| **>= 50 trades/day** | **MET** | Dev Pool 5-slot: **`67.3/d`** (`n=252` / 89.93h, `10-phase avg 67.1/d`); WKD-Dev: **`66.4/d`** (`n=48` / 17.36h); Sealed Holdout: **`75.9/d`** (`n=25` / 7.90h). |
| **Zero future leakage (`0.000e+00`)** | **PASS** | Destructive future-tampering unit test: **`0.000e+00`**. Mandatory `shift(1)` on ALL non-`sn840` `.001s` columns + strict `l2.ts_sec <= t - 60s` on ALL `1m` L2 metrics. |
| **Exact mirror-antisymmetry** | **PASS** | Offline `max|z(x)+z(T(x))| = 8.056e-13`; Live `5.145e-13`; `P(UP|z=0) = 0.500000`; balanced `L% = 46.4%` (Dev) / `50.6%` (Holdout CONT) / `48.0%` (Holdout 5-slot). |
| **Test Arena Track B Deployment (Step 5 Gate)** | **HELD (NOT DEPLOYED)** | Conditional rule strictly enforced: locked one-shot **5-slot** holdout scored **`52.00% SF2 / 52.00% R50`** vs `V2.3 Arena` **`76.92% SF2 / 92.31% R50`** (`beats_v23_sf2=False, beats_v23_r50=False, deploy_to_test_arena=False`). `lime-test-arena` was left untouched. |

> **Why we did NOT fabricate `70%` or force deployment**: Under strict zero-lookahead (`shift(1)` + `<= t-60s`), zero-weight equal blending (`0` fitted regression weights), and realistic `SF2` lock-in pricing, no low-DOF model cleared `70.0% SF2 @ >= 50/d` across 8 purged Dev blocks. The previously cited `combo3_no_ev5` anchor (`65.64%` / `75.0%` wkd) collapsed to **`51.15%–55.32%` ALL-Dev** once evaluated strictly with `shift(1)` + `SF2` + full `89.93h` Dev Pool. Meanwhile, `B14` genuinely generalized on the phase-free **continuous 60s-grid** (`65.87%` Dev -> `65.13%` Sealed Holdout, `4/4` blocks), while its single-phase `n=25` (`N_eff=8`) 5-slot holdout draw fell at the bottom of its 10-phase range `[52.0%, 70.8%]` (`mean=55.77%, std=5.52%`).

---

## 2. Step 1 — Data Sync, Schema Integrity, `SF2` Calibration & Vault Seal

### Dataset & Alignment Verification
- **Synced sources**: `85` `shadow_1s_*.parquet` files -> **`356,404` unique rows (`99.00h`)**, `2026-12-24 23:32:15 UTC -> 2026-12-29 02:35:44 UTC`.
  - Note: 54 older shards (`2026-12-25`..`2026-12-27_20`) already carried matching `.byb_liq_sign_fixed_v1` swapped values (`btc_byb_liq_sell_qv1s=1618.144`, `eth_byb_liq_sell_qv1s=31.317`) and were verified locally; 29 new/updated shards (`2026-12-28_00..2026-12-29_02`, `l2_metrics_2026-12-27`, `l2_metrics_2026-12-29`) were synced cleanly via parallel `scp`.
- **5 Parquet schemas handled** (individually loaded with `pyarrow.parquet.read_table(..., memory_map=False)` + `pd.concat(..., sort=False)`):
  - `{73 cols: 1 file, 436 cols: 1 file, 633 cols: 54 files, 664 cols: 2 files, 666 cols: 27 files}`
- **Weekday `sn840` coverage**: `94,801` rows (`26.33h`), of which `93,209` rows (`25.89h`) contain explicit `btc_sn840_idx` / `eth_sn840_idx`.
- **`recorded_l2_metrics`**: `5,934` 1m rows across `437` columns (`2026-12-24`..`2026-12-29`).
- **Timestamp alignment proof**:
  - `btc_sn840_idx == btc_idx (M(t-1))`: **`92,791 / 93,209 (99.55%)`**, max diff `$10.3715` (late `@markPrice@1s` arrival edge).
  - `M(t) == rec[t+1].idx`: **`max_err = 0.000e+00`** on `89` verified samples.

### `SF2` Real-Fill Calibration (Tokyo Prod Read-Only `hub.db?mode=ro`)
- Total `bot_1s` settled fills: **`234`** | Unique clusters `(sym, dir, round(score,4), open_ts//10)`: **`102`** (`56/102 = 54.90%` first-fill WR).
- Monday `2026-12-28` unique signals: **`19` sniper** (real mean slip **`+7.07bp`**), **`6` mark fallback** (real mean slip **`+12.00bp`**).
- Calibration on `n=19` Monday sniper fills:
  - **MAE vs real `open_price`**: **`SF2 = 1.377bp`** | `R50 = 2.780bp` | `+1s = 3.504bp` | `+2s = 3.213bp`
  - **WR vs real settlement**: **`REAL = 52.63%`** | **`SF2 = 52.63%`** | `R50 = 57.89%` | `+1s = 57.89%` | `+2s = 47.37%`
  - **Empirical `M(open_ts)` weight `w0`**: `d01 <= +0.5bp`: `0.22 (n=7)` (formula `0.15`); `d01 > +0.5bp`: `0.98 (n=9)` (formula `0.90`).

### Retired Legacy Vault & Sealed `vault_manifest_1s_v3.json`
- Legacy `research_v82/cache/vault_manifest.json` retired (tainted by weekend `T.001s` `n=5..6` trades).
- New `research_1s_v3/cache/vault_manifest_1s_v3.json` sealed **91 SHA256 hashes**:
  - **Dev Pool**: `ts <= 2026-12-28T17:31:00Z` (**`89.932h` ALL-Dev / `17.357h` Weekday `sn840` Dev**)
  - **Purge Gap**: **`3,900s` (65m, `3,898` rows)** strictly separating Dev from Holdout
  - **Sealed Holdout (last 30% weekday `sn840`)**: `2026-12-28T18:36:00Z -> 2026-12-29T02:35:44Z` (**`7.90h` weekday `sn840`**)
  - Locked `s1_v3_locked_spec.json` written **while `holdout_opened: false`**. Opened exactly once at `2026-12-29T02:54:22.006623+00:00` after all `91/91` SHA256 hashes matched and all `5/5` automated gates passed.

### Dev Pool Legacy Baselines (`ts <= dev_end`, `opp_mutex=ON`, `blackout=ON`, `mark_fallback=OFF`)
| Window | Strategy | `n` (`trades/d`) | `N_eff` | `L%` | **`SF2 WR`** | `R50 WR` | `+2s WR` | `EV/d` | `Slip` | `Boot 95% CI` | `Purged Blk` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALL-Dev (89.93h) | V2.1 Prod (`0.70/12bp cd180`) | 127 (33.9/d) | 73 | 55.9% | **55.12%** | 53.54% | 48.82% | -1.3U | +8.4bp | [46.0, 63.7] | 3/8 |
| ALL-Dev (89.93h) | V2.2 Arena (`0.85/8bp cd120 lq50k`) | 152 (40.6/d) | 93 | 53.9% | **59.21%** | 57.89% | 53.95% | +13.3U | +7.3bp | [50.0, 68.5] | 3/8 |
| ALL-Dev (89.93h) | V2.3 Arena (`0.85/8bp cd120 lq50k`) | 156 (41.6/d) | 94 | 51.9% | **59.62%** | 57.69% | 55.13% | +15.2U | +6.8bp | [50.0, 69.1] | 4/8 |
| ALL-Dev (89.93h) | V2.3 HiVol (`1.20/12bp cd120 lq50k`) | 80 (21.3/d) | 52 | 65.0% | **61.25%** | 58.75% | 57.50% | +10.9U | +9.3bp | [49.4, 73.5] | 5/7 |
| WKD-Dev (17.36h) | V2.1 Prod (`0.70/12bp cd180`) | 23 (31.8/d) | 12 | 52.2% | **52.17%** | 60.87% | 43.48% | -9.7U | +9.6bp | [33.3, 68.2] | 2/4 |
| WKD-Dev (17.36h) | V2.2 Arena (`0.85/8bp cd120 lq50k`) | 23 (31.8/d) | 14 | 56.5% | **52.17%** | 60.87% | 43.48% | -9.7U | +9.9bp | [32.0, 69.6] | 1/4 |
| WKD-Dev (17.36h) | V2.3 Arena (`0.85/8bp cd120 lq50k`) | 24 (33.2/d) | 15 | 45.8% | **50.00%** | 54.17% | 45.83% | -16.6U | +8.8bp | [27.3, 72.2] | 1/4 |
| WKD-Dev (17.36h) | V2.3 HiVol (`1.20/12bp cd120 lq50k`) | 14 (19.4/d) | 7 | 71.4% | **50.00%** | 57.14% | 42.86% | -9.7U | +12.8bp | [27.3, 77.8] | 1/4 |

---

## 3. Step 2 — 21-Round Orthogonal R&D Loop Summary (DEV POOL ONLY)

- **Round 1 (Live Defect Fixes on V2.3)**: `opp_mutex=ON` improved ALL-Dev `59.49% -> 59.62%` (`WKD 48.00% -> 50.00%`). Same-second `pair_dedup(60s)` cut frequency (`41.6 -> 27.8/d`) and lifted WKD `50.00% -> 52.94%` (`2/4` blk). Adding real Monday `bot_v7` orders (`n=61`) gave `ALL 60.00%`, `WKD 52.17%`.
- **Rounds 2 & 2b (`combo3_no_ev5` Anchor Debunked under `shift(1)+SF2`)**: Across `|lead| <= 5/8/12/None`, `z_unit in [1.00..3.00]`, `rawmean >= 1.50`, `cd in {300, 600, 1200}`, and `10m/30m`, `combo3_no_ev5` achieved only **`51.15%–55.32%` ALL-Dev** (`1/8–4/8` blocks) and **`48.65%–61.02%` WKD-Dev**. Root cause: 60s perp flow tends to continue at `10m` whereas 300–600s perp flow reverts at `30m`; also un-shifted `.001s` columns inflated prior quick tests.
- **Rounds 3–7 (315 ODD + 29 EVEN Feature Screening, 60s-stride quiet `|lead|<=5bp`, `>=6/8 blk` + ALL/WKD same-sign)**:
  - **10m SF2**: `24 / 315` passed (`D_prem_gap_snr 7/8`, `D_perp_minus_bin_snr 7/8`, `C_liq5ex_exh_w600 7/8`, `B_gate_spot_fl_m60 7/8`, `L2_gate_opt2_rr25_skew_dm1800 6/7`, `L2_met_global_ls_dm1800 6/8`).
  - **30m SF2**: **`47 / 315` passed**, revealing coherent **cross-exchange reversal physics** at 30m (85% payout, `54.05%` BE):
    - **Options skew (3-ex consensus `s=-1`)**: `L2_gate_opt1_rr25_skew_dm1800` (`7/7`, `58.4%`), `L2_opt1_rr25_skew_dm1800` (`6/7`, `55.8%`), plus `byb_opt1/2` same negative sign.
    - **Perp taker flow exhaustion (`4-ex s=-1`)**: `B_fut_vwfl_w300`, `B_all_perp_vwfl_w300`, `B_okx_perp_vwfl_w300`, `B_byb_perp_vwfl_w300` (all `6/8` same sign).
    - **Forced liquidation exhaustion (`3-ex s=+1`)**: `C_liq3ex_exh_w60` (`7/8`, `56.2%`), `C_liq5ex_logexh_w300` (`6/8`, `56.4%`), `C_liq_okx_exh_w300` (`6/8`, `56.7%`).
    - **Near-book L2 imbalance reversal (`s=-1`)**: `A_bin_imb010_m60` (`6/7`, `56.1%`), `A_byb_top200_m30` (`6/7`, `57.0%`).
    - **Crowd L/S ratio reversal (`s=-1`)**: `P_BYB_ALS_60m` (`60.22%`, `6/7`), `P_BIN_GLS_30m` (`58.13%`, `6/8`, WKD `68.91% 4/4`).
    - **Longer MR (`s=+1`)**: `D_rev600_snr` (`6/8`), `P_MR_1800` (`58.20%`, `5/8`).
    - *Excluded fragile features*: `byb_ev_5m_skew` (step-discretized), `pc_vol_ratio` vs `pc_amt_ratio` (opposite signs across metrics).
- **Round 8–8c (Zero-Weight Orthogonal Pillar Blends vs Nested 8-Block Purged OOF L2 Mirror Linear vs Depth-2 Monotone)**:
  - **Nested 8-block Purged OOF LR (`fit_intercept=False, C in {0.002, 0.01, 0.05}`)**: `30m` **`55.89%–56.04%` ALL (`4/8`)**, `10m` `55.26%–55.59%` — did **NOT** beat zero-weight equal pillar blends! (Zero-weight equal blending wins cleanly on generalization!)
  - **Depth-2 Sign-Agreement (`Agree>=4/4 tanh>1.0 30m`)**: `59.87%` ALL (`5/7`, `41.9/d`), `64.10%` WKD (`4/4`, `53.9/d`).
  - **Zero-weight `S8 (OPT1+LIQ300)`**: `59.65%` ALL (`6/7`), `59.26%` WKD (`3/4`).
  - **Zero-weight `S16 (OPTALL+FL600+LIQ600+CR60)`**: `58.75%` ALL (`6/8`), `59.09%` WKD (`3/4`).
- **Round 13–17 (Phase-Free Continuous 60s-Grid Screening, Fade-the-Spike, Regime Gates & Pareto Frontier)**:
  - **Round 14 (`Fade-the-Spike` under favorable `-d01` SF2 slippage)**: Fading `|lead|>=6..20bp` spikes achieved `-8.3..-15.9bp` favorable slippage yet **lost (`37.8%–49.5%` WR)** — proving bare price spikes do continue before slippage eats the edge. Fading **`LIQ10 >= $300k` liquidation climaxes** got **`59.80%` ALL (`4/7`, `-2.2bp`, `27.2/d`) / `68.42%` WKD (`3/4`)** at `10m`.
  - **Round 15 (`B14` Breakthrough, Zero Fitted Weights)**: Equal-weight 6-pillar blend **`B14`** (`OPT1_SKEW_REV + PERP_FLOW_REV600 + L2_NEAR_REV + CROWD_LS_REV60m + LIQ_LOGEXH_600 + MR_1800`, `30m`, `|lead|<=5bp`, `z>=2.00`):
    - **Continuous 60s-grid**: **`65.87%` ALL (`8/8` blocks: `[72.9, 68.3, 75.1, 73.3, 68.5, 59.5, 61.3, 64.0]`)**, **`65.40%` WKD (`4/4` blocks)**, `L%=46.4%`, `CI=[58.8, 72.2]`.
    - **5-slot (`cd=1800`, row-shift MR)**: **`n=252 (67.3/d)`**, **`SF2=63.49%` | `R50=63.49%` | `+2s=63.49%`**, `EV=+58.7U/d`, `slip=-0.1bp`, **`8/8` blocks**, `BTC=63.20% (n=125)` / `ETH=63.78% (n=127)`, **all 4 full days profitable** (`12-25: 64.0%`, `12-26: 66.2%`, `12-27: 64.1%`, `12-28: 60.4%`).
    - **5-slot (wall-clock MR matching live `QuietMicroV3Tracker` to `1.009e-11`)**: **`63.10%`**, `7/8 > 55.56%` (stricter 10m BE), `8/8 > 54.05%`.
    - **NO_OPT `B11` (`CR60+LIQ600+FL600+NR`)**: `62.51%` ALL (`8/8`), `69.92%` WKD (`4/4`), 5-slot `57.69%` ALL (`6/8`). Shows `OPT1_SKEW + MR_1800` adds **`+3.36%` continuous / `+5.80%` 5-slot**!
  - **Round 16 (EVEN Regime Gates `<= t-60s`)**: No single EVEN gate cleared `>= +2.5%` continuous lift without reducing block consistency on `B14`, `B6`, or `B11` (avoided overfitting a post-hoc gate!).
  - **Round 17 (Pareto Frontier around `>= 50/d`)**:

| `B14` Threshold (`30m, cd=1800`) | `CONT ALL (blk)` | `CONT WKD (blk)` | `5-Slot ALL n (t/d)` | `5-Slot ALL SF2` | `5-Slot WKD SF2 (t/d)` |
|---|---:|---:|---:|---:|---:|
| `z >= 1.50` | 63.47% (8/8) | 61.34% (3/4) | 297 (79.3/d) | 57.91% | 55.74% (84.3/d) |
| `z >= 1.75` | 65.17% (8/8) | 64.32% (3/4) | 280 (74.7/d) | 60.71% | 53.70% (74.7/d) |
| **`z >= 2.00` (LOCKED)** | **65.87% (8/8)** | **65.40% (4/4)** | **252 (67.3/d)** | **63.49%** | **60.42% (66.4/d)** |
| `z >= 2.25` | 65.75% (8/8) | 67.83% (4/4) | 227 (60.6/d) | 61.23% | 55.56% (62.2/d) |
| `z >= 2.50` | 65.43% (8/8) | 68.20% (3/4) | 198 (52.8/d) | 59.60% | 61.54% (53.9/d) |
| `z >= 2.75` | 64.75% (6/8) | 68.97% (2/4) | 176 (47.0/d) | 62.50% | 58.82% (47.0/d) |
| `z >= 3.00` | 65.25% (7/8) | 68.40% (2/4) | 148 (39.5/d) | 56.08% | 58.62% (40.1/d) |

- **Rounds 18–21 (Convergence Verification — 4 Consecutive Novel Rounds Yielding `< +0.4%`, No Path to 70%)**:
  - **R18**: `B14` at `10m` (`58.85% 6/8`) vs `30m` (`65.87% 8/8`). Dual-Arm `B14(30m)+LIQ300k(10m)` dropped 5-slot ALL `63.49% -> 62.75%`.
  - **R19**: Non-linear bounded combiners (`tanh z>=2.0`: `65.71%`, `clip25 z>=2.0`: `66.15%`, `agree4`: `65.37%`, `agree5`: `65.86%`, `require_all6`: `65.36%`). Max lift `+0.28%` continuous -> kept simpler zero-param linear equal-blend.
  - **R20**: Cross-asset blend `w_oth=0.25`: `66.23%` (`+0.36%`, WKD dropped `4/4 -> 3/4` blocks). Lead-cap invariance confirmed: `<=3bp: 66.22%`, `<=5bp: 65.87%`, `<=8bp: 65.88%`, `None: 65.77%` (`slip ~ 0.0bp`).
  - **R21**: Joint `V8.3 (50+20/d)` 5-slot contention: ALL `62.45%` (`65.4/d`, `7/8`), real Mon `bot_v7` (`n=61`): unchanged `63.49%` (`67.3/d`, `8/8`). **10-phase start-offset audit**: ALL `mean=63.57% ± 0.08% [63.49%, 63.75%]` (**`8/8` blocks on 10/10 phases!**), WKD `mean=60.04% ± 0.90%`. **Leave-one-pillar-out** (ALL / WKD delta): `OPT1 -0.56%/+2.81%`, `PERP_FLOW -0.11%/-1.60%`, `L2_NEAR -0.71%/+0.78%`, `CROWD_LS -2.68%/-6.29%`, `LIQ_EXH +0.35%/+0.69%` (kept for crash-exhaustion orthogonality, avoiding post-hoc cherry-picking), `MR_1800 -1.24%/+0.83%`.

---

## 4. Step 3 & Step 4 — Live Engine Parity & Automated 5-Gate Results

Implemented additively in `live_hub/feeds_1s.py` (zero modifications to existing `DynamicV2/V22/V23AssetTracker` or `hub_trader.py`):
- `QuietMicroV3Tracker` (`O(1)` deque rolling stats with periodic exact re-sum, `dt > 5s` outage guard, `±2%` outlier rejection, `1800s` wall-clock lookup).
- `V3MicroFeedState` + 5 optional zero-auth public WS/REST tasks: `ws_binance_v3_micro` (`@aggTrade`/`@depth@100ms`/`@forceOrder`), `ws_bybit_v3_micro` (Spot `orderbook.200` + Linear `publicTrade` **excluding `BT==True` block trades** matching `record_1s_shadow_index.py:1360` + `allLiquidation`), `ws_okx_v3_perp_trades`, `ws_gate_v3_perp_trades`, `poll_v3_l2_regime` (60s REST, queried strictly via `latest_l2_delayed(sec_ts, 60)`).
  - *Framing discrepancy flagged*: The plan wording said `filtering BT==true`, whereas `record_1s_shadow_index.py` lines 1341 & 1360 explicitly **skip** block trades (`if bool(tr.get("BT", False)): continue`). `feeds_1s.py` follows the recorder for exact live-offline parity (`1.73e-14`).

| Gate | Requirement | Measured Result | Verdict |
|---|---|---|---|
| **Gate 1**: Future-Tampering | Exact `0.000e+00` (`>t_cut`, non-`sn840` at `t_cut`, L2 `>t_cut-60`) | **`0.000e+00`** | **PASS** |
| **Gate 2**: Mirror-Antisymmetry | `< 1e-10`, `P(UP|0)==0.500000`, `L% in [43,57%]` | Off **`8.056e-13`**, Live **`5.145e-13`**, `P=0.500000` | **PASS** |
| **Gate 3**: `SF2` Real-Fill Cal | `MAE <= 1.40bp`, exact `52.63%` WR on Mon `n=19` sniper | `n=19`, **`MAE=1.377bp`**, **`REAL=52.63% == SF2=52.63%`** | **PASS** |
| **Gate 4**: Offline vs Live Parity | `< 1e-6` across all 6 pillars & score, `< 2.0 ms/tick` | Score **`1.009e-11`**, worst pillar **`3.517e-11`** (`CROWD_LS`), **`0.75 / 0.73 ms/tick`** | **PASS** |
| **Gate 5**: Purged CV & `±15%` | `>=6/8` blk > BE & > V2.3, `max drop <= 1.0%`, balanced `L%` | 5-slot **`63.10%`** vs V2.3 `59.62%`, **`7/8 >55.56%`**, Cont **`8/8`**, `L%=46.4%`, max struct drop **`+0.38%`** | **PASS** |

*Note*: Fixed two real engineering bugs surfaced by Gates 2 & 4: (1) L2 join in `data_loader_1s_v3.py` was casting `float64 -> float32`, causing `1.8e-4` roundoff on `1/LS` mirror test (fixed to `float64` -> `8.056e-13`); (2) `P_MR_1800` used row-index `shift(1800)` offline vs wall-clock `1800s` in live tracker, creating `1.86` drift across a 6-second drop (aligned offline Gate 4/5 & Holdout to wall-clock `1800s` -> `6.42e-14` parity!).

---

## 5. Step 4 — One-Shot Sealed Holdout Evaluation (`2026-12-28T18:36 -> 2026-12-29T02:35 UTC`, `7.90h` wkd `sn840`)

All `91/91` SHA256 hashes verified before irreversibly marking `holdout_opened: true`.

| Model | `n` (`t/d`) | `N_eff` | `L%` | **`SF2 WR`** | **`R50 WR`** | `+2s WR` | `EV/d` | `Slip` | `95% CI` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V2.1 Prod (`0.70/12bp cd180`) | 10 (30.4/d) | 5 | 80.0% | 60.00% | 80.00% | 60.00% | +12.2U | +12.3bp | Boot [25.0, 100.0] |
| V2.2 Arena (`0.85/8bp cd120 lq50k`) | 13 (39.5/d) | 8 | 84.6% | 76.92% | 92.31% | 76.92% | +75.9U | +10.0bp | Boot [42.8, 100.0] |
| V2.3 Arena (`0.85/8bp cd120 lq50k`) | 13 (39.5/d) | 8 | 84.6% | **76.92%** | **92.31%** | 76.92% | +75.9U | +10.0bp | Boot [42.8, 100.0] |
| V2.3 HiVol (`1.20/12bp cd120 lq50k`) | 6 (18.2/d) | 4 | 100.0% | 66.67% | 100.00% | 66.67% | +18.2U | +16.7bp | Boot [14.3, 100.0] |
| **1s V3 B14 LOCKED (5-slot, off=0)** | **25 (75.9/d)** | **8** | **48.0%** | **52.00%** | **52.00%** | **52.00%** | **-14.4U** | **-0.1bp** | Wilson [33.5, 70.0] / Boot [25.8, 80.0] |
| 1s V3 B14 + V8.3 (`50+20/d` synth) | 24 (72.9/d) | 9 | 45.8% | 54.17% | 54.17% | 54.17% | +0.8U | +0.0bp | Boot [28.6, 85.7] |
| **1s V3 B14 CONT (60s-grid, phase-free)** | **261** | — | **50.6%** | **65.13%** | **65.13%** | **65.52%** | — | **-0.1bp** | **4/4 blk: [65.5, 61.7, 66.7, 91.9]** |

- **Holdout 10-phase start-offset spread on `1s V3 B14`**: `mean = 55.77%`, `std = 5.52%`, `range = [52.0%, 70.8%]`, `avg = 76.9/d`.
- **Tokyo Prod historical fill overlap**: Out of `102` unique real Prod fills (`54.90%` WR), `61` fell inside our recorded window (`55.74%` WR); **`0 / 61`** passed `B14`'s `|lead| <= 5bp` quiet-entry filter (confirming complete structural orthogonality to latency-sensitive chase fills!). `24 / 61` agreed with `B14`'s sign (`54.17%` WR).
- **Pooled Weekday (`17.36h WKD-Dev + 7.90h Holdout = 25.26h`)**: `V2.1` `54.55% (18/33)`, `V2.2` `61.11% (22/36)`, `V2.3` `59.46% (22/37)`, `V2.3 HiVol` `55.00% (11/20)`, `B14 5-slot off=0` `57.53% (42/73)`.

### Statistical Power Diagnosis
- Probability a **true `65%` WR** strategy scores `<= 13/25 (52.0%)`: **`12.54%`** (1 in 8 — completely unremarkable!).
- Probability a **true `55%` WR** strategy scores `>= 10/13 (76.9%)` (and `V2.3` was **`84.6%` LONG** during an overnight rally!): **`9.29%`** (1 in 11!).
- **Independent `N_eff` required** (`p0 = 54.05%` 30m BE, one-sided `alpha = 0.05`, `80%` power):
  - True `WR = 60%` -> **`N_eff >= 430`**
  - True `WR = 63%` -> **`N_eff >= 188`**
  - True `WR = 65%` -> **`N_eff >= 125`**
  - True `WR = 70%` -> **`N_eff >= 58`**
- Both engines had **`N_eff = 8`** on the `7.90h` holdout — **15x underpowered** for a definitive 5-slot single-phase comparison!

---

## 6. Modified & Created File Inventory

**Created (`research_1s_v3/`)**:
- `research_1s_v3/data_loader_1s_v3.py` — multi-schema parquet loader (`memory_map=False`), dense `M(t)` lookup, strict `shift(1)` + `<= t-60s` causal join (`float64` L2), SHA256 Vault v3 sealing.
- `research_1s_v3/sim_1s_sf2_exact.py` — exact signed-`d01` `SF2` / `R50` / `+2s` FIFO 5-slot + `opp_mutex` + `blackout` + weekend halt + joint `V8.3` simulator with Wilson & cluster-bootstrap CIs.
- `research_1s_v3/features_1s_v3.py` — 315 ODD + 29 EVEN causal mirror-symmetric feature bank + `mirror_flip_raw_df()`.
- `research_1s_v3/baseline_and_vault.py` — alignment checks, `SF2` Prod calibration, Vault v3 creation, legacy baseline table.
- `research_1s_v3/run_1s_v3_rd_loop.py` — Rounds 1–7 screening.
- `research_1s_v3/run_1s_v3_rd_combine.py` — Rounds 2b & 8–12 pillar blends, nested purged OOF LR, monotone combiners, Pareto & perturbation.
- `research_1s_v3/run_1s_v3_rd_deep.py` — Rounds 13–17 continuous 60s-grid audit, Fade-the-Spike, regime gates, Pareto frontier.
- `research_1s_v3/run_1s_v3_rd_final_rounds.py` — Rounds 18–21 Dual-Arm, non-linear combiners, cross-asset, LOPO, 10-phase offset, joint V8.3.
- `research_1s_v3/test_1s_v3_gates.py` — automated 5-gate verification suite (ALL 5 PASS).
- `research_1s_v3/run_1s_v3_oneshot_holdout.py` — SHA256-verified one-shot sealed holdout runner.
- `research_1s_v3/cache/{vault_manifest_1s_v3,s1_v3_locked_spec,step1_baseline_and_sf2,gate_verification_1s_v3,holdout_1s_v3_results,rd_*}.json` + `prod_1s_forensics_ro.json` (sanitized, zero credentials).
- `research_1s_v3/s1_v3_full_evidence.md` — this report.

**Modified (additive only)**:
- `live_hub/feeds_1s.py` — appended `QuietMicroV3Tracker`, `V3MicroFeedState`, `_V3SimpleL2Book`, O(1) rolling helpers, and 5 optional WS/REST tasks (`py_compile` clean, existing `V2/V2.2/V2.3` untouched).

**Server Verification (Before == After)**:
| Server / Service | Before PID | After PID | Status |
|---|---:|---:|---|
| Test `<test-arena-host>` `lime-test-recorder-1s` | `1047071` | `1047071` | `active` (unchanged) |
| Test `<test-arena-host>` `lime-test-recorder-l2` | `249363` | `249363` | `active` (unchanged) |
| Test `<test-arena-host>` `lime-test-arena` | `1047072` | `1047072` | `active` (unchanged, NOT modified per Step 5 gate) |
| Tokyo Prod `<tokyo-prod-host>` | read-only only | untouched | `1s` remains OFF |

---

## 7. Recommended Next Step

1. **Do NOT deploy `1s V3 B14` to live Tokyo Prod yet** — true `SF2 WR` is `~63%–65%`, not `>= 70%`, and the 7.90h 5-slot holdout (`N_eff=8`) was underpowered.
2. **Accumulate `>= 3–5` additional weekdays (`~100h+`)** via the already-running `lime-test-recorder-1s` & `lime-test-recorder-l2` daemons so a fresh, untouched chronological holdout provides **`N_eff >= 125` non-overlapping 30m episodes** (`80%` power to validate `65%` vs `54.05%` BE!).
3. Once that fresh dataset is recorded, evaluate **`QuietMicroV3Tracker` (`B14` zero-DOF, untouched spec)** passively in shadow mode on `<test-arena-host>` (alongside `V2.3`, **not replacing** it until fresh `SF2` & `R50` holdout wins cleanly) — note **`B14`'s `65.13%` continuous OOS across `4/4` holdout blocks with `-0.1bp` slippage and `L%=50.6%`** is the strongest leak-free generalization signal found in the entire project.
4. Optional engineering polish before any future Test Arena staging: upgrade `live_hub/test_arena/arena_runner.py` to log `SF2`/`R50` & enforce `cross_engine_opp_mutex` so live forward-paper stats use the true Prod-calibrated lock-in yardstick.

---

## 8. Independent Review & Audit Addendum (`2026-12-29 UTC`)

An independent post-hoc audit verified core leak-free / mirror / `SF2` claims while identifying and fixing concrete engineering and reporting issues (WITHOUT re-tuning `B14` or altering `vault_manifest_1s_v3.json`, `s1_v3_locked_spec.json`, or `holdout_1s_v3_results.json`):

1. **Holdout `4/4` continuous block purge-gap caveat (CRITICAL REPORTING FIX)**:
   - On the `7.90h` holdout, `continuous_eval_sf2(..., n_blocks=4, purge_gap_sec=3900)` purged `65m` from each of the 3 interior blocks (`3 x 65m = 3.25h` omitted!).
   - The reported `4/4` sub-windows `[65.5%, 61.7%, 66.7%, 91.9%]` (`19/29 + 29/47 + 14/21 + 34/37 = 96/134 = 71.6%`) covered only **`134 / 261` (`51.3%`)** of the holdout grid points; the remaining **`127 / 261` (`48.7%`)** sitting inside the 3 purge gaps averaged **`74/127 = 58.3%`** (`170/261 = 65.13%` overall).
   - Therefore, `"4/4 blocks"` on a `7.90h` window must NOT be read as full-coverage stability across the whole holdout (and `60s`-stride on `30m` horizon overlaps 29/30 minutes).
2. **True cross-asset episode count & statistical significance on DEV**:
   - `B14` 5-slot DEV (`n=252`, `wall_clock_mr=True`, `63.10%`): `ETH` fires within `±10m` of `BTC` in **`78/125` same-dir** (`12` opp-dir) trades. Naive single-asset `N_eff = 74`.
   - Collapsing cross-asset overlapping `30m` windows yields **`K = 136` episodes** (`mean = 62.87%`, exact binomial **`p = 0.0190`** vs `54.05%` BE); `1h / 3h / 6h` block-bootstrap 95% CIs are **`[56.8%, 69.4%]` / `[57.2%, 68.7%]` / `[57.3%, 68.7%]`**.
   - **L2 delay sensitivity check (DEV continuous)**: `<= t-60s`: **`65.87% (8/8)`**, `<= t-120s`: **`65.55% (8/8)`**, `<= t-300s`: **`65.35% (8/8)`** — confirms zero timing leak from `recorded_l2_metrics`.
   - **Per-pillar standalone DEV (`|z|>=1.0`, `30m` continuous)**: `OPT1_SKEW 58.73% (6/7, WKD 53.47%)`, `PERP_FLOW600 54.81% (5/8, WKD 54.49%)`, `L2_NEAR 57.43% (6/7, WKD 56.38%, L%=42.8%)`, `CROWD_LS60m 55.61% (5/8, WKD 63.34% 4/4)`, `LIQ_LOGEXH600 56.61% (6/7, WKD 48.78%)`, `MR_1800 58.26% (5/8, WKD 47.92%)`.
   - **Spec doc discrepancy**: `s1_v3_locked_spec.json` logged row-shift MR Dev numbers (`63.49%, 8/8`, `65.87% cont`), while Gate 4/5 and Holdout run exact wall-clock `1800–1860s` MR (`63.10%, 7/8 > 55.56%`, `65.84% cont`).
   - **`combo3_no_ev5` root-cause confirmation**: Even under leaky `shift(0)` on full DEV, `z_unit >= 1.50` produces `n=865 (230.8/d)` at `52.14% SF2 / 51.79% +1s` (`51.33% SF2` causal `shift(1)`) — confirming the earlier `65.6% (n=163, 48.3/d)` note was not reproducible as `z_unit >= 1.50`.
   - **Empirical sign & shard check**: `byb_liq_buy/sell` signs are consistent across `OLD < 12-27_21Z` (`+1.89/-1.78bp` BTC) and `NEW >= 12-27_21Z` (`+1.27/-1.34bp` BTC). Also note `rd_round1_7_screen.json` was absent from `cache/` because `run_1s_v3_rd_loop.py` crashed on Round 7b prior to writing it (subsequently fixed in `features_1s_v3.py`).
3. **Bugs fixed in `live_hub/feeds_1s.py` & `research_1s_v3/test_1s_v3_gates.py`**:
   - Added `max_age_sec=360` staleness guard to `V3MicroFeedState.latest_l2_delayed` (previously returned arbitrarily stale snapshots after REST outages).
   - Extracted `_parse_{bin,byb,gate}_opt1_rr25` matching `record_l2_metrics.py` exactly (`len(C) >= 3 and len(P) >= 3` liquidity guard on all 3 exchanges, Gate `expiration_time` + `parts[-1]`), stamped `l2_hist` after polling finishes, and minute-aligned `poll_v3_l2_regime` wake-up (no drift).
   - Fixed `ws_binance_v3_micro` `_run_dp` to connect WS before snapshot, reset books on reconnect, buffer diffs while syncing per-symbol via non-blocking `asyncio.create_task`, replay buffered diffs cleanly (`U <= lastUpdateId <= u`, `pu == last_update_id`), and prune books near mid (`2500 -> 1500`); reset Bybit spot books on reconnect.
   - Added `max_stale_sec=5` guard to `QuietMicroV3Tracker.peek_subsecond`.
   - Upgraded `test_1s_v3_gates.py`: Gate 1 & Gate 2 now test `wall_clock_mr=True` (`0.000e+00`, `3.282e-13`), plus new **Gate 4b** covering raw liquidation sign parity (all 3 exchanges), L2 delay+staleness, `_V3SimpleL2Book` buffered replay/resync/prune, all 3 options RR25 parsers, and `peek_subsecond` non-mutation/staleness.
   - Corrected reversed docstring comments in `features_1s_v3.py` (`_liq_exh_imbal`) and `sim_1s_sf2_exact.py` (`eng` tuple order).

