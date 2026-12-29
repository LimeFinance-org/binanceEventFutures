# Version Snapshot: `V8.3 + 1s V3 (QuietMicroV3 B14)`（当前现役生产版本）

- **发布日期**：2026-12-29（对应根目录 `HEAD`）
- **定位**：全站生产现役双引擎主力——**`V8.3`（`10m + 30m` 独立双队列，Phase-1 `0.40%` 特征零漂移）** + **`1s V3`（`QuietMicroV3Tracker / B14` 零拟合权重六柱等权安静盘口 `30m` 逆向引擎 @ `T.840s`）**

---

## 一、核心升级（对比 `V8.3 10m-ONLY` 与 `1s V2.3`）

### 1. `1s V3`（`QuietMicroV3Tracker / B14`）底层范式重构
- **实盘滑点取证（`234` 笔东京真实成交）**：
  - 证实币安事件合约在下单瞬间按**内部实时指数价**锁价（比公网 `@markPrice@1s` 快约 `300–600ms`），标定出 signed-`d01` 锁价仿真器 `SF2`（`MAE = 1.377bp`，在周一实盘 `n=19` 狙击单上精确复现 `52.63% == 52.63%`）；
  - 证实旧版 `1s V2.x` 在剧烈跳空（`|lead| >= 8–12bp`）时追单 `10m`，锁仓滑点吞噬 `8–14bp` 且与 `V8` 反向冲突。
- **零自由参数六柱等权逆向共振（`0` 个拟合回归权重，`6` 柱等权均值）**：
  1. `OPT1_SKEW_REV`：币安 + Bybit 期权 25-Delta 风险逆转偏度逆向
  2. `PERP_FLOW_REV600`：币安 / Bybit / OKX / Gate 四所 600s 永续主动成交净流逆向
  3. `L2_NEAR_REV`：币安 + Bybit 实时近端 L2 订单簿挂单失衡逆向
  4. `CROWD_LS_REV60m`：币安 + Bybit 多空账户拥挤度 60m 变化逆向
  5. `LIQ_LOGEXH_600`：跨所 600s 对数强平爆仓衰竭逆向
  6. `MR_1800`：30m 指数短期偏离均值回归
- **安静盘口入场 + 30m 高赔率防滑点**：
  - 仅在 `|lead_bps| <= 5.0bp` 且 `|score| >= 2.00`、`n_pillars >= 5` 时于 `T.840s` 触发 **`30m`（85% 赔率）**，`cooldown = 1800s`，将真实锁仓滑点压至 `~1–3bp`，并与 `V8.3` 保持同向协同。
- **生产双轨架构与冷启动防护（`live_hub/feeds_1s.py` + `hub_trader.py` + `hub_store.py`）**：
  - 双追踪器并行：`DynamicV23AssetTracker` 继续提供 `/internal/bbo` 影子否决与 `6.0bp` 防追高护盾给 `V8.3`，`QuietMicroV3Tracker` + 5 路公网微观采集器（`ws_binance_v3_micro`、`ws_bybit_v3_micro` 剔除 `BT==True`、`ws_okx_v3_perp_trades`、`ws_gate_v3_perp_trades`、`poll_v3_l2_regime`）专职驱动 `1s V3`；
  - 新增 `7,200s` `.jsonl.gz` 预热持久化 + 启动即预载 `v3_feed.l2_hist` + `n_pillars >= 5` 完整度门禁，彻底杜绝重启冷启动首分钟残柱误触发；
  - `hub_store.py` 适配 `s1_aplus_thr = 2.60`（当 `s1_ver == "v3"` 时仅头部强信号获得 `1.25x` 凯利放大）。

### 2. `V8.3` 双周期独立自适应队列（`live_hub/hub_v7_engine.py`）
- 支持 `10m` 与 `30m` 各自独立的 48h 滚动自适应阈值队列（`adapt_10`: `target=50/d, floor=0.590`；`adapt_30`: `target=20/d, floor=0.580`），配合 `v7_reserve_slots_for_1s=1`、`v7_cross_horizon_cooldown_sec=900` 与 `cross_engine_opp_mutex`（`min_rem_sec=180`）无缝协作。

---

## 二、5+1 零泄漏门禁与实证验真（`python research_1s_v3/test_1s_v3_gates.py`）

| 门禁 / 验证项 | 实测结果 | 判定 |
| :--- | :--- | :---: |
| Gate 1：破坏性未来篡改（Future-Tampering） | **`0.000e+00`** | PASS |
| Gate 2：严格涨跌镜像反对称 + 零点居中 | BTC `8.107e-13` / ETH `5.145e-13`，`P(UP\|0) = 0.500000` | PASS |
| Gate 3：`SF2` 东京实盘锁价仿真标定 | `MAE = 1.377bp`（周一实盘 `n=19` 胜率 `52.63% == 52.63%`） | PASS |
| Gate 4：离线-实盘代码一致性 + 吞吐耗时 | `max|diff| = 1.009e-11`，`0.78 ms/tick` | PASS |
| Gate 4b：实时 5 路公网采集与状态灌入测试 | 东京公网 72s Soak `14/14` L2 键全通、零 `403/429` | PASS |
| Gate 5：Purged CV + `±15%` 结构微扰 | Dev 5-slot **`63.10%`**（`67.3/d`, `K=136`, `p=0.0190`，胜过 `V2.3 59.62%`）；微扰最差 **`+0.38%`**；连续流 Dev `65.84% (8/8)` → 封存 7.90h Holdout `65.13%`（单相位 5-slot `52.00%`, `n=25`, `N_eff=8`，小样本需实盘 `3–5` 个工作日继续验证） | PASS |

完整 21 轮研发日志、锁价取证与统计审计见 [`docs/S1_V3_WALKTHROUGH_CN.md`](./docs/S1_V3_WALKTHROUGH_CN.md) 与 [`docs/S1_V3_FULL_EVIDENCE.md`](./docs/S1_V3_FULL_EVIDENCE.md)。
