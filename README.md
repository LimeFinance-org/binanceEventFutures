# Binance Event Futures — V8.2 Two-Phase (<0.1s) 8-Family Mirror-Antisymmetric & 1s V2.3 Volatility-Ignition Sniper Live System (BTCUSDT & ETHUSDT)

纯 Python 高性能币安事件合约（**Binance Event Contracts，官方合约指数价 Futures Index Price 结算，平局判输**）预测、回测与多账户并发实盘交易系统，仅面向 **`BTCUSDT`** 与 **`ETHUSDT`**，主力覆盖 **`10m`（80% 赔率）** 与 **`30m`（85% 赔率）**。

系统采用 **双轨协同架构（Track A 毫秒级 `1s V2.3` 波动率点火 + 现货永续对齐 + 跨所爆仓高潮否决 `@ T.840s` 亚秒狙击引擎 + Track B `V8.2` 全八家族两阶段 `<0.1s` 滑点感知镜像反对称 10/30m 超级集成）**，全链路严格零未来泄漏（未来篡改误差 **`0.000e+00`**、镜像反对称误差 **`<= 3.29e-13` / `2.67e-09`**），内置 `live_hub/` 多账户共享检测 + 5 槽位 1s 预留调度（`reserve_slots_for_1s=2`, `30m<=1`）+ `600s` 跨周期防叠单锁 + 1s 反向冲突否决 + 自动复利阶梯凯利 + 周末/费率整点休市保护 + 零延迟并发下单中枢。

> **清晰版本管理**：根目录始终保留**当前最新现役生产版本（`V8.2 + 1s V2.3`）**；全部 6 个历史与现役里程碑快照均完整保存于 [`versions/`](./versions/README.md)（`v7.0_1s-v1` → `v7.1_1s-v1.5` → `v8.0_1s-v2` → `v8.1_1s-v2.1` → `v8.2_1s-v2.2` → `v8.2_1s-v2.3`），方便后续迭代、复现与对比。

---

## 一、现役生产版本（`V8.2 + 1s V2.3`）核心升级与实证验真

### 1. Track A：`1s V2.3` 波动率点火 + 现货-永续同步 + 爆仓高潮否决（`live_hub/feeds_1s.py` + `hub_trader.py`）

- **极简 5 自由度严格镜像物理公式（`DynamicV23AssetTracker`）**：
  - **外盘永续净漂移单纯形**（`w_perp=0.44`，其余按 V2.2 比例分配），将权重从易被 `+1s` 锁价吞噬的币安现货价差转向锁价后持续漂移的外盘永续；
  - **波动率点火扩张（严格偶函数）**：乘以 `clip(rv30 / rv300, 0.5, 2.0) ** 0.35`，聚焦安静基座中刚启动的单边突破，降权震荡尾声；
  - **现货-永续同步校准（严格奇函数）**：扣除 `-0.20 * (ext_perp - bin_gap) / sig10`，过滤无币安现货承接的纯外盘虚拉；
  - **多尺度 10s/30s 防追高（严格奇函数）**：`-0.22 * 0.5 * (mom10_snr + mom30_snr)`；
  - **跨三所 10s 同向爆仓高潮否决（严格偶函数）**：汇总 Binance `@forceOrder` + Bybit `allLiquidation` + OKX `liquidation-orders`，同向 10s 爆仓 `> $50,000` 自动停手避险；
  - **亚秒狙击触发**：每整秒前 **`T.840s`** + `bbo_age <= 250ms` 提前发单，默认门槛 **`thr=0.85 / min_lead=8.0bp / cd=120s`**。
- **跨池与最新 28.89h 纯处女盲测流同口径对比（5 槽位 FIFO，严格 `87% WR(+1s) + 13% WR(+2s)` 无偏口径）**：

| `1s` 版本与档位 | 全量 `111.9h` (10 块) | 东京高精 `RICH-40h` (8 块) | 最新 `28.89h` 处女流 (`+1s` / 无偏) | 处女流日均 EV (`5U/单`) |
| :--- | :---: | :---: | :---: | :---: |
| `1s V2.1`（原实盘 `.70/12bp c180`） | `70.92%` / `+70.1 U/d` | `76.64%` / `+92.1 U/d` | `62.5%` / `60.88%` (`+5.0bp`) | `+9.5 U/d` |
| `1s V2.2-C7`（`.85/8bp c120 + Liq50k`） | `72.38%` / `+69.9 U/d` | `78.63%` / `+105.8 U/d` | `76.5%` / `74.18%` (`+3.9bp`) | `+47.3 U/d` |
| **`1s V2.3-Core`（现役主力 `.85/8bp c120`）** | **`73.75%` / `+73.9 U/d`** | **`80.71%` / `+112.6 U/d`** | **`76.5%` / `74.18%` (`+3.7bp`)** | **`+47.3 U/d` (`5.0×`)** |
| `1s V2.3-HiWR`（可选高胜 `.85/10bp c120`） | `73.99%` / `+61.7 U/d` | `85.09%` / `+104.8 U/d` | **`79.2%` / `77.00%`** | `+38.5 U/d` |
| `1s V2.3-Ultra80`（可选极致 `1.40/8bp c120`） | `80.48%` / `+31.3 U/d` | `85.65%` / `+70.6 U/d` | **`80.0%` / `76.53%`** | `+23.5 U/d` |

### 2. Track B：`V8.2` 八家族两阶段 `<0.1s` 滑点感知 10/30m 引擎（`research_v8/` + `live_hub/hub_v7_engine.py`）

- **剪枝低效 `60m` + `meta_blend_epi_s15 (a=0.50)`**：去除 17 天处女盲测中跌至 `48.1%` 且长期霸占槽位的 `60m`，仅运行 `10m/30m` 并以偶函数滑点感知元校准器压制低波死水噪声（48h `td=70`, `fl=0.585`, `30m<=1`, `reserve_slots_for_1s=2`, `xh_cd=600s`）。
- **零参数线上特征对齐修复**：使用 `LocalL2OrderBook` 实时冲击中间价 `l2_impact_mid / idx - 1` 还原 `prem_open`（修复原线上 `prem_vs_mark_ema_snr` 恒为 `0.000` 的隐蔽失真），并在 `:00.05s` Phase-B 同步刷新 `fut_prev` 与 `s1_c59`；线上实测推理 **`24.2 ms`**（总相位 **`96 ms`**）。
- **双盲测金库全胜（严格 5 槽位）**：
  - **91 天 Vault-1（`2026-09-09..12-08`）**：`+1bp 60.04%` / **`+2.8bp 56.65% (+2.04% vs V8.1)`** / `+10.5 U/d`；
  - **17 天处女 Vault-2（`2026-12-09..12-25`）**：`+1bp 62.41%` / **`+20.2 U/d (+27% vs V8.1)`**。

### 3. 测试机 16.80h 同流实时赛马验收（真实行情、零事后调整）

| 赛马轨道（5 槽位、5U/单、同 8 所行情流） | 成交单数 | `+1s` 真实胜率 | `+2s` 压力胜率 | `+1s` 净盈亏 | `+1s` 平均滑点 | 分引擎明细 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 守擂 Track A（原实盘 `V8.1 + 1s V2.1 @ T.870s`） | `30` 单 | `66.67%` | `53.33%` (`-6.0 U`) | `+30.0 U` | `+3.69 bp` | 1m `33.3% (-6U)` · 1s `70.4% (+36U)` |
| **攻擂 Track B（现役 `V8.2 + 1s V2.3 @ T.840s`）** | **`45` 单** | **`73.33%`** | **`60.00%` (`+18.0 U`)** | **`+72.0 U` (`2.4×`)** | **`+2.43 bp`** | **1m `73.3% (+24U)` · 1s `73.3% (+48U)`** |

---

## 二、清晰仓库目录结构

```text
binanceEventFutures/
├── README.md                        # 项目总览与现役 V8.2 + 1s V2.3 说明
├── versions/                        # 【历史版本完整归档】每代独立目录（代码 + 模型 + VERSION.md）
│   ├── README.md                    # 6 代全版本演进索引、跨池对比与回溯命令
│   ├── v7.0_1s-v1/                  # V7.0 6家族 + 1s V1 静态轮询
│   ├── v7.1_1s-v1.5/                # V7.1 100%镜像反对称 + 1s V1.5 事件驱动12bp + live_hub
│   ├── v8.0_1s-v2/                  # V8.0 两阶段<0.1s 8家族 + 1s V2 动态权重 + 自动复利/休市保护
│   ├── v8.1_1s-v2.1/                # V8.1 48h解冻+600s防叠单 + 1s V2.1 T.870s亚秒狙击
│   ├── v8.2_1s-v2.2/                # V8.2 10/30m滑点元校准+L2修复 + 1s V2.2 Perp50+爆仓否决 @ T.840s
│   └── v8.2_1s-v2.3/                # 【现役生产】V8.2 + 1s V2.3 波动点火+现货永续对齐+多尺度防追高 @ T.840s
├── live_hub/                        # 多账户共享检测 + 零延迟并发实盘中枢（当前 V8.2 + 1s V2.3，无密钥）
│   ├── feeds_1s.py                  # 共享 8 成分所 + 永续 + 三所强平流（含 V2.1 / V2.2 / V2.3 追踪器类）
│   ├── hub_v7_engine.py             # 共享 V8.2 两阶段 (<0.1s) 10/30m 引擎 + 实时 L2 prem_open 修复
│   ├── hub_trader.py                # 并发扇出执行器 + T.840s 亚秒狙击 + 5槽位预留 + 休市保护 + TG 推送
│   ├── hub_web.py                   # 公开看板 API + TOTP 7天鉴权管理 API
│   ├── hub_store.py                 # SQLite WAL 多账户配置、动态复利仓位与订单存储
│   ├── hub_crypto.py                # AES-256 凭证加解密与抓包解析
│   ├── binance_event_client.py      # 币安事件合约异步长连接客户端与 401/403 认证失效检测
│   ├── ctl.py                       # 运维 CLI 工具
│   ├── static/                      # 独立轻量展示页与响应式卡片管理后台静态资源
│   └── test_arena/                  # 24/7 纯模拟双轨 5 槽位赛马引擎（Champion vs Challenger）
├── research_v8/                     # V8 八家族特征工程、FiLM/连续收益模型、两阶段推理与盲测导出
├── research_v82/                    # V8.2 + 1s V2.2 28 轮自主迭代、双金库封条验证与 5 槽位联合调度
├── research_v83/                    # V8.2 + 1s V2.3 波动点火/现货永续对齐/80%胜率极限研究与扩展盲测
├── docs/                            # 架构设计与零泄漏盲测研发报告
│   ├── TRAINING_DESIGN.md           # 完整算法架构、镜像对称证明与反泄漏取证设计文档
│   ├── V82_RD_AND_BLIND_VAULT_REPORT.md   # V8.2 + 1s V2.2 28 轮迭代与三金库盲测终审报告
│   └── V83_80WR_RESEARCH_REPORT.md        # V8.2 + 1s V2.3 深度再优化与 80% 胜率物理边界研报
├── models/                          # 已导出的 V8 + V7.1 + 1s 生产实盘权重（10m/30m/60m + 1s）
├── reports/                         # 91天严格样本外基线回测报表与成交明细 CSV
├── record_1s_shadow_index.py        # 24/7 三所全量 633 列 1s 微观行情 + Bybit Event Odds 录制器（按小时分片）
├── record_l2_metrics.py             # 24/7 三所全量 437 列 1m 深度、期权 IV 曲面、币本位基差与多空比录制器
├── config.py / features.py / models_core.py / backtest_engine.py / train_and_backtest.py
├── download_data.py / download_multipair.py / download_external_spot.py / download_spot_1s_micro.py
├── live_paper_trader.py / live_1s_shadow_paper_trader.py / train_1s_shadow_model.py / order_executor.py
└── requirements.txt
```

---

## 三、快速上手与安全规范

### 1. 安装依赖与复现研究

```bash
pip install -r requirements.txt

# 1) 24/7 三所全量 1s / 1m 高频微观行情录制
python record_1s_shadow_index.py --flush-sec 60
python record_l2_metrics.py

# 2) 复现 V8.2 + 1s V2.3 五道防泄漏/镜像门禁与扩展盲测
python research_v83/step4_5_frontier_and_gates.py
python research_v83/step6_oneshot_holdout_v23.py
```

### 2. 多账户实盘中枢（`live_hub/`）敏感配置隔离

- 敏感配置全部通过运行时受保护文件（`chmod 600`）或环境变量注入，**严禁提交进仓库**：
  - `admin_auth.env`：`ADMIN_TOTP_SECRET`
  - `telegram_alert.env`：`TG_BOT_TOKEN`、`TG_ALERT_CHAT_ID`、`TG_ORDER_CHAT_ID`、`TG_ORDER_THREAD_ID`
  - `storage.key`：本地 AES-256 加密密钥（加密 `data/hub.db` 中的交易凭证）。

详细研发与盲测报告请见 [docs/V83_80WR_RESEARCH_REPORT.md](docs/V83_80WR_RESEARCH_REPORT.md)、[docs/V82_RD_AND_BLIND_VAULT_REPORT.md](docs/V82_RD_AND_BLIND_VAULT_REPORT.md) 与 [versions/README.md](versions/README.md)。
