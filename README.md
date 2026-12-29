# Binance Event Futures — V8.3 (10m-ONLY) Zero-Drift Two-Phase (<0.1s) Mirror-Antisymmetric Quantitative Trading System (BTCUSDT & ETHUSDT)

纯 Python 高性能币安事件合约（**Binance Event Contracts，官方合约指数价 Futures Index Price 结算，平局判输**）预测、回测与多账户并发实盘交易系统，仅面向 **`BTCUSDT`** 与 **`ETHUSDT`**，现役实盘聚焦高抗滑点 **`10m-ONLY`（80% 赔率）**（`30m` 仅作静默跨周期上下文特征，不发单；`1s` 策略因真实成交机制滑点问题保持全局关闭）。

系统采用 **`V8.3` 全八家族两阶段 `<0.1s` 单调约束混合二阶元校准引擎** + **Phase-1 实盘特征零漂移链路（进程内币安现货 `@kline_1s` WS 累加器 + 币安官方死区 `IMN=25,000` L2 溢价 + `:59.999s` O(1) 相位修补，离线-线上漂移从 `12.49%` 压至 `0.40%`）**，全链路严格零未来泄漏（未来篡改误差 **`0.000e+00`**、双币种镜像反对称误差 **`<= 1.65e-9`**、`P(UP|0) == 0.500000`），内置 `live_hub/` 多账户共享检测 + 跨引擎反向互斥锁 + `6.0bp` 同向防追高滑点护盾 + 周末/8h 费率黑窗冻结自适应队列 + 自动复利阶梯凯利 + 零延迟并发下单中枢。

> **清晰版本管理**：根目录始终保留**当前最新现役生产版本（`V8.3 10m-ONLY`）**；全部 **7 个**历史与现役里程碑快照均完整保存于 [`versions/`](./versions/README.md)（`v7.0_1s-v1` → `v7.1_1s-v1.5` → `v8.0_1s-v2` → `v8.1_1s-v2.1` → `v8.2_1s-v2.2` → `v8.2_1s-v2.3` → `v8.3_10m-only`），方便后续迭代、复现与对比。

---

## 一、现役生产版本（`V8.3 10m-ONLY`）核心升级与重滑点实证验真

### 1. `V8.3` 核心技术升级（`research_v83/` + `live_hub/hub_v7_engine.py`）

- **Phase-1 实盘特征零漂移（`12.49% -> 0.40%`，零过拟合纯增量）**：
  - 进程内订阅 5 路币安现货 `@kline_1s` WebSocket（`Spot1sWsAccumulator`，含 `sec=0` 丢包防未来填充），消除 `s1_*` 1 分钟滞后；
  - 对齐币安官方死区溢价公式 `l2_official_premium_index(imn_usd=25000.0)` 并抓取 `:58..:59.999s` 实时盘口；
  - `:00.05s` Phase-B 精确 O(1) 修补 `:59.999s` `fut_prev / spot_prev / idx_prev / prem_prev / bs` 及滚动方差，线上实盘整点推理仅 **`23–28 ms`**（总相位 **`111–124 ms`**）。
- **单调约束 2 层 LightGBM 混合元校准（`V83SuperEnsemble`）**：
  - 在 9 个严格镜像反对称基础头之上，引入 30% 单调约束 2 层 LightGBM 混合元模型捕捉 `|z| × log_sig10 × fam_agree` 抗重滑点非线性交互，双币种 `prob_err <= 8.83e-11`；
  - 基于严格样本外纯工作日（零周末/零 8h 黑窗）数据重铸 `python_v83_adaptive_confs_1m.npy`（`5,760` 行，`10m-ONLY`, `td=35`, `floor=0.590`，启动阈值 `59.23%`）。
- **全套 P0+P1 实盘风控保护**：
  - `hub_trader.py`：跨引擎反向互斥锁（`cross_engine_opp_mutex`）、`v7_chase_lead_guard <= 6.0bp` 同向防追高护盾、`120s/600s` pre-RTT 冷却与 `SKIP_RISK` 日志、暂停账户静音 401 Telegram 告警、`shadow_1s_engine_enabled=false`；
  - `hub_web.py`：手动开仓（`source='account'`）不计入机器人胜率/盈亏/收益曲线、配置文件原子写入（`os.replace`）；
  - `hub_v7_engine.py`：周末与 8h 资金费率黑窗自动冻结 `adapt.observe()`（`should_observe_adaptive`）、`_LAST_GOOD_CFG` 容错缓存、`v7_horizons` 热重载。

### 2. 三大独立基准重滑点实证（`10m-ONLY, td=35, fl=0.590`，平局判负，5U/单）

| 独立验证区间 | V8.2 日均单量 / `+2.0bp` / `+2.8bp` | **V8.3 日均单量 / `+2.0bp` / `+2.8bp`** | 重滑点胜率增益 (`+2.0 / +2.8bp`) | 日均 EV 增益 (`+2.0 / +2.8bp`) |
| :--- | :---: | :---: | :---: | :---: |
| **Pre-Test**（`2026-06-15..09-08`, 62工作日） | `14.8/d` · `63.37%` · `61.41%` | **`13.7/d` · `64.51%` · `62.63%`** | **`+1.14%` / `+1.22%`** | **`+0.63` / `+0.92 U/d`** |
| **Tier-1 122天历史处女金库**（`2025-08..11`） | `1.4/d` · `63.33%` · `60.83%` | **`0.9/d` · `68.42%` · `65.79%`** | **`+5.09%` / `+4.96%`** | **`+0.05` / `+0.15 U/d`** |
| **Q4 2026 冻结 OOS**（`01..09 -> 10..12`, 无护盾） | `19.4/d` · `59.63%` · `58.55%` | **`19.2/d` · `60.17%` · `58.82%`** | **`+0.53%` / `+0.27%`** | **`+0.84` / `+0.40 U/d`** |
| **Q4 2026 + 实盘 `6.0bp` 防追高护盾** | `18.7/d` · `59.55%` · `58.51%` | **`18.5/d` · `60.35%` · `59.04%`** | **`+0.80%` / `+0.53%`**（BTC **`+2.16%`**） | **`+1.30` / `+0.80 U/d`** |

---

## 二、清晰仓库目录结构

```text
binanceEventFutures/
├── README.md                        # 项目总览与现役 V8.3 (10m-ONLY) 说明
├── versions/                        # 【历史版本完整归档】每代独立目录（代码 + 模型 + VERSION.md）
│   ├── README.md                    # 7 代全版本演进索引、跨池对比与回溯命令
│   ├── v7.0_1s-v1/                  # V7.0 6家族 + 1s V1 静态轮询
│   ├── v7.1_1s-v1.5/                # V7.1 100%镜像反对称 + 1s V1.5 事件驱动12bp + live_hub
│   ├── v8.0_1s-v2/                  # V8.0 两阶段<0.1s 8家族 + 1s V2 动态权重 + 自动复利/休市保护
│   ├── v8.1_1s-v2.1/                # V8.1 48h解冻+600s防叠单 + 1s V2.1 T.870s亚秒狙击
│   ├── v8.2_1s-v2.2/                # V8.2 10/30m滑点元校准+L2修复 + 1s V2.2 Perp50+爆仓否决 @ T.840s
│   ├── v8.2_1s-v2.3/                # V8.2 + 1s V2.3 波动点火+现货永续对齐+多尺度防追高 @ T.840s
│   └── v8.3_10m-only/               # 【现役生产】V8.3 单调混合Meta + 0.40%零漂移 + 10m-ONLY + P0/P1全防护
├── live_hub/                        # 多账户共享检测 + 零延迟并发实盘中枢（当前 V8.3 10m-ONLY，无密钥）
│   ├── feeds_1s.py                  # 共享 8 成分所 + 永续 + 三所强平流（默认关闭 1s 下单，仅作实时行情与否决源）
│   ├── hub_v7_engine.py             # 共享 V8.3 两阶段 (<0.1s) 零漂移引擎（@kline_1s + 官方死区 L2 + 休市冻结队列）
│   ├── hub_trader.py                # 并发扇出执行器 + 反向互斥锁 + 6bp 防追高护盾 + pre-RTT冷却 + TG 推送
│   ├── hub_web.py                   # 公开看板 API（剔除手动单统计）+ TOTP 7天鉴权管理 API + 原子写配置
│   ├── hub_store.py                 # SQLite WAL 多账户配置、动态复利仓位与订单存储
│   ├── hub_crypto.py                # AES-256 凭证加解密与抓包解析
│   ├── binance_event_client.py      # 币安事件合约异步长连接客户端与 401/403 认证失效检测
│   ├── audit_1s_lockin.py           # 独立只读锁价延迟与滑点审计脚本
│   ├── ctl.py                       # 运维 CLI 工具
│   ├── static/                      # 独立轻量展示页与响应式卡片管理后台静态资源
│   └── test_arena/                  # 24/7 纯模拟双轨 5 槽位赛马引擎（Champion vs Challenger）
├── research_v8/                     # V8 八家族特征工程、FiLM/连续收益模型、两阶段推理与盲测导出
├── research_v82/                    # V8.2 + 1s V2.2 28 轮自主迭代、双金库封条验证与 5 槽位联合调度
├── research_v83/                    # V8.3 单调混合Meta、Phase-1零漂移、Tier-1 122天处女金库与Q4冻结盲测完整套件
├── docs/                            # 架构设计与零泄漏盲测研发报告
│   ├── TRAINING_DESIGN.md           # 完整算法架构、镜像对称证明与反泄漏取证设计文档
│   ├── V82_RD_AND_BLIND_VAULT_REPORT.md   # V8.2 + 1s V2.2 28 轮迭代与三金库盲测终审报告
│   ├── V83_80WR_RESEARCH_REPORT.md        # V8.2 + 1s V2.3 深度再优化与 80% 胜率物理边界研报
│   ├── V83_FULL_RD_AND_BLIND_AUDIT.md     # V8.3 全量消融、6道门禁、Tier-1 & Q4 重滑点盲测英文全本报告
│   └── V83_WALKTHROUGH_CN.md              # V8.3 中文终审细账与实盘上线核对清单
├── models/                          # 已导出的 V8.3 + V8 + V7.1 + 1s 生产实盘权重（10m/30m/60m + 1s）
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

# 2) 复现 V8.3 全部 6 道零泄漏/镜像反对称门禁与实盘-离线零漂移验证
python research_v83/test_v83_gates.py --check-exported
python research_v83/test_v83_train_serve_parity.py
```

### 2. 多账户实盘中枢（`live_hub/`）敏感配置隔离

- 敏感配置全部通过运行时受保护文件（`chmod 600`）或环境变量注入，**严禁提交进仓库**：
  - `admin_auth.env`：`ADMIN_TOTP_SECRET`
  - `telegram_alert.env`：`TG_BOT_TOKEN`、`TG_ALERT_CHAT_ID`、`TG_ORDER_CHAT_ID`、`TG_ORDER_THREAD_ID`
  - `storage.key`：本地 AES-256 加密密钥（加密 `data/hub.db` 中的交易凭证）。

详细研发与盲测报告请见 [docs/V83_WALKTHROUGH_CN.md](docs/V83_WALKTHROUGH_CN.md)、[docs/V83_FULL_RD_AND_BLIND_AUDIT.md](docs/V83_FULL_RD_AND_BLIND_AUDIT.md)、[docs/V82_RD_AND_BLIND_VAULT_REPORT.md](docs/V82_RD_AND_BLIND_VAULT_REPORT.md) 与 [versions/README.md](versions/README.md)。
