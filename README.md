# Binance Event Futures — V8.1 Two-Phase (<0.1s) 8-Family Mirror-Antisymmetric & 1s V2.1 Sub-Second Sniper Live System (BTCUSDT & ETHUSDT)

纯 Python 高性能币安事件合约（**Binance Event Contracts，官方合约指数价 Futures Index Price 结算，平局判输**）预测、回测与多账户并发实盘交易系统，仅面向 **`BTCUSDT`** 与 **`ETHUSDT`**，覆盖 **`10m`（80% 赔率）**、**`30m`（85% 赔率）**、**`60m`（85% 赔率）**。

系统采用 **双轨协同架构（Track A 毫秒级 1s V2.1 动态权重 + `T.870s` 亚秒狙击引擎 + Track B V8.1 全八家族两阶段 `<0.1s` 严格镜像反对称多周期超级集成）**，全链路严格零未来泄漏，内置 `live_hub/` 多账户共享检测 + 5 槽位慢周期限流（`30m<=1, 60m<=1`）+ `600s` 同币同向跨周期防叠单锁 + 1s 反向冲突否决 + 自动复利阶梯凯利 + 周末/费率整点休市保护 + 零延迟并发下单中枢。

> **多版本历史快照**：根目录始终保持最新现役版本（`V8.1 + 1s V2.1`）；所有历史里程碑与当前版本均已独立归档至 [`versions/`](./versions/README.md) 目录（`v7.0_1s-v1`、`v7.1_1s-v1.5`、`v8.0_1s-v2`、`v8.1_1s-v2.1`），方便随时对比或回滚。

---

## 〇、V8.1 + 1s V2.1 现役版本核心升级与实证验真

### 1. Track A：`1s V2.1` 动态权重 + 零参数 `T.870s` 亚秒狙击引擎（`feeds_1s.py` + `hub_trader.py`）

- **纯只读亚秒狙击触发（零新增策略参数，彻底消除 `+2s` 锁价漂移）**：
  - 在 `DynamicV2AssetTracker`（支持 `cb_usd` 100% 实时补位、在线交易所动态权重重归一化、双外盘永续与跨币种协同，镜像误差 `2.35e-12`）基础上，新增零状态副作用的 `peek_subsecond()` 评估器与 `subsecond_sniper_loop()`；
  - 于每整秒前 **`T.870s`**（比整秒提前 `130ms`）对已达标信号（`score >= 0.70` 且 `lead >= 10bp`）提前并发下单，使网络往返后精确落在 `T+1s` 结算指数锁价，并输出 `[1s LOCK AUDIT]` / `[SNIPER_SLIP_OVER]` 实时锁价核对日志；
  - 同步落盘 65s 因果价格动量遥测（`bin_gap_bps`、`mom10_bps`、`mom60_bps`，默认仅采集不截断）。
- **4.78 天（`114.79h / 412,748s`）全版本同口径 5 槽位严格零泄漏回测（`10m` 80% 赔率、`180s` 冷却）**：

| 版本 | 核心触发与门槛 | 总单数 (日均) | 平均锁价滑点 | 严格胜率 | 单笔 ROI | 累计盈亏（5U/单） | 日均盈亏（5U/单） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1s V1` | 整秒轮询 `thr=0.55`（`+2s`） | 725 (151.6/d) | +6.07 bp | 59.17% | +6.51% | +236.0 U | +49.3 U/d |
| `1s V1 (0.70)` | 整秒轮询 `thr=0.70`（`+2s`） | 423 (88.4/d) | +7.65 bp | 61.23% | +10.21% | +216.0 U | +45.2 U/d |
| `1s V1.5` | 事件驱动 `thr=0.70 + 12bp`（`+2s`） | 184 (38.5/d) | +12.20 bp | 59.24% | +6.63% | +61.0 U | +12.8 U/d |
| `1s V2` | 动态权重 `thr=0.70 + 10bp`（`+2s`） | 233 (48.7/d) | +10.89 bp | 60.94% | +9.70% | +113.0 U | +23.6 U/d |
| **`1s V2.1`** | **动态权重 `10bp` + `T.870s` 狙击（87/13 无偏）** | **233 (48.7/d)** | **+5.90 bp** | **70.65%**（纯 `+1s`: `72.10%`） | **+27.17%** | **+316.6 U** | **+66.2 U/d** |

- 对比 `1s V2`：相同 `233` 笔信号（多头 `51.1%`）无偏胜率 **`+9.71%`**、滑点 **`-4.99 bp`**、净收益 **`2.80×`**（McNemar 检验 `+26 / -0`，`p = 3.0e-8`）。

### 2. Track B：`V8.1` 八家族两阶段 `<0.1s` 镜像反对称分钟引擎（`research_v8/` + `live_hub/hub_v7_engine.py`）

- **两阶段极速评估（提速 60–79×，零训练/实盘漂移）**：
  - **Phase A（`:52.5s–:53.0s` 后台预计算）**：完整构建 1,650 行 V8 特征矩阵 + 7D 宏观（`10,200m`）+ 24h 5m 指标 + 12 档 L2 深度 + Deribit DVOL + 滚动标量基线 `pre_ctx`；
  - **Phase B（`:00.05s` `@markPrice@1s` 事件唤醒）**：`<0.5 ms` 精确补丁 `:00` 开盘指数/基差/8 所实时 BBO + 单次 4 行批量镜像推理，实盘实测耗时 **`19–28 ms`**。
- **V8.1 实盘风控与阈值精修**：
  - **48h 自适应阈值解冻**：`CausalAdaptiveThreshold` 滚动窗口由 `168h`（7 天）改为 `48h`（`17,280` 条），配合保底门槛 `v7_min_threshold = 0.595`，避免高波动期后阈值长期卡死高位；
  - **跨周期防叠单与槽位治理**：收紧慢周期上限为 **`30m <= 1, 60m <= 1`**，并在并发锁 `trade_lock` 内新增 **`600s` 同币同向跨周期防叠单锁** + 1s 反向冲突否决（`v7_shadow_veto_thr = -0.15`）；
  - **8 家族 9 头正交集成 + 严格偶函数 Meta 校准器**：在 V7.1 6 家族基础上加入纯 NumPy 代数精确反对称 `BaggedAntiSymFiLMNet`、`MirrorContinuousReturnGBDT`、`bohn_pruned` 与 `meta_pure_epi`；三周期实测 `max|z(x)+z(T(x))| <= 3.42e-9`、`P(UP|0) == 0.500000`、未来数据篡改测试 `max_diff = 0.000e+00`。
- **91 天 Blind OOS（`2026-09-09 ~ 2026-12-08`，严格 Binance 5 单槽位硬约束）**：
  - 标准档（`td=100`）：**`WR = 62.75%`**（vs V7.1 `61.35%`，`+1.40%`）、**`ROI = +13.93%`**、最差单月 **`61.84%`**、多空占比 **`48.4%`**；
  - 高精稳健档（`td=70`）：日均 `36.3 单`、**`WR = 63.85%`**、`ROI = +15.95%`、叠加 `+2.8 bp` 滑点仍保持 **`55.91%`** 正盈利、最差单月 **`62.62%`**。

### 3. 实盘资金管理、休市保护与三所全量微观数据录制

- **动态仓位与品种削顶**：支持 `自动复利`（激进增强阶梯凯利 + A+ 强信号 `1.25x` + `18%` 事件回撤软刹车）、`固定金额`、`自定义百分比` 三档模式，按币安品种实时上下限自动取整削顶（BTC `<=250U` / ETH `<=125U`）。
- **交易所休市与整点延迟保护**：自动识别币安事件合约每周休市（周六 08:00 ~ 周一 08:00 UTC+8）及 `00:00 / 08:00 / 16:00` 资金费率整点停单窗口，停单期间保持 24/7 信号检测与录制持续运行。
- **三所全量高精度录制器**：`record_1s_shadow_index.py`（633 列 1s，含 Binance / Bybit / Gate / OKX / Kraken / Bitstamp / Coinbase 盘口、逐笔主动流、强平流、200 档 L2 与 Bybit 实时 Event Odds，按小时分片）+ `record_l2_metrics.py`（437 列 1m，含多所期权 IV 曲面、币本位基差与多空比）。

---

## 一、历史基线对比（V7.1 91 天无槽位约束与单边行情回放）

- **V7.1 全 6 流 91 天样本外（无槽位约束，详见 `reports/backtest_summary.json`）**：

| 组合与模式 | 日均单量 | 91天总单数 | 等权胜率 | 1/4 Kelly 资金胜率 | 91天 PnL (等权 / Kelly) | ROI (等权 / Kelly) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V7.1 全 6 流（10m+30m+60m）7天自适应** | **98.4/d** | 8,956 | **62.53%** | **62.83%** | **+6,073.5 / +12,530.5** | **+13.56% / +14.18%** |
| V7.1 全 6 流（固定阈值 `0.6077`） | 100.0/d | 9,100 | **62.59%** | — | **+6,246.2** | **+13.73%** |
| V7.1 全 6 流（7天自适应 `@50/d`） | 49.2/d | 4,481 | **63.87%** | **64.04%** | +3,535.0 / +8,003.6 | +15.78% / +16.16% |
| V7.1 全 6 流（7天自适应 `@25/d`） | 25.2/d | 2,294 | **64.91%** | **65.11%** | +2,007.0 / +4,978.1 | +17.50% / +17.90% |
| V7.1 全 6 流（7天自适应 `@10/d`） | 10.1/d | 921 | **66.45%** | **66.31%** | +925.2 / +2,464.5 | +20.09% / +19.86% |

- **24 小时单边拉升实盘回放（BTC `+6.32%` / ETH `+5.08%`）**：`conf >= 0.595` 下由 V7.0 的 `60.00%` 提升至 V7.1 的 **`75.47%`（+15.47%）**。

---

## 二、仓库目录结构

```text
binanceEventFutures/
├── versions/                        # 历史与现役独立版本归档目录（完整代码 + 对应模型 + VERSION.md）
│   ├── README.md                    # 全版本演进总览、零泄漏对比表与回溯指南
│   ├── v7.0_1s-v1/                  # V7.0 6家族 + 1s V1 静态轮询（commit 5f7b019）
│   ├── v7.1_1s-v1.5/                # V7.1 100%镜像反对称 + 1s V1.5 事件驱动12bp + live_hub（commit 6e79837）
│   ├── v8.0_1s-v2/                  # V8.0 两阶段<0.1s 8家族 + 1s V2 动态权重 + 自动复利/休市保护（commit dcd0747）
│   └── v8.1_1s-v2.1/                # 【现役】V8.1 48h解冻+600s防叠单 + 1s V2.1 T.870s亚秒狙击（commit 4f4e846）
├── config.py                        # 便携路径、币种、周期与赔率配置（80% / 85%）
├── features.py                      # V7 双表征零泄漏特征工程（441 线性 + 198 抗伪单 GBDT/MLP + 25 前瞻波动率）
├── models_core.py                   # V7.1 全六家族严格镜像反对称集成 + AntiSymMLP + ForwardMagnitudeModel
├── backtest_engine.py               # 向量化帕累托、严格不重叠、因果自适应组合、1/4 分数凯利评估
├── train_and_backtest.py            # V7.1 91天严格样本外滚动训练、回测与实盘模型导出
├── order_executor.py                # 可插拔零延迟下单接口（PaperOnly / CustomApi + RiskGuard 熔断器）
├── live_1s_shadow_paper_trader.py   # 1s 8 成分所影子指数单机模拟盘
├── live_paper_trader.py             # 1m 多周期单机模拟盘
├── record_1s_shadow_index.py        # 24/7 三所全量 633 列 1s 高频微观行情 + Bybit Event Odds 录制器（按小时分片）
├── record_l2_metrics.py             # 24/7 三所全量 437 列 1m 深度、期权 IV 曲面、币本位基差与多空比录制器
├── train_1s_shadow_model.py         # 1s 真实指数零漂移滚动训练器与 +0s/+1s/+2s/+5s 延迟压测
├── live_hub/                        # 多账户共享检测 + 零延迟并发下单实盘中枢（现役 V8.1 + 1s V2.1，无凭证/无密钥）
│   ├── binance_event_client.py      # 币安事件合约异步长连接客户端（自动识别 401/403 与认证失效错误码）
│   ├── feeds_1s.py                  # 共享 8 成分所 + 永续 1s V2.1（DynamicV2AssetTracker + 只读 peek_subsecond + 动量遥测）
│   ├── hub_crypto.py                # AES-256 凭证加解密与抓包头自动解析
│   ├── hub_store.py                 # SQLite WAL 多账户配置、动态仓位模式、进行中/历史订单与信号日志存储
│   ├── hub_trader.py                # 并发扇出执行器 + T.870s 亚秒狙击 + 600s 跨周期锁 + 休市保护 + Telegram 信号推送
│   ├── hub_v7_engine.py             # 共享 V8.1 两阶段 (<0.1s) 评估引擎 + 48h 自适应阈值 + 1s 反向冲突否决
│   ├── hub_web.py                   # 公开看板 API + TOTP 7天鉴权多账户管理 API
│   ├── ctl.py                       # 运维 CLI 工具
│   ├── test_arena/                  # 24/7 纯模拟双轨 5 槽位赛马引擎（Champion V7.1+1s vs Challenger V8.1+1s V2.1）
│   └── static/                      # 独立轻量展示页与响应式卡片管理后台静态资源
├── research_v8/                     # V8 八家族特征工程、FiLM/连续收益模型、两阶段推理、严格 5 槽位盲测与导出脚本
├── download_data.py                 # Binance Vision 1m K线 / 5m 指标 / 12档深度 / 资金费率批量下载
├── download_multipair.py            # 多交易对（FDUSD/USDC/ETHBTC/SOL/BTCDOM）下载
├── download_external_spot.py        # 5 大零泄漏验证外部成分所历史分钟线下载
├── download_spot_1s_micro.py        # 币安 1s 现货微观结构聚合成 1m 特征下载
├── docs/TRAINING_DESIGN.md          # 完整算法架构、镜像对称证明与反泄漏取证设计文档
├── models/                          # 已导出的 V8 + V7.1 + 1s 生产实盘权重（10m/30m/60m + 1s）
└── reports/                         # 91天严格样本外完整回测报表与成交明细 CSV
```

---

## 三、快速上手

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动本机模拟盘或 24/7 多所行情录制

```bash
# 1. 启动 1 秒 8 成分所影子指数单机模拟盘（抗 +1s/+2s 实盘延迟推荐 threshold=0.70）
python live_1s_shadow_paper_trader.py --threshold 0.70 --cooldown-sec 180 --proxy direct

# 2. 启动 1 分钟多周期单机模拟盘（全 6 流因果自适应 + 59% 保底 + 1/4 凯利）
python live_paper_trader.py --mode 1m --adaptive-daily 100 --kelly-sizing --proxy direct

# 3. 启动 24/7 三所全量 1 秒 / 1 分钟高频微观行情录制器
python record_1s_shadow_index.py --flush-sec 60
python record_l2_metrics.py
```

### 3. 复现训练与 91 天盲测

```bash
# 1) 批量拉取历史数据（缓存至 data/cache/）
python download_data.py
python download_multipair.py
python download_external_spot.py
python download_spot_1s_micro.py

# 2) V7.1 基准训练与回测
python train_and_backtest.py

# 3) V8 八家族两阶段模型严格 5 槽位盲测与实盘导出
python research_v8/run_v8_blind_oos_and_export.py
```

### 4. 多账户实盘中枢（`live_hub/`）环境变量说明

- 敏感配置全部通过运行时受保护文件（`chmod 600`）或环境变量注入，**绝不写入仓库**：
  - `admin_auth.env`：`ADMIN_TOTP_SECRET=<Google Authenticator Base32 密钥>`
  - `telegram_alert.env`（可选）：`TG_BOT_TOKEN=<Bot Token>`、`TG_ALERT_CHAT_ID=<凭证告警私信 chat_id>`、`TG_ORDER_CHAT_ID=<信号推送群组 chat_id>`、`TG_ORDER_THREAD_ID=<话题 ID>`
  - `storage.key`：首次启动自动生成的本地 AES-256 加密密钥。

详细算法原理、反泄漏取证记录与镜像对称设计请见 [docs/TRAINING_DESIGN.md](docs/TRAINING_DESIGN.md)，历史版本明细请见 [versions/README.md](versions/README.md)。
