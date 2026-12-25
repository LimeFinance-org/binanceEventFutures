# Binance Event Futures — V8.0 Two-Phase (<0.2s) 8-Family Mirror-Antisymmetric & 1s V2 Dynamic-Weight Live System (BTCUSDT & ETHUSDT)

纯 Python 高性能币安事件合约（**Binance Event Contracts，官方合约指数价 Futures Index Price 结算，平局判输**）预测、回测与多账户并发实盘交易系统，仅面向 **`BTCUSDT`** 与 **`ETHUSDT`**，覆盖 **`10m`（80% 赔率）**、**`30m`（85% 赔率）**、**`60m`（85% 赔率）**。

系统采用 **双轨协同架构（Track A 毫秒级 1s V2 动态权重 8 所影子指数引擎 + Track B V8.0 全八家族两阶段 `<0.1s` 严格镜像反对称多周期超级集成）**，全链路严格零未来泄漏，内置 `live_hub/` 多账户共享检测 + 5 槽位慢周期限流（`60m<=1, 30m<=2`）+ 1s 反向冲突否决 + 零延迟并发下单中枢（支持 AES-256 加密凭证、独立策略/资金开关与 Telegram 实时新单/凭证失效告警）。

---

## 〇、V8.0 + 1s V2 核心升级与 91 天盲测验真

### 1. Track B：V8.0 八家族两阶段 `<0.1s` 镜像反对称分钟引擎（`research_v8/` + `live_hub/hub_v7_engine.py`）

- **两阶段极速评估（提速 60–79×）**：
  - **Phase A（`:52.5s–:53.0s` 后台预计算）**：完整构建 1,650 行 V8 特征矩阵 + 7D 宏观（`10,200m`）+ 24h 5m 指标 + 12 档 L2 深度 + Deribit DVOL + 滚动标量基线 `pre_ctx`，零近似且离开 `:00` 关键路径；
  - **Phase B（`:00.05s` `@markPrice@1s` 事件唤醒）**：`<0.5 ms` 精确补丁 `:00` 开盘指数/基差/8 所实时 BBO + 单次 4 行批量镜像推理，线上实测耗时 **`20–36 ms`**（`:00.10s–:00.12s` 发出信号），较旧版 `:04.5s` 提前约 **4.4 秒** 锁价。
- **8 家族 9 头正交集成 + 严格偶函数 Meta-Labeler**：
  - 在 V7.1 6 家族基础上新增纯 NumPy 代数精确反对称 **`BaggedAntiSymFiLMNet`**（门控双线性网络）与 **`MirrorContinuousReturnGBDT`**（LightGBM Huber + CatBoost RMSE 连续波动归一化收益回归）及置换去噪线性头 `bohn_pruned`；
  - 新增严格偶函数二阶认知不确定性 Meta 校准器（`meta_pure_epi`），三周期实测 `max|z(x)+z(T(x))| <= 2.55e-10`、`P(UP|0) == 0.500000`、`max_diff = 0.00e+00`（未来篡改测试零泄漏）；
  - 实盘默认高精稳健档：`v7_adaptive_daily = 70`、`v7_min_threshold = 0.580`、5 槽位慢周期限流（`60m<=1, 30m<=2`）+ 实时 1s 反向冲突否决（`v7_shadow_veto_thr = -0.15`），均支持 `/live/admin` 后台热改。
- **91 天 Blind OOS（`2026-09-09 ~ 2026-12-08`，严格 Binance 5 单槽位硬约束）**：
  - 标准档（`td=100`）：**`WR = 62.75%`**（vs V7.1 `61.35%`，`+1.40%`）、**`ROI = +13.93%`**（`+2.60%`）、最差单月 **`61.84%`**（`+3.70%`）、多空占比 **`48.4%`**；
  - 高精稳健档（`td=70`）：日均 `36.3 单`、**`WR = 63.85%`**、`ROI = +15.95%`、叠加 `+2.8 bp` 滑点仍保持 **`55.91%`** 正盈利、最差单月 **`62.62%`**。

### 2. Track A：1s V2 动态权重影子指数引擎（`DynamicV2AssetTracker`）

- 升级 `feeds_1s.py` 与 `hub_trader.py` 为零参数精确镜像反对称 **`DynamicV2AssetTracker`**（镜像误差 `4.44e-15`）：支持 `cb_usd` 100% 实时补位、在线交易所动态权重重归一化、真实 NaN 中位数 + 8 所一致性 + 双外盘永续 + BTC/ETH 跨币种协同。
- **71.9 小时真实 `@markPrice@1s` 5 槽位回测**：`threshold = 0.70` 下 `lead >= 10bp`（实盘稳健默认）达 `52.2 单/天`、`+1s` 胜率 **`68.7%`**、`+2s` 抗延迟 **`59.0%`**；`lead >= 8bp` 达 `67.2 单/天`、`+1s` **`70.1%`**、`+2s` **`61.2%`**。

---

## 一、V7.1 基线对比与历史演进

### 1. Track B：V7.1 全六家族 100% 镜像反对称 1 分钟模型

相比 V7.0，V7.1 彻底消除了线性头与最外层校准器的单边空头截距偏置，并加固了长期实盘稳态：

- **100% 精确涨跌镜像反对称（`models_core.py`）**：
  - `FourHeadBohningEnsemble`（`bohn_full` / `bohn_core`）屏蔽非方向状态特征（波动率、资金费率倒计时、偶次交叉项、`is_eth`）与未去均值基差水平，采用零拷贝代数镜像配对求解（`fit_intercept=False`）+ 反对称推理 `0.5 * (z(x) - z(T_lin(x)))`；
  - 最外层 Platt 校准器强制 `fit_intercept=False`；
  - **实测数学指标（10m / 30m / 60m）**：`cal_int = 0.000000`、`P(UP | z=0) = 0.500000`、线性截距 `0.000000`、中性点输出 `0.000000`、随机镜像反射误差 `2.58e-09 ~ 4.17e-09`。
- **长期实盘数据不退化（`live_hub/hub_v7_engine.py` & `live_paper_trader.py`）**：
  - 主循环每 **20 分钟** 自动刷新 `fundingRate` 与 `/fapi/v1/time` 服务器时钟偏移；
  - 启动分页回补 **7D（`10,200m`）指数 + 3D（`4,500m`）合约/现货 K 线**，每分钟 `<20ms` 增量对齐 13 个 2D/3D/7D 长周期特征（与全量 10,500 行计算误差 `0.00e+00`，实盘评估耗时约 `1.5s` 无劣化）；
  - `CausalAdaptiveThreshold` 增加保底阈值下限 Floor（默认 `59.0%`），防止震荡期无底线降阈值硬凑单量。

**91 天严格零泄漏样本外表现（`2026-09-09 ~ 2026-12-08`，详见 `reports/backtest_summary.json`）**：

| 组合与模式 | 日均单量 | 91天总单数 | 等权胜率 | 1/4 Kelly 资金胜率 | 91天 PnL (等权 / Kelly) | ROI (等权 / Kelly) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V7.1 全 6 流（10m+30m+60m）7天自适应** | **98.4/d** | 8,956 | **62.53%** | **62.83%** | **+6,073.5 / +12,530.5** | **+13.56% / +14.18%** |
| V7.1 全 6 流（固定阈值 `0.6077`） | 100.0/d | 9,100 | **62.59%** | — | **+6,246.2** | **+13.73%** |
| V7.1 全 6 流（7天自适应 `@50/d`） | 49.2/d | 4,481 | **63.87%** | **64.04%** | +3,535.0 / +8,003.6 | +15.78% / +16.16% |
| V7.1 全 6 流（7天自适应 `@25/d`） | 25.2/d | 2,294 | **64.91%** | **65.11%** | +2,007.0 / +4,978.1 | +17.50% / +17.90% |
| V7.1 全 6 流（7天自适应 `@10/d`） | 10.1/d | 921 | **66.45%** | **66.31%** | +925.2 / +2,464.5 | +20.09% / +19.86% |
| V7.1 `10m + 30m` 7天自适应 | 99.2/d | 9,024 | 62.37% | 62.58% | +5,901.5 / +11,736.7 | +13.08% / +13.53% |

- **91 天样本外多空均衡**：`10m` 100 单/天中多头 `55.57%`（5,053 单）/ 空头 `44.43%`（4,040 单），`bohn_core` 样本外均值 `+0.00355`（多头占比 `49.94%`）。
- **24 小时单边拉升实盘行情回放对比（BTC `+6.32%` / ETH `+5.08%`）**：
  - `conf >= 0.585`：V7.0 `342 单 / 53.51%` → **V7.1 `117 单 / 67.52%`（+14.01%）**
  - `conf >= 0.595`：V7.0 `150 单 / 60.00%` → **V7.1 `53 单 / 75.47%`（+15.47%）**
  - `conf >= 0.600`：V7.0 `98 单 / 63.27%` → **V7.1 `34 单 / 79.41%`（+16.14%）**

### 2. Track A：1 秒 8 成分所实时影子指数引擎（抗实盘延迟门槛 `0.70`）

依据币安官方 `/fapi/v1/constituents` 接入 **全部 8 家成分现货所**（Binance、Bybit、OKX、Coinbase、Gate.io、KuCoin、Bitget、MEXC）+ Bybit/OKX 永续 + 币安官方合约指数（`@markPrice@1s`）。

针对真实 `+1s ~ +2s` 下单锁价延迟，综合 **65.9 小时 1 秒录制回放**、**30.8 小时前向模拟**与实盘成交数据，将 `shadow_1s_threshold` 从 `0.55` 升级至 **`0.70`**：

- **65.9 小时 1 秒录制回放（10m 周期 80% 赔率，`threshold=0.70, cooldown=180s`，约 `76.4 单/天`，114 多 / 96 空）**：
  - **`+0s`**：**`77.14%`**
  - **`+1s`**：**`70.48%`**（ROI **`+26.86%`**）
  - **`+2s`**：**`61.43%`**（ROI **`+10.57%`**，净盈利 `+111 U`，较 `0.55` 门槛显著更稳健）

---

## 二、仓库目录结构

```text
binanceEventFutures/
├── config.py                        # 便携路径、币种、周期与赔率配置（80% / 85%）
├── features.py                      # V7 双表征零泄漏特征工程（441 线性 + 198 抗伪单 GBDT/MLP + 25 前瞻波动率）
├── models_core.py                   # V7.1 全六家族严格镜像反对称集成 + AntiSymMLP + ForwardMagnitudeModel
├── backtest_engine.py               # 向量化帕累托、严格不重叠、7天因果自适应组合、1/4 分数凯利评估
├── train_and_backtest.py            # V7.1 91天严格样本外滚动训练、回测与实盘模型导出（支持 --refit-linear-only）
├── order_executor.py                # 可插拔零延迟下单接口（PaperOnly / CustomApi + RiskGuard 熔断器）
├── live_1s_shadow_paper_trader.py   # 【主力 1s】8 成分所影子指数实时模拟/实盘引擎（推荐 --threshold 0.70）
├── live_paper_trader.py             # 【主力 1m】V7.1 六家族异步分流 WS 引擎（7D 宏窗口 + 20m 时钟/费率刷新 + Floor）
├── record_1s_shadow_index.py        # 24/7 8 成分所 + 币安真实官方 1 秒指数 + 100ms L2 深度 Parquet 录制器
├── train_1s_shadow_model.py         # 1 秒真实指数零漂移滚动训练器与 +0s/+1s/+2s/+5s 延迟压测
├── live_hub/                        # 多账户共享检测 + 零延迟并发下单实盘中枢（无凭证/无密钥）
│   ├── binance_event_client.py      # 币安事件合约异步长连接客户端（自动识别 401/403 与认证失效错误码）
│   ├── feeds_1s.py                  # 共享 8 成分所 + 永续实时 1s V2 动态权重（DynamicV2AssetTracker）引擎
│   ├── hub_crypto.py                # AES-256 凭证加解密与抓包头自动解析
│   ├── hub_store.py                 # SQLite WAL 多账户配置、进行中/历史订单与信号日志存储
│   ├── hub_trader.py                # 多账户并发扇出执行器 + 5 槽位慢周期限流 + 1s V2 引擎 + Telegram 告警
│   ├── hub_v7_engine.py             # 共享 V8.0 两阶段 (<0.1s) 评估引擎 + 1s 反向冲突否决（含 V7.1 自动回退）
│   ├── hub_web.py                   # 公开看板 API + TOTP 鉴权多账户管理 API
│   ├── ctl.py                       # 运维 CLI 工具
│   ├── test_arena/                  # 24/7 纯模拟双轨 5 槽位赛马引擎（Champion vs Challenger）与 L2 录制器
│   └── static/                      # 独立轻量展示页与管理后台静态资源
├── research_v8/                     # V8.0 八家族特征工程、FiLM/连续收益模型、两阶段推理、严格 5 槽位盲测与导出脚本
├── download_data.py                 # Binance Vision 1m K线 / 5m 指标 / 12档深度 / 资金费率批量下载
├── download_multipair.py            # 多交易对（FDUSD/USDC/ETHBTC/SOL/BTCDOM）下载
├── download_external_spot.py        # 5 大零泄漏验证外部成分所历史分钟线下载
├── download_spot_1s_micro.py        # 币安 1s 现货微观结构聚合成 1m 特征下载
├── docs/TRAINING_DESIGN.md          # 完整算法架构、镜像对称证明与反泄漏取证设计文档
├── models/                          # 已导出的 V8.0 + V7.1 生产实盘权重（10m/30m/60m + 1s）
└── reports/                         # 91天严格样本外完整回测报表与成交明细 CSV
```

---

## 三、快速上手

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 直接启动本机模拟盘（零真实下单，已内置导出好的 V7.1 权重）

```bash
# 1. 启动 1 秒 8 成分所影子指数模拟盘（抗 +1s/+2s 实盘延迟推荐 threshold=0.70）
python live_1s_shadow_paper_trader.py --threshold 0.70 --cooldown-sec 180 --proxy direct

# 2. 启动 V7.1 全镜像反对称 1 分钟多周期模拟盘（全 6 流 7 天因果自适应 + 59% 保底 + 1/4 凯利）
python live_paper_trader.py --mode 1m --adaptive-daily 100 --kelly-sizing --proxy direct

# 3. 启动 24/7 8 成分所 1 秒行情录制器（写入 data/recorded_1s/shadow_1s_YYYY-MM-DD.parquet）
python record_1s_shadow_index.py --flush-sec 60
```

### 3. 复现 V7.1 训练与 91 天回测

```bash
# 1) 批量拉取历史数据（缓存至 data/cache/）
python download_data.py
python download_multipair.py
python download_external_spot.py
python download_spot_1s_micro.py

# 2) 全量训练或快速重训线性镜像头 + 零截距校准器
python train_and_backtest.py
# 若已有非线性 OOF 缓存，仅重训 V7.1 镜像线性头与零截距 Platt 校准器：
python train_and_backtest.py --refit-linear-only
```

### 4. 多账户实盘中枢（`live_hub/`）环境变量说明

- 敏感配置全部通过运行时受保护文件（`chmod 600`）或环境变量注入，**绝不写入仓库**：
  - `admin_auth.env`：`ADMIN_TOTP_SECRET=<Google Authenticator Base32 密钥>`
  - `telegram_alert.env`（可选，用于币安凭证失效即时私信告警）：`TG_BOT_TOKEN=<Bot Token>`、`TG_ALERT_CHAT_ID=<你的私信 chat_id>`、`TG_ALERT_REMIND_SEC=1800`
  - `storage.key`：首次启动自动生成的本地 AES-256 加密密钥。

详细算法原理、反泄漏取证记录与镜像对称设计请见 [docs/TRAINING_DESIGN.md](docs/TRAINING_DESIGN.md)。
