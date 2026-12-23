# Binance Event Futures — V7 Dual-Track Prediction & Live Execution System (BTCUSDT & ETHUSDT)

纯 Python 高性能币安事件合约（**Binance Event Contracts，官方合约指数价 Futures Index Price 结算，平局判输**）预测、回测与实盘交易系统，仅面向 **`BTCUSDT`** 与 **`ETHUSDT`**，覆盖 **`10m`（80% 赔率）**、**`30m`（85% 赔率）**、**`60m`（85% 赔率）**。

系统采用 **双轨并行架构（Track A 毫秒级 1 秒 8 所影子指数引擎 + Track B V7 六家族镜像对称 1 分钟多周期超级集成）**，全链路严格零未来泄漏、支持可插拔零延迟下单接口与风控熔断器。

---

## 一、实测核心表现

### 1. Track A：1 秒 8 成分所实时影子指数引擎（零训练参数，防过拟合）

依据币安官方 `/fapi/v1/constituents` 接入 **全部 8 家成分现货所**（Binance、Bybit、OKX、Coinbase、Gate.io、KuCoin、Bitget、MEXC）+ Bybit/OKX 永续 + 币安官方合约指数（`@markPrice@1s`）。同条 WebSocket 连接互相关取证实证币安官方合约指数内部存在约 1.5–2.5 秒的聚合平滑滞后（`lag+1s: +0.383`，`lag+2s: +0.541`，负滞后 `0.00` 零泄漏）。

- **34.57 小时真实 1 秒录制数据（124,437 秒，10m 周期 80% 赔率，`threshold=0.55, cooldown=180s`）**：
  - **`delay = +0s`（当秒锁价）**：`133.1 单/天`（n=190）→ **`76.84%`**（前后半段 `76.6% / 77.1%`，ROI **`+38.31%`**）
  - **`delay = +1s`（慢 1 秒锁价）**：`133.1 单/天`（n=190）→ **`71.58%`**（前后半段 `71.0% / 72.3%`，ROI **`+28.84%`**）
  - **`delay = +2s`（慢 2 秒锁价）**：`133.1 单/天`（n=190）→ **`63.68%`**（ROI `+14.62%`）
  - **600s 严格不重叠（`delay = +0s`）**：`150.7 单/天`（n=215）→ **`71.16%`**（BTC `71.3%` / ETH `71.0%`）
- **实时前向模拟盘实测（6.36 小时持续运行，34 笔已结算，折合 `128.3 单/天`）**：
  - **`+0s`**：**`73.53%`**（25/34，PnL **`+55.0 USDT`**，ROI **`+32.35%`**，BTC `85.7%` / ETH `65.0%`）
  - **`+1s`**：**`70.59%`**（24/34，PnL **`+46.0 USDT`**，ROI **`+27.06%`**）
  - **`+2s`**：**`64.71%`**（22/34，PnL **`+28.0 USDT`**，ROI **`+16.47%`**）

### 2. Track B：V7 六家族镜像对称 1 分钟模型（91 天严格零泄漏样本外 `2026-09-09 ~ 2026-12-08`）

所有超参仅在 46 天 Pre-Test（`2026-07-25 ~ 2026-09-08`）上消融锁定，91 天样本外结果详见 `reports/backtest_summary.json`：

| 组合与模式 | 日均单量 | 91天总单数 | 等权胜率 | 1/4 Kelly 资金胜率 | 91天 PnL (等权 / Kelly) | ROI (等权 / Kelly) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **V7 全 6 流（10m+30m+60m）7天自适应** | **97.1/d** | 8,836 | **63.98%** | **64.34%** | **+7,183.0 / +15,091.5** | **+16.26% / +17.00%** |
| V7 全 6 流（固定阈值 `0.6092`） | 100.0/d | 9,100 | 63.58% | — | +7,111.5 | +15.63% |
| V7 `10m + 30m` 7天自适应 | 98.5/d | 8,960 | 63.35% | 63.66% | +6,671.2 / +13,552.6 | +14.89% / +15.53% |
| V7 纯 `10m` 严格不重叠（`th=0.65`） | 3.2/d | 295 | **70.51%** | — | +397.0 | **+26.92%** |
| V7 全 6 流高置信尾盘（`@5/d`） | 5.0/d | 455 | **70.55%** | — | +626.5 | **+27.54%** |
| V7 `60m` 高置信尾盘（`@2/d`） | 2.0/d | 182 | **75.27%** | — | +357.2 | **+39.25%** |

- 单条 6 家族联合推理实测 **`5.12 ms`**，四大非线性家族精确涨跌镜像对称误差 **`0.00e+00`**。

---

## 二、仓库目录结构

```text
binanceEventFutures/
├── config.py                        # 便携路径、币种、周期与赔率配置（80% / 85%）
├── features.py                      # V7 双表征零泄漏特征工程（441 线性 + 198 抗伪单 GBDT/MLP + 25 前瞻波动率）
├── models_core.py                   # V7 六家族镜像对称集成 + 纯 NumPy AVX2 AntiSymMLP + ForwardMagnitudeModel
├── backtest_engine.py               # 向量化帕累托、严格不重叠、7天因果自适应组合、1/4 分数凯利评估
├── train_and_backtest.py            # V7 91天严格样本外滚动训练、回测与实盘模型导出
├── order_executor.py                # 可插拔零延迟下单接口（PaperOnly / CustomApi + RiskGuard 熔断器）
├── live_1s_shadow_paper_trader.py   # 【主力 1s】8 成分所影子指数实时模拟/实盘引擎（同步追踪 +0s/+1s/+2s）
├── live_paper_trader.py             # 【主力 1m】V7 六家族异步分流 WS 引擎（自动校准币安时钟 + 7天自适应 + Kelly）
├── record_1s_shadow_index.py        # 24/7 8 成分所 + 币安真实官方 1 秒指数 + 100ms L2 深度 Parquet 录制器
├── train_1s_shadow_model.py         # 1 秒真实指数零漂移滚动训练器与 +0s/+1s/+2s/+5s 延迟压测
├── download_data.py                 # Binance Vision 1m K线 / 5m 指标 / 12档深度 / 资金费率批量下载
├── download_multipair.py            # 多交易对（FDUSD/USDC/ETHBTC/SOL/BTCDOM）下载
├── download_external_spot.py        # 5 大零泄漏验证外部成分所历史分钟线下载
├── download_spot_1s_micro.py        # 币安 1s 现货微观结构聚合成 1m 特征下载
├── docs/TRAINING_DESIGN.md          # 完整算法架构、镜像对称证明与反泄漏取证设计文档
├── models/                          # 已导出的 V7 生产实盘权重（10m/30m/60m + 1s 初始权重，约 4.1 MB）
└── reports/                         # V7 91天严格样本外完整回测报表与成交明细 CSV
```

---

## 三、快速上手

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 直接启动模拟盘（零真实下单，已内置导出好的 V7 模型权重）

```bash
# 1. 启动 1 秒 8 成分所影子指数模拟盘（主力高频 ~130 单/天，同步输出 +0s/+1s/+2s 实时结算战绩）
python live_1s_shadow_paper_trader.py --threshold 0.55 --cooldown-sec 180 --proxy direct

# 2. 启动 V7 六家族 1 分钟多周期模拟盘（全 6 流 7 天因果自适应 ~100 单/天 + 1/4 凯利仓位）
python live_paper_trader.py --mode 1m --adaptive-daily 100 --kelly-sizing --proxy direct

# 3. 启动 24/7 8 成分所 1 秒行情录制器（写入 data/recorded_1s/shadow_1s_YYYY-MM-DD.parquet）
python record_1s_shadow_index.py --flush-sec 60
```

### 3. 对接零延迟实盘接口（带 `RiskGuard` 幂等去重、并发上限与单日亏损熔断）

两个实盘引擎均原生支持通过 `--api-url` 与 `--api-token` 接入 `order_executor.py` 中的 `CustomApiOrderExecutor`：

```bash
# 1 秒 8 成分所实时引擎对接零延迟实盘接口
python live_1s_shadow_paper_trader.py --threshold 0.55 --cooldown-sec 180 \
  --api-url http://127.0.0.1:9000/order --api-token YOUR_TOKEN \
  --base-stake 5 --max-open 8 --max-daily-loss 150 --proxy direct

# V7 六家族 1 分钟引擎对接零延迟实盘接口
python live_paper_trader.py --mode 1m --adaptive-daily 100 --kelly-sizing \
  --api-url http://127.0.0.1:9000/order --api-token YOUR_TOKEN \
  --base-stake 5 --max-open 8 --max-daily-loss 150 --proxy direct
```

### 4. 从零复现 12 个月历史数据下载、V7 91 天回测与 1 秒模型训练

```bash
# 1) 批量拉取历史数据（缓存至 data/cache/）
python download_data.py
python download_multipair.py
python download_external_spot.py
python download_spot_1s_micro.py

# 2) 运行 V7 严格 91 天滚动训练、样本外回测并导出 models/live_super_{10,30,60}m.pkl
python train_and_backtest.py

# 3) 待 1 秒录制累计 24~72 小时以上后，训练零泄漏 1 秒模型并执行 +0s/+1s/+2s/+5s 延迟压测
python train_1s_shadow_model.py --horizon-sec 600 --cooldown-sec 60
```

详细算法原理、反泄漏取证记录与镜像对称设计请见 [docs/TRAINING_DESIGN.md](docs/TRAINING_DESIGN.md)。
