# 币安事件合约（BTC & ETH 指数价格）V5 双表征多源异构预测与回测系统

本项目为 **币安事件合约（Binance Event Contracts）** 的高性能纯 Python 预测、训练、零泄漏样本外回测与异步实时模拟交易系统，支持 **BTCUSDT** 与 **ETHUSDT** 双标的，主打 **10 分钟合约（80% 赔率，回款快）**，并协同 **30 分钟 / 60 分钟合约（85% 赔率）** 进行跨周期方向共振与组合优选。

> **为什么重构并替换了仓库原有 `becai` 代码？**
> 原仓库旧版 `becai`（`cpu_deep_v1`）仅使用单一币安 1m K 线 + Optuna 搜索 TCN/GRU/MLP 序列网络（22 核 CPU 耗时 4.9 小时），90 天独立测试集胜率仅 **56.3% ~ 57.7%**，且存在较高过拟合概率（`PBO = 0.60 ~ 0.64`）。
> 本次 **V5 架构** 引入 **5 大外部指数成分现货交易所 + 1 秒级现货/零手续费 FDUSD 微观结构 + 12 档盘口深度 + 双表征五族异构集成**，在严格零前视泄漏的近 3 个月（91 天）样本外回测中将 `@100单/天` 胜率提升至 **`63.14%`**（单笔 ROI `+14.21%`），高置信尾部档位实测达到 **`69.45% ~ 70.33%`**，且单次五族联合推理仅需 **`3.5 ms`**。
> （旧版代码仍完整保留在 Git 历史提交中，如需追溯可随时检出历史 commit。）

---

## 一、核心回测表现（严格零泄漏 91 天样本外：`2026-09-09` ~ `2026-12-08`）

- **结算规则**：严格采用币安期货官方指数价格 `indexPriceKlines`（`settle == entry` 平局全计**亏损**）；10 分钟赔率 `80%`（盈亏平衡 `55.56%`），30 分钟 / 60 分钟赔率 `85%`（盈亏平衡 `54.05%`）。
- **零泄漏保证**：所有滚动折严格满足 `train_ts < fold_start - horizon`，校准器仅在历史已结算的样本外预测（OOF）上滚动拟合，禁止使用未来任何信息。

### 1. 历代方案对比（`@100单/天`，共 `9,100` 单）

| 方案版本 | 核心数据源与模型架构 | 样本外准确率 | 净利润（5U/单） | 单笔 ROI |
| :--- | :--- | :---: | :---: | :---: |
| 仓库旧版 `becai` (`cpu_deep_v1`) | 单一币安 1m + TCN/GRU/LGBM/XGB | 56.3% ~ 57.7% | — | ~+1.5% ~ +3.8% |
| 原版 Java 线上策略 | 4 因子手工线性打分 | 57.33% | +1,458.0 | +3.20% |
| **V5 纯 10m（80% 赔率）** | **5 大外部成分所 + 1s 微观 + 双表征五族超集成** | **62.44%** | **+5,638.0** | **+12.39%** |
| **V5 10m+30m 主推组合** | **82.7% 为 10m(80%) + 17.3% 为 30m(85%) 跨周期优选** | **63.14%** | **+6,465.2** | **+14.21%** |

> 月度稳定性（`10m+30m @ 100单/天`）：4 个自然月全部稳定正收益——9 月 `61.54%`、10 月 `62.52%`、11 月 `62.84%`、**12 月 `66.79%`（日均 `162.6` 单）**。

### 2. V5 准确率—频次帕累托前沿（91 天样本外，1 分钟 `:00` 整点归档结算）

完整数据见 [`reports/backtest_10m_30m_pwin_portfolio.csv`](reports/backtest_10m_30m_pwin_portfolio.csv) 与 [`reports/backtest_summary.json`](reports/backtest_summary.json)：

| 日均单量档位 | 置信度阈值 `threshold` | 91天总单数 | **10m+30m 组合准确率**（10m占比） | **纯 10m 准确率** | 组合净利润（5U/单） | **单笔 ROI** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2 单/天** | `0.6507` (10m) | 182 | 68.13% (89.0%) | **70.33%** | +242.0 (10m) | **+26.59%** |
| **5 单/天** | `0.6385` | 455 | **69.45%** (91.2%) | **68.79%** | +576.0 | **+25.32%** |
| **10 单/天** | `0.6305` | 910 | **66.92%** (89.7%) | **66.04%** | +948.0 | **+20.84%** |
| **20 单/天** | `0.6212` | 1,820 | **66.10%** (88.5%) | 65.38% | +1,763.0 | **+19.37%** |
| **25 单/天** | `0.6182` | 2,275 | **65.67%** (88.4%) | **65.10%** | +2,116.5 | **+18.61%** |
| **50 单/天** | `0.6084` | 4,550 | **64.46%** (85.4%) | **63.89%** | +3,756.0 | **+16.51%** |
| **75 单/天** | `0.6027` | 6,825 | **63.85%** (83.8%) | **63.28%** | +5,272.0 | **+15.45%** |
| **100 单/天** | `0.5982` | 9,100 | **63.14%** (82.7%) | **62.44%** | **+6,465.2** | **+14.21%** |
| **150 单/天** | `0.5917` | 13,650 | **62.33%** (80.5%) | 61.58% | **+8,743.0** | +12.81% |

---

## 二、训练方案与架构总览（详版见 [`docs/TRAINING_DESIGN.md`](docs/TRAINING_DESIGN.md)）

### 1. 五大零前视泄漏数据源（12 个月全量 `537,120` 分钟）
1. **币安核心行情与盘口**（`download_data.py`）：期货 `indexPriceKlines`、`klines`、`premiumIndexKlines`、`markPriceKlines`、现货 `klines`、12 档盘口深度 `bookDepth`（自动因果前向修复 `<= $100` 单边缺失坏点）、严格 `+4m` 偏移对齐的 5m `metrics`（持仓量、大户/全市场多空比）以及 8h 资金费率。
2. **跨交易对与稳定币基差流**（`download_multipair.py`）：`BTCFDUSD`、`ETHFDUSD`、`BTCUSDC`、`ETHUSDC`、`ETHBTC`、`SOLUSDT`、`BTCDOMUSDT` 及稳定币汇率。
3. **五大指数成分现货交易所**（`download_external_spot.py`）：**Coinbase、OKX、KuCoin、Bitstamp、Bitget**（严格 `<= t-1`）。样本前回归拟合币安指数 1m 收益率 $R^2 = 0.9756$，精准捕捉 **Coinbase/OKX 价格领先** 与 **Bitstamp/KuCoin 指数权重滞后** 之间的 10 分钟收敛套利缺口。
4. **1 秒级现货与零手续费 FDUSD 微观结构**（`download_spot_1s_micro.py`）：对每币种 3,220 万根 1 秒 K 线做流式分钟聚合，提取 `:59` 秒精确末价、末 `3s/5s/15s` 主动买卖流、Barndorff-Nielsen 1s 跳跃占比（`jump1s`）与 Patton-Sheppard 半方差不对称度。
5. **期货逐笔 `aggTrades` 实证模块**（`download_fut_aggtrades_micro.py`）：用于微秒级成交回放与盘口冲击基差对比验证。

### 2. 双表征（Dual Representation）+ 五族异构集成（5-Family Super-Ensemble）
- **表征 A（397 维完整线性特征 + 106 维核心 SNR 特征）→ `FourHeadBohningEnsemble` 全特征头 + 核心专精头**：
  - 使用 AVX2 `float32` SGEMM + `float64` Cholesky 精确求解 L2 逻辑回归，保留完整无界对数深度 `log(bid/ask)` 与 `3.8 bps` 做市商手续费门槛信噪比（`prem_vs_mark_ema_snr`、`ext_leaders_feesnr` 等），在 `30m/60m` 与极端尾部外推极稳。
- **表征 B（142 维钟形去欺骗深度 + 对称体制调节特征）→ `CatBoost` + `XGBoost hist` + `LightGBM hist`**：
  - 采用钟形变换 `_bell_depth` 抑制极端撤单欺骗（Spoofing）对树分裂的干扰，并引入方差比 `VR_5/VR_15`、`jump1s`、跨所离散度 `ext_disp` 与资金费率周期 `fund_cos` 等体制调节变量；树正则与最小叶子权重按周期倍数缩放以防止长周期自相关过拟合。
- **跨周期共振 + 单位化单参数因果校准**：
  - 融合 `10m + 30m + 60m` 三周期方向得分，经 **35 天滚动标准差因果单位化** 后，仅用 **1 维 `LogisticRegression(C=0.5)` Platt 校准器** 映射到真实胜率概率，彻底杜绝多维校准过拟合与跨月波动率漂移。

---

## 三、仓库目录结构

```text
binanceEventFutures/
├── config.py                        # 全局配置、周期与赔率（10m: 80%, 30m/60m: 85%）、路径
├── download_data.py                 # 币安期货/现货/指数/深度/5m Metrics/资金费率批量下载
├── download_multipair.py            # 多交易对与稳定币汇率下载
├── download_external_spot.py        # Coinbase / OKX / KuCoin / Bitstamp / Bitget 成分现货下载
├── download_spot_1s_micro.py        # 币安 1 秒级现货与 FDUSD 微观结构流式聚合
├── download_fut_aggtrades_micro.py  # 期货逐笔 aggTrades Numba 聚合研究脚本
├── features.py                      # V5 双表征特征引擎（397 维线性 + 142 维树模型特征）
├── models_core.py                   # AVX2 Bohning 四头 + 5 族 DualRepSuperEnsemble 内核
├── backtest_engine.py               # 零泄漏帕累托/阈值/月度/多周期组合回测评估引擎
├── train_and_backtest.py            # 滚动步进训练、OOF 缓存、91 天样本外回测与实盘模型导出
├── live_paper_trader.py             # 异步多源实时模拟盘（支持 1m 整点与 1s-flash 亚分钟扫描）
├── models/                          # 已训练好的 V5 生产实盘模型（可直接用于模拟盘推理）
│   ├── live_super_{10,30,60}m.pkl   # 完整五族超集成模型（单次推理 ~3.5 ms）
│   └── live_model_{10,30,60}m.npz   # 超轻量纯线性备用头（单次推理 <0.3 ms）
├── reports/                         # 近 3 个月（91 天）严格样本外回测全部报表与逐笔明细
│   ├── backtest_summary.json
│   ├── backtest_10m_30m_pwin_portfolio.csv
│   ├── backtest_{10,30,60}m_{pareto,thresholds,monthly_100d}.csv
│   └── backtest_{10m,portfolio}_trades_100perday.csv
├── docs/
│   └── TRAINING_DESIGN.md           # 完整 V5 训练方案、特征设计、防过拟合审计与后续路线图
├── requirements.txt
└── README.md
```

---

## 四、快速上手

### 1. 安装依赖（Python 3.10 ~ 3.12）
```bash
pip install -r requirements.txt
```

### 2. 直接启动实时模拟盘（仓库已附带训练好的 `models/live_super_*.pkl`，开箱即跑）
```bash
# 模式 A：1 分钟整点均衡模式（对应 91 天回测 ~100单/天，样本外胜率 63.14%，82.7% 为 10m 订单）
python live_paper_trader.py --mode 1m --threshold 0.598 --cooldown-sec 60 --proxy direct

# 模式 B：亚分钟级闪电扫描高精度模式（每 3 秒扫描实时指数/标记基差，锁定 ~67%~70% 高置信尾部）
python live_paper_trader.py --mode 1s-flash --threshold 0.635 --cooldown-sec 180 --proxy direct

# 如本地访问币安或外部交易所需要代理：
python live_paper_trader.py --mode 1s-flash --threshold 0.635 --proxy http://127.0.0.1:7890
```

### 3. 从零下载数据、完整复现训练与 91 天样本外回测
```bash
# Step 1：下载并缓存 5 大数据源（输出至 data/cache/*.parquet）
python download_data.py
python download_multipair.py
python download_external_spot.py
python download_spot_1s_micro.py

# Step 2：运行滚动无泄漏训练、91 天样本外回测并重新导出实盘模型（8 核 CPU 约 15 分钟）
python train_and_backtest.py --rebuild-oof
```

---

## 五、风险提示

本项目仅作为量化研究与模拟验证工具，不构成任何投资建议。事件合约在 80% 赔率下盈亏平衡胜率为 `55.56%`，实盘执行延迟、网络抖动与极端宏观事件波动均会影响实际收益，请先以模拟盘持续记录验证后再做决策。
