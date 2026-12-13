# V5 双表征多源异构集成训练方案与防过拟合技术文档

本文档记录 `binanceEventFutures` V5 系统的完整数据对齐规范、特征工程设计、模型训练与校准流程、已排雷的过拟合陷阱，以及后续 V6 演进路线图。

---

## 1. 任务定义与零泄漏时间线规范

- **交易标的**：`BTCUSDT`、`ETHUSDT`。
- **预测目标与结算口径**：
  - `10m`（主力周期，赔率 `80%`，盈亏平衡 `55.56%`）
  - `30m`、`60m`（协同周期，赔率 `85%`，盈亏平衡 `54.05%`）
  - 结算价严格取币安期货 `indexPriceKlines` 的 `idx_open[t + h]`，平局（`idx_open[t + h] == idx_open[t]`）全部计为 **LOSS**。
- **严格零前视泄漏时间对齐（Zero-Lookahead Contract）**：
  1. 所有已完结 1 分钟 K 线（期货、现货、多交易对、5 大外部成分所、1s 微观聚合、12 档深度快照）统一执行 `.shift(1)`，即决策时刻 `t:00:00.000` 仅可见 `<= t - 1` 的完结数据。
  2. 币安 `5m metrics`（持仓量、大户/全市场多空比）在下载阶段统一做 `+4m` 偏移，确保 `t - 1` 仅能读取已完全结束的 5 分钟桶，杜绝桶内未来信息泄漏。
  3. 仅允许使用 `t:00:00.000` 时刻实时可达的时钟驱动瞬时指数快照：`idx_open[t]`、`prem_open[t]`（\$200k 盘口冲击中间价基差）、`mark_open[t]`。
  4. **滚动步进训练截断**：评估窗口 `[fold_start, fold_end)` 的所有模型训练样本严格满足 `train_ts < fold_start - horizon`；校准器仅使用历史已结算的 Stage-1 样本外预测（OOF）滚动拟合。

---

## 2. 数据源体系与实证发现

| 数据源脚本 | 本地缓存 | 覆盖内容 | 核心 Alpha 机制 |
| :--- | :--- | :--- | :--- |
| `download_data.py` | `BTCUSDT_1m.parquet` / `ETHUSDT_1m.parquet` | 1m 期货/现货/指数/标记/溢价、12 档盘口深度、5m Metrics、8h 资金费率 | 盘口瞬时基差、深度失衡墙、持仓/多空比变化 |
| `download_multipair.py` | `multipair_1m.parquet` | `FDUSD/USDC` 现货与合约、`ETHBTC`、`SOLUSDT`、`BTCDOMUSDT` | 零手续费做市商流、三角套利与稳定币汇率纠偏 |
| `download_external_spot.py` | `external_spot_1m.parquet` | **Coinbase、OKX、KuCoin、Bitstamp、Bitget** 1m 现货 | 回归拟合币安指数 $R^2 = 0.9756$；**Coinbase/OKX 领先价格发现** vs **Bitstamp/KuCoin 滞后拖拽** |
| `download_spot_1s_micro.py` | `spot_1s_micro_1m.parquet` | `BTC/ETH` USDT & FDUSD 1 秒级微观结构聚合 | `:59` 秒精确末价、末 `3s/5s/15s` 订单流、1s 跳跃占比（`jump1s`）与半方差 |
| `download_fut_aggtrades_micro.py` | `fut_agg_parts/` | 期货逐笔成交 `aggTrades` Numba 聚合 | 实证验证 `prem_open[t]` (`AUC=0.5305`) 严格优于受买卖价差跳动污染的逐笔末价 (`0.5228`) |

---

## 3. 双表征特征工程（`features.py`）

### 3.1 表征 A：397 维完整线性特征 + 106 维核心 SNR 特征（`build_v5_linear_features`）
服务于 `FourHeadBohningEnsemble`（全特征头 + 核心专精头）：
- **盘口缺损因果修复**：修复 `bookDepth` 中 `<= $100` 的单边采集缺失坏点，保留 `(0.8, 1.8]` 真实机构挂单墙（样本前无条件胜率 `53.95%`），同时通过 `dep_excess_185` 折页项压制 `> 1.85` 异常极值。
- **瞬时盘口基差 vs 标记价内部 1s EMA 差值（`prem_vs_mark_ema_snr`）**：剥离慢速资金费率基差，纯化瞬时盘口冲击（样本前单因子尾部胜率 `57.65%`）。
- **慢速结构波动率（`sig60 / sig240`）+ `3.8 bps` 做市商手续费门槛分母**：防止死水平盘期 `1 bp` 微小噪声除以极小 `5m` 波动率后伪装成高 `|Z|` 极端信号。
- **跨所领先—滞后组合（`ext_leaders_snr`、`ext_leader_minus_laggard_snr`）**：显式量化 `(OKX + Coinbase + Binance)` 与 `(Bitstamp + KuCoin)` 之间的收敛势能。

### 3.2 表征 B：142 维钟形去欺骗深度 + 对称体制调节特征（`build_v5_spoof_free_gbdt_features`）
服务于三大梯度提升树（`CatBoost`、`XGBoost hist`、`LightGBM hist`）：
- 将深度比率经钟形变换 `_bell_depth` 压缩极端撤单欺骗（Spoofing）区间，防止树模型在尾部单边假墙上切分过拟合；
- 显式提供对称体制调节特征：`sym_vr5`、`sym_vr15`（方差比，区分趋势与震荡）、`sym_jump1s`（1 秒跳跃占比）、`sym_ext_disp`（跨所价差离散度）、`sym_spoof_abs10`、`sym_log_sig10`、`sym_vol_ratio_5_60`、`sym_dep_liq10_z60`、`sym_fund_cos`（8 小时资金费率周期相位）。

---

## 4. 五族异构模型与滚动校准（`models_core.py` & `train_and_backtest.py`）

1. **Stage-1 五族基模型（每周期独立训练，时间衰减半衰期 `52 ~ 55` 天）**：
   - `bohn_full`：397 维全特征四头 Bohning 精确 L2 逻辑回归（`l2_main = 42000`，AVX2 `float32` SGEMM + `float64` Cholesky）。
   - `bohn_core`：106 维核心 SNR 专精四头 Bohning 逻辑回归（`l2_main = 16000`）。
   - `CatBoostClassifier`：对称树（`depth = 5` for 10m / `4` for 30m/60m，`l2_leaf_reg = 70 * h_mult`）。
   - `XGBClassifier (hist)`：二阶梯度树（`min_child_weight = 2500 * h_mult`，`colsample_bytree = 0.55`）。
   - `LGBMClassifier (hist)`：叶子优先树（`min_child_samples = 3500 * h_mult`，推理直接调用 `booster_.predict` 实现 `3.5 ms` 超低延迟）。
2. **周期权重与跨周期共振**：
   - `10m`：`0.48 * Linear + 0.52 * GBDT`，叠加 `+ 0.14 * z_30m + 0.05 * z_60m`。
   - `30m`：`0.78 * Linear + 0.22 * GBDT`，叠加 `+ 0.15 * z_10m + 0.08 * z_60m`。
   - `60m`：`0.82 * Linear + 0.18 * CatBoost`。
3. **单参数单位化因果 Platt 校准**：
   - 各资产对数几率经**过去 35 天（`50,400` 分钟，`.shift(1)`）滚动标准差**因果单位化，再拟合单参数 `LogisticRegression(C=0.5)`，确保不同月份波动率切换时阈值稳定不漂移。

---

## 5. 开发中已实证拦截的 4 大过拟合陷阱

1. **独立二阶段元分类树（Stage-2 Meta-Tree）过拟合日历时钟**：在约 4 万条候选单上训练二阶段树过滤信号时，模型将 `23%` 权重押在小时/星期特征上，导致样本前 `@100单/天` 胜率从 `60.24%` 倒退至 `57.24%`。**对策**：废弃二阶段树，改为将平稳体制特征直接输入 50 万行 Stage-1 树模型。
2. **连续收益回归与 `|ret|` 加权损失受偏度误导**：暴涨暴跌的厚尾突破可能满足 $\mathbb{E}[\Delta P] > 0$ 但二元胜率 `< 50%`，导致 Huber 回归头（`56.33% ~ 56.95%`）显著弱于纯二元 LogLoss（`59.13% ~ 60.77%`）。**对策**：全族基模型统一使用无偏二元 LogLoss。
3. **高维校准器在 `60m` 自相关样本上的概率虚高**：在 30 天（仅约 720 个独立 60m 周期）上拟合 16 维校准器会导致 `60m` 预测概率虚高并抢占 `69%` 组合配额。**对策**：改用 35 天单位化 + 1 维 Platt 校准。
4. **伯克森碰撞悖论（Berkson's Collider Bias）误判盘口深度**：在条件于高 `|Z|` 尾部内切片时，深度墙显得胜率偏低，导致全局截断深度伤害了 `30m/60m` 线性头。**对策**：通过双表征分离（线性头保留无界修复深度 + 树模型使用钟形防欺骗深度）兼得两者优势。

---

## 6. 后续 V6 优化路线图

1. **全 WebSocket 毫秒级实时影子指数引擎 + 秒级真实 `indexPrice` 录制器**：将 5 大外部成分所的 REST 分钟轮询升级为毫秒级异步 WebSocket BBO 流，在盘中任意毫秒捕获 `1 ~ 8` 秒半衰期的跨所瞬时错位，并落盘真实秒级 `indexPrice` 用于零泄漏秒级回测。
2. **大周期「顺大逆小」结构补全**：将 `1D / 3D / 7D` 现货+合约主力净主动买卖流、`4h / 1D / 7D` 筹码均价与支撑/阻力结构以及 `4h / 1D` 独立趋势头补入树模型特征表（实证显示「顺 1D 主力资金流 + 4h 回调支撑」比「逆 1D 资金流接飞刀」稳定高出 `+1.4%`）。
3. **未来 10m 条件波动率预测器（HAR-RV + 日内季节性 + Deribit DVOL）**：用预测的未来波动率替代滞后波动率计算 SNR，自动规避美股开盘与宏观数据发布前后的“假高信噪比”陷阱。
4. **1/4 凯利分级仓位系统**：对 `>= 0.635` 高确信尾部（实测胜率 `68.8% ~ 70.3%`，ROI `+25%+`）与边际单实行差异化仓位，放大资金加权胜率与总收益。
