# Binance Event Futures — V7 六家族镜像对称与 1 秒影子指数架构设计文档

## 1. 业务规则与零泄漏铁律

1. **交易标的**：仅限 `BTCUSDT` 与 `ETHUSDT`。
2. **结算口径**：严格采用币安官方 **合约指数价格（Futures Index Price）**，平局（`settle_price == entry_price`）一律按 **LOSS** 判定。
3. **周期与赔率**：`10m` 赔率 **80%**（盈亏平衡胜率 `55.56%`），`30m` 与 `60m` 赔率 **85%**（盈亏平衡胜率 `54.05%`）。
4. **严格时间对齐与防泄漏**：
   - 所有成交驱动 K 线（Binance Spot/Futures、多币对、5 个外部现货成分所、1s 现货微观结构）严格采用 `<= t - 1`；
   - 仅时钟驱动的 1 秒快照（`idx_open[t]`、`prem_open[t]`、`mark_open[t]`）在 `t:00:00.000` 读取；
   - 5 分钟期货指标（`metrics`）强制平移 `+4m`，保证 `t - 1` 仅读取已闭合 5m 桶（`create_time <= t - 5`）；
   - 每一滚动折及概率校准器严格执行 `horizon` 分钟隔离窗（`train_ts < fold_start - horizon`）；
   - 所有超参、特征取舍与集成权重均锁定在 46 天 Pre-Test（`2026-07-25 ~ 2026-09-08`），绝不在 91 天 OOS（`2026-09-09 ~ 2026-12-08`）上调参。

---

## 2. 反泄漏与消融取证记录（已剔除项）

- **封禁 Coinbase `BTC-USDT` 历史 REST K 线**：实测发现其历史接口在无成交分钟将未来收盘价向后拷贝（`eq_next = 47.1%`），制造虚假 `72.31%` 胜率，已永久禁用；保留的 5 家历史成分所（`cb_usd / okx_spot / kc_spot / bg_spot / bs_spot`）全部通过 `eq_next = 1.3%~5.1%` 审计。
- **剔除 1 分钟历史冗余特征**：`Bybit Spot/Perp + OKX Swap` 在 1m 历史 `t-1` 粒度与现有 5 所及 Binance 基差 99.4% 共线（导致 `CatBoost` 下降 `1.33%`），仅保留在 1 秒实时 WebSocket 引擎中使用；币安 `aggTrades` 15 维亚分钟扫单特征（AUC `-0.0014 ~ -0.0033`）、`Deribit DVOL`、`Bybit Premium Index`、`Signed-Margin` 软标签、`18d` 短半衰期线性头均因 Pre-Test 退化被剔除。

---

## 3. Track B：V7 六家族镜像对称 1 分钟超级集成

### 3.1 双表征特征工程（`features.py`）
- **Representation A（441 维线性与 115 维高信噪比核心子集）**：包含跨所基差与费用门槛 SNR、1s 现货跳变/半方差、12 档 L2 盘口深度、MPB 三路流价反应分解（Push / Diverge-Absorption / Stall-Iceberg）、多周期滚动 K 线与支撑阻力（`5m / 15m / 60m / 240m / 1440m`）以及 1D/3D 宏观资金流。
- **Representation B（198 维抗伪单树/神经网络特征）**：采用钟形饱和深度（`_bell_depth`）抑制单边大额挂单伪信号，叠加 21 维对称状态调节因子（方差比 `VR5/VR15`、1s 跳跃度、跨所离散度、8 小时资金费率周期余弦、多周期波动率比）。
- **Forward Magnitude 矩阵（25 维）**：HAR-RV 多尺度实现波动率 + 6 阶 UTC 日内谐波 + 美盘开盘/整点脉冲核，用于驱动 `ForwardMagnitudeModel` 因果抑制高波动扩展前夕的虚高 SNR 信号。

### 3.2 六家族模型与精确涨跌镜像对称（`models_core.py`）
为 Representation B 的全部 199 维输入（含 `is_eth`）建立精确市场涨跌群反射映射 $T(x)$：
- **26 维 `EVEN` 状态特征**：保持不变（`+x`）；
- **12 对 `hpos_* ↔ hneg_*` 铰链特征**：精确对调列位置；
- **149 维 `ODD` 方向特征**：精确取反（`-x`）。

在此基础上构建 6 个正交模型家族：
1. `bohn_full`：4 头精确 L2 Bohning 逻辑回归（441 维，AVX2 float32 SGEMM + float64 Cholesky）；
2. `bohn_core`：4 头高信噪比核心专家 Bohning（115 维）；
3. `cb_sym`：步长配对镜像增广（`X[::s] + T(X[::s])`）+ 对称 TTA 的 CatBoost 对称树；
4. `xgb_sym`：配对镜像增广 + 对称 TTA 的 XGBoost 深度树；
5. `lgb_sym`：配对镜像增广 + 对称 TTA 的 LightGBM 叶子树；
6. `mlp_sym`（`BaggedAntiSymMLP`）：纯 NumPy AVX2 float32 精确反对称两层 `SiLU` 平滑神经网络（`199 → 64 → 24 → 1`，输出 $z(x) = 3\tanh\big(\frac{f(x) - f(T(x))}{6}\big)$，无 PyTorch DLL 依赖，单条推理 `< 0.2 ms`）。

所有 4 个非线性家族严格满足 $z(T(x)) = -z(x)$（单元测试最大误差 `0.00e+00`），彻底消除牛熊周期漂移。最终输出叠加：
- **跨周期共识（Cross-Horizon Consensus）**；
- **因果线性-非线性分歧度门控（`LinNL-Gap`）**：$1 / (1 + 0.20 \cdot |z_{\text{lin},n} - z_{\text{nl},n}|)$；
- **前瞻波动率惊喜调节（`ForwardMagnitudeModel`）**；
- **1 维单位方差因果 Platt 概率校准** + **7 天因果滚动自适应阈值** + **1/4 分数凯利仓位（`[0.5x, 3.0x]`）**。

---

## 4. Track A：1 秒 8 成分所实时影子指数与零延迟执行栈

### 4.1 物理机制与同连接取证
- 币安合约 2026 WebSocket 须采用双通道分流：
  - `wss://fstream.binance.com/market/stream`：`@markPrice@1s`（官方真实 `indexPrice`）+ `@aggTrade`
  - `wss://fstream.binance.com/public/stream`：`@depth@100ms`（`pu` 序列号严格校验 L2 盘口）
- 在同一条 `/market/stream` TCP 连接上对比 `btc_fut_last` 与 `btc_idx`，互相关峰值为 `lag+1s: +0.327`、`lag+2s: +0.494`（8 所影子中位价 `lag+2s: +0.541`），而负滞后相关为 `0.00`，证明币安官方指数存在真实的约 1.5–2.5 秒聚合平滑窗口。

### 4.2 零参数纯物理信号与三档延迟实时审计（`live_1s_shadow_paper_trader.py`）
使用严格因果 `shift(1)` 600s EWMA 去偏与 300s 1s-RV 归一化，构造零训练参数物理信号：
$$\text{score}_t = 0.35 \cdot g_{\text{leaders}} + 0.25 \cdot g_{\text{shadow\_med}} + 0.25 \cdot g_{\text{ext\_perp}} + 0.15 \cdot g_{\text{bin\_prem}}$$
每次触发信号同步追踪并按真实官方指数结算 `+0s`（当秒）、`+1s`（慢 1 秒）、`+2s`（慢 2 秒）三档开仓锁价，重启时自动从 `paper_trading/shadow_1s_paper_trades.csv` 恢复累计统计。

### 4.3 生产级安全与时钟校准
- `live_paper_trader.py` 启动时自动调用 `/fapi/v1/time` 校准本机系统时间偏差，保证分钟边界零漏单；
- `order_executor.py` 提供 `PaperOnlyOrderExecutor`（默认安全模拟）与 `CustomApiOrderExecutor`（零延迟 HTTP/JSON 下单模板），内置 `RiskGuard` 幂等 `clientOrderId` 去重、单币/总并发持仓上限及单日亏损熔断器。
