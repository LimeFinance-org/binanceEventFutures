# Version Snapshot: `V7.0 + 1s V1`

- **源 Commit**：`5f7b019`（2026-12-23）
- **定位**：初代 6 家族 1m 模型 + 静态 8 成分所 1s 影子指数模拟盘基线

## 核心特性
1. **Track B（`V7.0`）**：
   - 双表征特征工程（`441` 线性 + `198` 抗伪单 GBDT/MLP + `25` 前瞻波动率）；
   - 6 家族集成（`bohn_full`、`bohn_core`、`cb`、`xgb`、`lgb`、`mlp`）+ 7 天因果自适应阈值 + 1/4 分数凯利；
   - 导出模型：`models/live_super_{10,30,60}m.pkl`、`models/live_model_{10,30,60}m.npz`。
2. **Track A（`1s V1`）**：
   - 接入币安官方 `/fapi/v1/constituents` 全部 8 家成分现货所 + Bybit/OKX 永续；
   - 整秒轮询评估，默认 `threshold = 0.55`、`cooldown = 180s`；
   - 导出模型：`models/live_shadow_1s_10m.pkl`。
3. **已知局限（已在后续版本修复）**：
   - 线性头与外层 Platt 校准器含非零截距，在单边拉升行情下易产生空头偏置（已由 `V7.1` 修复）；
   - 1s 整秒轮询在 `T.004s~.055s` 易读取到旧一秒指数导致 `+2s` 锁价延迟（已由 `1s V1.5` 与 `1s V2.1` 彻底解决）。
