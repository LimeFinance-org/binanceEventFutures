# Version Snapshot: `V8.0 + 1s V2`

- **源 Commit**：`dcd0747`（2026-12-25）
- **定位**：V8.0 两阶段 `<0.1s` 8 家族超级集成 + 1s V2 动态权重影子引擎 + 自动复利仓位 + 三所全量录制系统

## 核心升级（对比 `V7.1 + 1s V1.5`）
1. **Track B（`V8.0` 八家族两阶段极速评估）**：
   - `research_v8/` 新增精确反对称 `BaggedAntiSymFiLMNet`、`MirrorContinuousReturnGBDT`、`bohn_pruned` 与严格偶函数 Meta 校准器（`meta_pure_epi`）；
   - 两阶段评估（`:53s` Phase-A 预计算 + `:00` `@markPrice@1s` `<0.1s` Phase-B 补丁），整点评估耗时由 `~1,500ms` 降至 **`20–36ms`**；
   - 新增 5 槽位慢周期限流（`60m<=1, 30m<=2`）与 1s 反向冲突否决（`v7_shadow_veto_thr = -0.15`）；
   - 91 天 5 槽位盲测（`td=70`）：`36.3 单/天`、**`WR = 63.85%`**、`ROI = +15.95%`、最差单月 **`62.62%`**；
   - 导出模型：`models/live_v8_{10,30,60}m.pkl`（保留 `live_super_*.pkl` 回退）。
2. **Track A（`1s V2` 动态权重影子引擎）**：
   - `DynamicV2AssetTracker`（镜像误差 `4.44e-15`）：支持 `cb_usd` 100% 实时补位、在线交易所动态权重重归一化、8 所一致性、双外盘永续与跨币种协同；
   - 默认门槛 `threshold = 0.70`、`min_lead_bps = 10.0`。
3. **实盘风控、仓位与录制基础设施**：
   - 新增 **自动复利（激进阶梯凯利 + 18% 事件回撤软刹车 + 按品种动态上下限自动削顶）**、固定金额、自定义百分比 3 档仓位管理；
   - 取消 1s 资金解锁门槛，重构响应式模块化卡片管理后台，Telegram 推送改为去重信号准确率格式；
   - 新增币安 **周末休市（周六 08:00 ~ 周一 08:00 UTC+8）与 00/08/16 资金费率整点停单保护**（保持 24/7 信号检测不中断）；
   - 升级三所（Binance / Bybit / Gate + OKX + Kraken/Bitstamp/Coinbase）633 列 1s（按小时分片）与 437 列 1m 录制器 + 24/7 双轨 5 槽位赛马引擎（`live_hub/test_arena/`）。
