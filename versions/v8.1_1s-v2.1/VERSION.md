# Version Snapshot: `V8.1 + 1s V2.1`（当前现役生产版本）

- **源 Commit**：`4f4e846`（2026-12-26，对应根目录 `HEAD`）
- **定位**：零新增策略参数的执行与风控精修版——`1s V2.1` 亚秒狙击压缩锁价滑点 + `V8.1` 48h 阈值解冻与跨周期防叠单锁

## 核心升级（对比 `V8.0 + 1s V2`）
1. **Track A（`1s V2.1` 零参数 `T.870s` 亚秒狙击）**：
   - 在 `live_hub/feeds_1s.py` 新增纯只读、零状态副作用的 `DynamicV2AssetTracker.peek_subsecond()` 与 `Shadow1sFeedState.latest_const_upd_ms()`，以及因果 65s 价格动量遥测字段（`bin_gap_bps`、`mom10_bps`、`mom60_bps`，默认仅记录不截断）；
   - 在 `live_hub/hub_trader.py` 新增 `subsecond_sniper_loop()`：于每整秒前 **`T.870s`**（比整秒提前 `130ms`）复用当前已满足 `>= 0.70` 且 `lead >= 10bp` 的信号提前发送实盘 HTTP 下单请求，将币安实盘锁价时刻由 `T+2s` 压缩回 **`T+1s`**；
   - 新增 `[1s LOCK AUDIT]` 与 `[SNIPER_SLIP_OVER]` 实盘锁价滑点自动对账日志；
   - **4.78 天（`114.79h / 412,748s`）5 槽位严格无偏回测（87% `+1s` / 13% `+2s`）**：在完全相同的 `233` 笔信号上，胜率由 `1s V2` 的 `60.94%` 跃升至 **`70.65%`**（纯 `+1s` 为 `72.10%`），平均滑点由 `+10.89 bp` 降至 **`+5.90 bp`**，ROI 由 `+9.70%` 升至 **`+27.17%`**，净收益放大 **`2.80×`**（McNemar `+26 / -0`，`p = 3.0e-8`）。
2. **Track B（`V8.1` 阈值解冻与跨周期防叠单）**：
   - `hub_v7_engine.py` 将 `CausalAdaptiveThreshold` 滚动窗口由 `168h`（7 天 `60,480` 条，易在高波期后长期卡死在 `62.48%`）缩短为可配置的 **`48h`**（`17,280` 条），配合 `v7_min_threshold = 0.595`，实时阈值平滑解冻至 `~60.39%`；
   - `hub_trader.py` 收紧慢周期槽位上限为 **`30m <= 1, 60m <= 1`**，并在 `trade_lock` 内新增 **`600s` 同币同向跨周期防叠单锁**（`last_fire_v7_asset_dir`），杜绝 10m/30m/60m 在同一反转点同时连开多单的尾部风险；
   - 保持 `:00.06s` Phase-B 零训练/实盘漂移触发，实盘评估耗时 **`19–28 ms`**。
3. **零泄漏与镜像对称自动化验证**：
   - 未来数据篡改测试最大差异 **`0.000e+00`**；`peek_subsecond()` 状态变更字节 **`0`**；镜像反对称误差 **`2.350e-12`**；
   - 全端 API（`hub_web.py`）、Telegram 推送（`hub_trader.py`）、前后台静态页（`live_hub/static/{index,admin}.html`）及测试机双轨赛马（`live_hub/test_arena/arena_runner.py`）版本标签已全部同步为 **`V8.1` + `1s V2.1`**。
