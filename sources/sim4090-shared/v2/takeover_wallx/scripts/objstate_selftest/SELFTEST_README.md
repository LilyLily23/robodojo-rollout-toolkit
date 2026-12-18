# objstate_selftest — env 亮度补丁自测（2026-11-06 修复，2026-11-07 早班门禁）

两处 env 侧泄漏导致**同一个 Kit 进程里每次 `env.reset()` 都会让画面变亮**，从而让"录制进程"和
"接管进程"（reset 次数不同）的帧不可比 —— 这就是试点里 `FAIL = 整幅亮 +40` 的根因。修复已应用在
`/mnt/public/hhx/Sim/projects/RoboDojo`（两节点共享，同一份文件）：

| patch | 文件 | 修前 | 修后 |
|---|---|---|---|
| A | `env/camera_manager/capture/tiled_capture_manager.py` | 每次 reset 追加一套 tiled render product → 第 2 次起 **+20.6 灰阶** | soft reset 不重建（`_cameras_need_rebuild()`）→ **≤+0.03** |
| B | `env/scene_manager/scene_manager.py::delete_fixture_prims` | `Room` 删单数路径（实际是 `Rooms`）→ 每次 reset 叠一个可见房间 **+5.6 灰阶** | 单/复数都删 → **≤+0.5** |

原文件备份：两个文件同目录下的 `*.bak_232113`（回滚：`cp -f <file>.bak_232113 <file>`）。

## 早班门禁（每节点开跑前，~2–6 分钟）

```bash
# 两个测试都跑（推荐，~5-6 分钟/节点）
bash /mnt/public/hhx/Sim/v2/takeover_wallx/scripts/objstate_selftest/run_selftest.sh <GPU>

# 只跑 A（快，~2-3 分钟/节点；A 是主要泄漏）
FAST=1 bash /mnt/public/hhx/Sim/v2/takeover_wallx/scripts/objstate_selftest/run_selftest.sh <GPU>
```

日志末尾找这一行（前面会有大量 Isaac 警告，直接 grep 即可）：

```bash
... run_selftest.sh <GPU> 2>&1 | grep -E "SELFTEST_(A|B|RESULT|HINT)"
```

期望：

```
SELFTEST_A host=<host> max_delta=0.02
SELFTEST_B host=<host> delta2=0.45 delta3=0.95
SELFTEST_RESULT host=<host> A_max_delta=0.02 A_PASS=1 B_delta2=0.45 B_delta3=0.95 B_PASS=1 => PASS
```

判定阈值（脚本自动判）：

| 项 | 含义 | PASS 阈值 | 修前参考值 |
|---|---|---|---|
| `A_max_delta` | 连续 3 次 `capture_manager.reset()` 的画面灰度最大漂移 | **≤ 0.10** | **+20.98** |
| `B_delta2` / `B_delta3` | 第 2 / 第 3 次完整 `env.reset()` 相对第 1 次的亮度差 | **≤ 2.0 / ≤ 2.5** | **+20.6 / +13.6** |

失败时脚本会打印 `SELFTEST_HINT`（检查哪个文件 / 从 `*.bak_*` 回滚）。修前是 20+ 灰阶，
修后是 0.0x 灰阶 —— 这个门禁不会"擦边"。

## 接管级端到端自测（可选，~2 分钟/节点）

验证"同一格、进程 reset 次数不同"时首帧是否仍然一致（修前每次额外 reset +20.6 灰阶）：

```bash
bash /mnt/public/hhx/Sim/v2/takeover_wallx/scripts/objstate_selftest/run_takeover_selftest.sh <GPU> 0 e0
bash /mnt/public/hhx/Sim/v2/takeover_wallx/scripts/objstate_selftest/run_takeover_selftest.sh <GPU> 3 e3
# 然后比较两个 --dump-frames 目录里的 attempt1_step19_restored.png 平均灰度
# 2026-11-06 实测：infini e0=103.75 / e3=105.24（Δ+1.48）· infini2 e0=104.05 / e3=105.26（Δ+1.20）
```

依赖 `objstate_pilot/make_kong/selector0/layout19`（infini 的 `/opt/rd_home/loc`）或复制到
`/tmp/st_objstate_pilot` 后用 `OBJROOT=... CELLS=...` 覆盖。`RD_TKO_EXTRA_RESETS=N` 是
接管脚本里的诊断开关（只有本目录这份 `takeover_wallx.py` 有，deployed 版本没有）。

## 亮度异常快速判定（30 秒，ops 用）

样本"看起来不对"时，用 `check_pair.py` 对比参考帧与候选帧（**不需要 Kit / 不占 GPU**）：

```bash
# PNG / JPG 直接比
python check_pair.py --a ref.png --b frame.png --label "stack_2_53"
# 视频按帧号比（farm rollout 视频是 2 帧/物理步 → 第 N 步 ≈ video frame 2N）
python check_pair.py --a ref.mp4 --aframe 600 --b suffix.mp4 --bframe 0
# 机读
python check_pair.py --a a.png --b b.png --json
```

一行输出：

```
label meanA=104.05 meanB=142.82 delta=+38.77 median_delta=+40.00 strong=95.12% norm_strong=0.00% hist=0.0730 verdict=BRIGHTNESS_BUG
```

判定（与 Lead 2026-11-06 约定一致）：

| 条件 | verdict | 含义 / 该查哪里 |
|---|---|---|
| `|delta| > 10` | **BRIGHTNESS_BUG** | 整幅亮度差：env render-product/Room 泄漏 或 exporter 重编码。若 `norm_strong` 很小（<1.2%）→ 几何完全一致，**不是 restore 的错** |
| `|delta| ≤ 10` 且 `strong ≤ 1.2%` | **PASS** | 帧一致（含正常 TAA/边缘残差） |
| `|delta| ≤ 10` 且 `strong ≤ 3.0%` | **BORDER** | 小残差（运动边缘/亚像素漂移），与该格其它 run 对比后再判 |
| `|delta| ≤ 10` 且 `strong > 3.0%` | **STATE_MISMATCH** | 亮度正常但大量像素不同 → 对象状态/restore 问题（查 `[objstate] restore row …` 与 switch step） |

- `strong` = |灰度差| > 30 的像素占比（与 canary gate 同口径）
- `norm_strong` = 两帧各自归一化到 mean128/std45 后的 strong（区分"纯亮度差"与"真的几何差"）
- `median_delta` = 逐像素差的中位数（抗运动物体干扰）
- 退出码：`PASS/BORDER → 0` · `BRIGHTNESS_BUG → 2` · `STATE_MISMATCH → 3` · 读文件失败 `→ 1`（可直接用于脚本判断）

自测样例（本机 2026-11-06）：

| 输入 | 结果 |
|---|---|
| 同一帧 | `delta=+0.00 strong=0.0000% verdict=PASS` |
| 接管 e0 vs e3 | `delta=+1.20 strong=0.0046% verdict=PASS` |
| 人工 +40 灰阶 | `delta=+38.81 strong=95.1% norm_strong=0.00% verdict=BRIGHTNESS_BUG`（rc=2） |
| 两个不同 layout 的 rollout 帧 | `delta=-0.55 strong=11.8% verdict=STATE_MISMATCH`（rc=3） |
| PNG(step300) vs rollout mp4 frame 600 | `delta=-1.25 strong=0.0003% verdict=PASS`（验证 2 帧/步） |

## 本目录文件

| 文件 | 用途 |
|---|---|
| `run_selftest.sh` | **早班门禁**（A + B 两个纯 env 测试 + PASS/FAIL） |
| `probe_capture_reset.py` | A 的复现（只调 `capture_manager.reset()`，不动场景/物理） |
| `probe_reset2.py` | B 的复现（3 次完整 `env.reset()`） |
| `boot.py` | 共享 env bootstrap（与生产同一条建 env 路径） |
| `run_takeover_selftest.sh` / `tko_both.sh` | 接管级 e0 vs e3 灰度对比 |
| `check_pair.py` | **亮度异常快速判定**（PNG/MP4 → 一行 Δ/strong/verdict，不占 GPU） |
| `takeover_wallx.py` / `objstate.py` | 带 `RD_TKO_EXTRA_RESETS` 诊断开关的副本（**不是** deployed 版本） |
