
## 494:00 (01:5x) ★ pour+fold 272 格全量 replay 重跑完成（无 π0.5 推理）

```
范围: pour_liquid_into_cup 145 + fold_clothes 127 = 272 格（两轮 pass 全部在内）
跑完: 272 格（11-13 lanes · node1 6-7 + node2 4-5 · ~200 s/格）
发布: 224 格 · 扣下 48 格
  扣下原因: 重放后真判定 fail 46 · 画面不过 2
capture_state: present 0 · absent 272

★ 关键：没有跑一次 π0.5 推理。全部是「从 farm objstate 第 switch_step 行恢复 ->
  估算液体速度 -> 4ms 无动作子步刷液面 -> 重放录制的专家 suffix -> 真判定 -> FXAA 全程采集」
★ 标签 regenerated_replay：**新生成的合法 rollout，不是原 episode 的忠实复现**
  switch 之后无 ground truth；液体速度是归档 40ms 后向差分**估计值**
```

### 494.1 实测数字

| task | pass | 重跑 | 发布 | 扣下 |
|---|---|---:|---:|---:|
| fold_clothes | clean1 | 65 | 54 | 11 |
| fold_clothes | clean2 | 62 | 57 | 5 |
| pour_liquid_into_cup | clean1 | 70 | 56 | 14 |
| pour_liquid_into_cup | clean2 | 75 | 57 | 18 |

```
画面（发布格 · 头相机 box x240-420 y264-300 · frac(grey>150)）
  f0 新片 mean 0.243 max 0.9386
  f0 参考 mean 0.2485 max 0.9381
  f0 原片@switch mean 0.2433
  delta(新-参考) mean -0.0055 min -0.14 max 0.034
  frames_to_clean mean 0.43 median 0.0 max 25 · f0 即清零 214/220
  f0..f40 仍高于参考 mean 3.69/41
  f0 NCC mean 0.9388 min 0.5785 · MAD mean 7.22
  （NCC<0.9 的发布格 23 个 —— 多数是参考帧本身接近空白）
关节跟踪 median 0.0002 rad · p90 0.000807 · max 0.0903
驱动耗时 median 55.150000000000006 s / mean 62.6 s
```

### 494.2 ★ 真判定不可复现：与重跑前台账比，翻转很多

```
与 REAL_VERDICT.before.tsv（重跑前快照）逐格比: 可比 272 格 · 一致 228
  pass->fail 14 格（全部扣下）
  fail->pass 29 格（已发布，note 标 verdict_flip:fail->pass + confidence=low）
=> pour 的液体谓词 / fold 的布料几何这两类判定在「重新恢复+重新重放」下**不稳定**
   台账里本来就标 medium/low confidence；这次实测翻转率远高于 pilot 的 9/156
   原因无法归因: ①共享磁盘上的 takeover_wallx/scripts/objstate.py 在跑的过程中被改了 5 次
                ②流体/布料是混沌系统，恢复点的微小差异会翻转边缘格
★ 结论: 单次 replay 的 pass 只是**一次采样**，不是稳定判决。
   要稳定判定必须先把接管状态按 TAKEOVER_CAPTURE_SPEC 采集下来（本次仍做不到，见 494.3）
```

### 494.3 capture 仍然不可用（阻塞在驱动，不在 objstate.py）

```
objstate.py 已有 RD_TKO_CAPTURE + snapshot_takeover()（23:48 落地，之后又被改 5 次）
但离线重放驱动 _verdict_eval/fixed/rerender_arm4.py **没有调用点** => 重放路径采不到
已备好 byte-copy fork: _replay_campaign/tko/（只加了一个 env-gated 调用点 +
  RD_TKO_CAPTURE_ONLY 模式: restore -> 估算速度 -> 刷液面 -> snapshot -> 跳过重放/编码）
  + merge_capture.py（校验 §4①: 刚体位置 vs 归档行 max|d| == 0，流体 <= 1mm，
    通过才写 meta.rerender.capture_state = present）
=> 本次全部 capture_state: absent。下次跑只需给驱动加 8 行并设 RD_TKO_CAPTURE=1
```

### 494.4 交付树改动（两机已互验）

```
发布格: mp4 同名替换 · 原片 move 到 _old/（含 .prev: 之前一轮 visibility_flip 的片，从未删除）
meta.json: rerender 块（timestamp/recipe/clip_frames/clip_start_frame/real_reward/
           real_verdict/ghost_metric_f0_before|after/label/capture_state/verdict_flip/provenance）
未动: best_of_3.json · *_suffix.npz · *_episode.json · *_drift.json
台账: RERENDER.tsv（gate/ghost before-after/note）· REAL_VERDICT.tsv（old_gate/real_*/note/confidence）
      CHECKSUMS.sha256 重生成（620 meta.json）
```

### 494.5 复现/续跑命令

```bash
camp=/mnt/public/hhx/Sim/v2/_replay_campaign
# 队列（13 个 disjoint shard，已断言无重复）
python3 $camp/build_queue.py $camp 13
# 一条 lane（<host> <gpu> <queue> <out>)
bash /mnt/public/hhx/Sim/v2/_verdict_eval/run_lane.sh n1 2 $camp/queue_lane00.txt $camp/out/n1 \
     --estimate-fluid-velocity --refresh-surface
# 逐格验证（串行/随机访问；必须用带 cv2 的 python）
/mnt/public/cwy/robodojo-x1pro/env/bin/python $camp/verify_replay.py --queue $camp/verify/done.txt \
     --outs $camp/out/n1 $camp/out/n2 --json $camp/verify/final.json
# 发布（幂等；--apply 才动交付树）
/mnt/public/cwy/robodojo-x1pro/env/bin/python $camp/publish_replay.py --verify $camp/verify/final.json --apply
```
