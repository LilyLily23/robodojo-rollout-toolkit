# objstate 全种子重跑 · arm1/arm2 清单

生成: 2026-11-09 · 来源 /mnt/public/hhx/Sim/v2/farm_objstate_all/

## 总览

| 臂 | 含义 | 条数 | 每任务 |
|---|---|---:|---|
| arm1 | π0.5 成功 rollout | **370** | 56 · 47 · 40 · 31 · 99 · 97 |
| arm2 | π0.5 失败 rollout | **619** | 95 · 112 · 151 · 132 · 63 · 66 |

## 逐任务

| 任务 | arm1 | arm2 | 合计 |
|---|---:|---:|---:|
| fold_clothes | 56 | 95 | 151 |
| pour_liquid_into_cup | 47 | 112 | 159 |
| make_kong | 40 | 151 | 191 |
| build_tower | 31 | 132 | 163 |
| stack_bowls | 99 | 63 | 162 |
| put_bottles_into_dustbin | 97 | 66 | 163 |
| **合计** | **370** | **619** | **989** |

## 关键属性

```
每条都有:
  · cell 路径（含 selector/layout）
  · **全帧 objstate.npz**（arm2 全部 619 条都有 ✓）
  · traj.npz（动作/状态序列）
  · 3 视角 rollout 视频
```

## 缺什么

```
❌ **E 点未标注** —— 需要 FLORA 逐帧打分
   因为 A100 从 2026-11-09 02:49 起失联（Connection reset by peer）
   最后已知打分进度: 77/979
```

## 场景覆盖

```
全种子重跑覆盖: **1008 / 1020 场景**（98.8%）
失败 12 个: segfault / PhysX 崩溃（已标记跳过）
全任务场景总数: fold 165 · pour 165 · mk 195 · bt 165 · stack 165 · putb 165 = **1020**
```