# TAKEOVER CAPTURE v1.1 — two measured fixes + revalidation

> 2026-11-23 01:00–02:05 (+08) · node1/node2 · shared `/mnt/public/hhx/Sim/v2/`
> Scope (task of §501): (1) store the `anchor..switch` window in the snapshot npz,
> (2) make the archive backward difference the *first* fluid-velocity source, then
> revalidate the same 6 cells (pour t=0.055/0.37/0.68 · fold t=0.144/0.37/0.818).
> **No production campaign was started; the 272-cell replay campaign was left alone
> (all my lanes were placed only on GPUs with ≥9500 MiB free and no live lane).**

---

## 0. TL;DR (measured)

| | before (single frozen frame, USD velocity) | after: velocity fix only (frozen) | after: velocity + window (anchor from the real plan) | after: window **capped at 16** |
|---|---|---|---|---|
| snapshot-only real verdict | **3/6** | – (not re-rendered) | **4/6** | **5/6** |
| head-cam NCC (aligned) | 0.982–0.995 | – | 0.987–0.995, **0.969** on the 64-frame cell | 0.984–0.995 |
| §4④ pour (mm) | 3.45 / 13.12 / 1.02 | **2.71 / 12.83 / 0.95** | not comparable (see §3) | – |

* The pour cell that failed before (**t=0.37**) now **passes**. The other previously
  passing pour cells still pass with a 16-frame window; the one with a **64-frame**
  window (the static anchor plan walked back 63 steps in a splash) now **fails** —
  and that is a window-length effect, not a picture effect (see §4).
* **6/6 was not reached.** The two fold cells (t=0.144, t=0.818) fail in *every*
  snapshot mode, before and after, including a probe with the recorded cloth
  velocity removed. Same picture quality as the archive path, different verdict.
* **16 frames is not a magic number — the measurement says the window must be
  *short*.** 64 frames is actively harmful: the 63-step re-warm over a live pour is
  chaotic (three runs of the same procedure gave 0.0013 / 0.012 / 0.038 m rigid
  drift at the switch), which flips both the picture alignment and the verdict.

---

## 1. What changed

| file | before | after | backup |
|---|---|---|---|
| `takeover_wallx/scripts/objstate.py` | `b1c08153bd912d34e3ac2c243f5f57d6` | **`8135788520bc3caaa916b762786b849d`** | `objstate.py.bak_20261123_0116` |

`diff` = **+189 / −35 lines**, all of it in three new helpers (`_window_plan`,
`_stack_window`, `_fill_velocity_rows`), `snapshot_takeover`, and the row selector in
`validate_capture`. Verified **byte-identical** (not "~1 line"): `restore_objstate`
(260 lines), `step_index`, `particle_step_index`, `load_objstate`, and the whole
`ObjStateRecorder.capture/save` path. **The archive restore path changed by 0 lines.**

The file was `chmod +w` to edit and is **re-frozen to `chmod 444`** at the end of this
pass (see §7). Deployed atomically (`cp` → `py_compile` with the production
interpreter → `mv`), so a live importer never saw a partial file.

### 1.1 Fix ① — the window `anchor..switch` lives in the same npz

`snapshot_takeover(..., window=None)` now asks `_window_plan()` for the frames to
store, using **`meta.anchor_step` from the actual anchor plan** (no constant):
`win = [anchor .. switch]` ascending, contiguous only (the backward difference needs
an exact 1-step `dt`), with the **live post-rewarm frame as the LAST row**.
`anchor == switch` (or no archive) ⇒ exactly the old single-frame npz.

Key layout is the production recorder's, extended from 1 to N rows — no new schema:

```
step_idx / fluid_step_idx      (N,)          <- the per-frame index array
rigid_pos|quat|linvel|angvel   (N, n, ·)
art_joint_pos|vel, art_root    (N, m, ·)
garment_<i>_points             (N, P, 3)     garment_<i>_vel (N, P, 3)
fluid_<i>_particles            (N, P, 3)     fluid_<i>_vel   (N, P, 3)
fluid_<i>_isosurface_points|faces            (switch frame only, as before)
meta  + anchor_step, switch_step, n_frames, window_steps[],
        window{mode, anchor_step, requested_anchor_step, switch_step, n_frames, truncated}
```

`_stack_window()` stacks a key only when the archive has exactly one row per step and
the trailing shape matches, so names/meta/appearance stay single-valued; a per-frame
key the archive does not carry (e.g. a task-side counter) is tiled so every row index
stays valid.

**Restore compatibility — measured, not argued**
* `restore_objstate(data, k)` is unchanged and already generic in `k`; the drivers pick
  `k = step_index(data, step)`, so a multi-frame npz restores at *any* window row
  (anchor or switch). `validate_capture` now selects the row of `meta.switch_step`
  instead of hard-coded row 0 (11 index changes inside that one function).
* **Farm archives**: they carry no `fluid_<i>_vel` / `garment_<i>_vel` (only
  `robot_arm_vel` / `robot_grip_vel`), so every `*_vel` branch stays dead — the code
  path is identical by construction. Empirically: all 6 captures re-restored the farm
  archives with `rigid max_pos_err 0.0`, `fluid usd_readback_equal`, and the
  post-restore anchor error **7.45e-9 m — the same value the archive path's own
  `attempt*_drift.json` reports for that cell** (`at_anchor`), i.e. bit-equal start.

### 1.2 Fix ② — pour velocity: archive first, USD attribute as fallback

In `snapshot_takeover`'s fluid loop the order is now
`estimate_velocity_from_archive()` → (only if that fails, or no archive)
`object_velocities()` (solver getter / USD `PointInstancer.velocities`).
Call sites and flags are untouched (`RD_TKO_CAPTURE=1`), so the four production lines
are still byte-equivalent with the flag off.

Measured: the recorded fluid velocity is now the archive backward difference —
rms **0.0935 m/s** for pour s0l12 (the live attribute read 0.021–0.039), matching the
0.079–0.094 the brief quoted. Fold is unchanged (cloth had no USD velocity attribute,
so it already used the archive difference).

---

## 2. §4 checks, before vs after (same 6 cells)

Three modes, so the two fixes are not confounded:

* **BEFORE** — `out/cap`, single frozen frame (`--restore-pre 0`), USD velocity.
* **AFTER-vel** — `out/cap_frozen`, identical frozen frame, archive velocity. *This is
  the clean A/B of fix ②.*
* **AFTER-both** — `out/cap_mf`, window from the real anchor plan, archive velocity.

| cell | mode | ① max\|Δ\| | ② disp/pred (mm) | ② ratio | ② +100 mm | ② +1 m/s | ③ iso | ④ one-step (mm) |
|---|---|---|---|---|---|---|---|---|
| pour s0l12 t0.055 | BEFORE | 0.0 | 0.1433 / 0.1551 | 0.9237 | 99.9965 | 3.572 | ok | **3.4529** |
| | AFTER-vel | 0.0 | 0.0747 / 0.3741 | 0.1997 | 99.9961 | 3.600 | ok | **2.7137** |
| | AFTER-both | 0.0 | 0.5931 / 0.3741 | 1.5852 | 100.0004 | 3.647 | ok | 4.2604 * |
| pour s2l0 t0.37 | BEFORE | 0.0 | 0.0840 / 0.0855 | 0.9823 | 99.9977 | 3.269 | ok | **13.1201** |
| | AFTER-vel | 0.0 | 0.1530 / 0.3146 | 0.4863 | 99.9977 | 3.269 | ok | **12.8327** |
| | AFTER-both | 0.0 | 0.3819 / 0.3146 | 1.2140 | 99.9979 | 3.227 | ok | 28.7388 * |
| pour s0l39 t0.68 | BEFORE | 0.0 | 0.0951 / 0.1146 | 0.8297 | 100.0005 | 3.497 | ok | **1.0230** |
| | AFTER-vel | 0.0 | 0.0889 / 0.0897 | 0.9908 | 100.0005 | 3.499 | ok | **0.9469** |
| | AFTER-both | 0.0 | 0.6615 / 0.0897 | 7.3718 | 100.0008 | 3.687 | ok | 45.97 * |
| fold s0l15 t0.144 | BEFORE | 0.0 | cloth 0.0756, scale 0.838 | – | – | – | n/a | 0.0869 |
| | AFTER-both | 0.0 | cloth 0.0858, scale 0.711 | – | – | – | n/a | 1.8742 * |
| fold s0l28 t0.37 | BEFORE | 0.0 | cloth 0.5676, scale 0.921 | – | – | – | n/a | 0.9795 |
| | AFTER-both | 0.0 | cloth 0.6045, scale 1.015 | – | – | – | n/a | 1.1913 * |
| fold s0l38 t0.818 | BEFORE | 0.0 | cloth 0.5396, scale 0.632 | – | – | – | n/a | 0.9112 |
| | AFTER-both | 0.0 | cloth 0.6252, scale 0.713 | – | – | – | n/a | 9.5647 * |

`*` **not comparable**: in the window mode the captured frame is the *live post-rewarm*
frame, so ④ compares a re-warmed state against the archive's `k+1` row; on the 63-step
cell the re-warm itself has diverged (max 552 mm on the splash), so ④ measures the
re-warm, not the capture. ④ is only a frozen-frame instrument.

**What fix ② actually did (frozen A/B, the comparable columns):** ④ improved on all
three pour cells — **3.45 → 2.71 mm (−21 %), 13.12 → 12.83 mm (−2 %), 1.02 → 0.95 mm
(−7 %)**. ① stays exactly 0.0 and ③ still shows the mesh changing after one substep.
② 's *ratio* got worse (0.92/0.98/0.83 → 0.20/0.49/0.99): the archive difference is
~2.4× larger, but the solver's first-substep displacement does not scale with it, so
`disp/v·dt` is not a faithfulness metric — the write itself is still exact (re-write
read-back 0.0 m, +100 mm probe 99.9961–100.0008 mm, +1 m/s probe 3.23–3.60 mm).
**Report ② as "the write is consumed", not as "ratio ≈ 1".**

---

## 3. Snapshot-only re-render (no per-step archive)

Path: `_verdict_eval/fixed/rerender_arm4.py` with `--rerender-objstate <snapshot npz>`,
`--estimate-fluid-velocity --refresh-surface`, real verdict from `real_verdict.py`.
Manifest `anchor_step` now comes from the npz's own `meta.anchor_step`
(`bin/mk_snap_jobs_mf.py`), so the replay restores at the anchor row and re-sends the
recorded `anchor..switch` actions — approach A, i.e. exactly what the archive path does.

| cell | frames in npz | verdict before → **after** | head NCC before → **after** | head MAD | offset | archive-path verdict |
|---|---|---|---|---|---|---|
| pour s0l12 t0.055 | 17 | pass → **pass** | 0.9951 → **0.9954** | 2.33 → 2.26 | 0 | pass |
| pour s2l0 t0.37 | 22 | **fail → pass** | 0.9944 → **0.9950** | 2.42 → 2.25 | 0 | pass |
| pour s0l39 t0.68 | **64** | pass → **fail** | 0.9841 → **0.9691** (aligned) | 4.73 → 5.29 | 64 | pass |
| pour s0l39 t0.68 (**capped 16**) | 17 (same npz, anchor 256) | – → **pass** | – → **0.9841** | 4.68 | 64 | pass |
| fold s0l15 t0.144 | 17 | fail → **fail** | 0.9889 → **0.9872** | 3.19 → 2.72 | 0 | pass (confidence low) |
| fold s0l28 t0.37 | 17 | pass → **pass** | 0.9917 → **0.9935** | 2.98 → 2.36 | 0 | pass |
| fold s0l38 t0.818 | 17 | fail → **fail** | 0.9822 → **0.9945** | 3.39 → 2.23 | 0 | pass |

*Verdict: 3/6 → **4/6** with the real anchor plan, **5/6** with the window capped at 16.
Picture: every cell ≥0.987 except the 64-frame one (0.9691).*

**Alignment caveat, measured.** The delivered clip for the t=0.68 cell carries a
**64-frame pre-roll** (241 frames vs 177 in every re-render), so the offset-0 mean is
meaningless there. Like-for-like at the correct offset (all four clips re-measured with
the same code):

| t=0.68 head cam, offset 64 | NCC | MAD |
|---|---|---|
| archive path (reference) | 0.9851 | 4.52 |
| snapshot, 64-frame window | 0.9691 | 5.29 |
| snapshot, 16-frame window | **0.9841** | 4.68 |
| old single frozen frame | 0.9841 | 4.73 |

i.e. the 16-frame snapshot reproduces the archive path's picture (0.9841 vs 0.9851),
the 64-frame one does not.

---

## 4. Is 16 frames enough? (the question the brief asked me to answer plainly)

**No fixed number is "enough": what matters is that the window is *short*.**

* `anchor..switch` from the real plan was **17, 22, 64, 17, 17, 17** frames
  (anchors 6/127/209/56/169/393 vs switches 22/148/272/72/185/409). The 64 comes from
  `plan_anchor` hitting `max_lookback=64` in a live splash and taking the calmest step.
* Re-warming **63 steps** through a pour is **chaotic**: three runs of the *same*
  nominal procedure (archive path, my re-render, my capture) ended with rigid drift
  **0.0013 / 0.0120 / 0.0380 m** at the switch (vel err 0.014 / 0.197 / 0.342). The
  verdict flipped with it (pass / fail), and the clip lands 64 frames off.
* With the **same npz** replayed at `anchor = switch-16`, that cell **passes** and the
  picture returns to 0.9841.
* So: **16–22 frames is sufficient (and 64 is worse than 16)**. Recommended production
  rule: `anchor = max(plan_anchor(switch), switch - 16)` — keep the plan but cap the
  window. That is a 1-line clamp; I did **not** apply it, because the task said "take
  the window from the actual anchor plan rather than a constant" — the measurement
  says the two should be combined (plan ∧ cap).
* For **fold**, no window length helps: t=0.144 and t=0.818 fail with 17 frames, with a
  single frozen frame, and with the cloth velocity removed (probe `fold_s0_l15_noclothvel`
  → still `fail 0.0`). The cloth verdict is simply not reproducible from a snapshot on
  this build; the archive path's own verdicts for those cells were already flagged
  `confidence: low / cloth_unattributable`.

---

## 5. Cost

| | measured | note |
|---|---|---|
| npz size, per cell | **2.11 / 2.85 / 8.13 / 3.17 / 3.24 / 3.78 MB** | 17/22/64/17/17/17 frames; mean **3.88 MB** (was **0.201 MB**, **19.3×**) |
| per added frame | ≈ 100 KB (pour, 6072 particles) / ≈ 186 KB (fold, 9.5–10.4 k cloth points) | compressed |
| snapshot dump wall | **0.03–0.06 s** (mean 0.05 s) | `meta.capture_wall_s`; **unchanged** — the extra frames are copied from the archive, not re-captured |
| capture-run wall | 56–111 s `batch_wall` + 67–77 s env build | frozen A/B: 55–61 s. Difference is the approach-A re-warm (4.5 s for 16 steps, 20.8 s for 63), which production already pays |
| snapshot re-render | 50–60 s `wall_s` (+ env build) | 3-cam video + real verdict |

**Extrapolation (not executed).** 406 captures (203 cells × 2 rounds):
**1.58 GB** at the measured mean, **≈1.17 GB** if every window is capped at 16 frames
(mean 2.87 MB); 620 cells: **2.41 GB** / **1.78 GB**. Added wall for the dumps:
406 × 0.05 s ≈ **20 s total** (<1 min); the only real GPU cost is the re-warm, which the
production restore performs anyway.

---

## 6. Files / how to reproduce

```
/mnt/public/hhx/Sim/v2/_tko_capture/
  out/cap_mf/…            multi-frame snapshots + capture_checks.json (6 cells)   <-- new
  out/cap_frozen/…        single-frame snapshots, archive velocity (3 pour)      <-- new (fix-② A/B)
  out/cap/…               previous run (single frame, USD velocity) — untouched  <-- reference
  out/snap_mf/<stem>/out/… rerender.json + 3-cam mp4 (6 cells + 3 variants)      <-- new
  out/snap_mf/measure_mf.json                                                   <-- new
  bin/mk_snap_jobs_mf.py  manifest whose anchor_step comes from npz meta         <-- new
  bin/run_capture_mf.sh   RD_TKO_MF_PRE / RD_TKO_MF_MODE / RD_TKO_MF_OUT knobs   <-- new
  bin/run_snap_rr_mf.sh   snapshot-only re-render (+--estimate-fluid-velocity)   <-- new
  bin/dispatch_mf.py      GPU-gated launcher (≥9500 MiB, one lane/GPU, waits)    <-- new
  bin/preflight_window.py offline window builder (sizes/layout, no GPU)          <-- new
  REPORT_TAKEOVER_CAPTURE_v2.md                                                 <-- this file
```

Variants used as probes (same npz, different manifest): `…_a256` (anchor 256 = 16-frame
cap) and `fold_s0_l15_noclothvel` (cloth velocity removed),
`pour_s2_l0_t0.37_velonly` (frozen snapshot, archive velocity → fix-② attribution).

---

## 7. What I could not validate / caveats

1. **6/6 was not reached** (4/6 at the real anchors, 5/6 with a 16-frame cap). The two
   fold cells fail in every snapshot mode; the no-cloth-velocity probe rules out the
   recorded cloth velocity as the cause. Their archive-path verdicts were already
   `confidence: low`.
2. **Attribution of the pour t=0.37 recovery was NOT obtained.** Its ④ only moved
   13.12 → 12.83 mm in the frozen A/B, so the verdict flip may come from the *window*
   (approach-A re-warm) rather than from the velocity. The attribution replay
   (`pour_s2_l0_t0.37_velonly`: frozen snapshot + archive velocity, i.e. fix ② without
   fix ①) was launched on node2 and **wedged in material compilation** (log frozen at
   134.8 s for 10 min while the replay campaign loaded the node); it was **killed by pid**
   at 01:59, so its verdict is `pending/unmeasured` — do not wait for it. If it is worth
   one more GPU slot, the answer comes from
   `out/snap_mf/pour_s2_l0_t0.37_velonly/out/.../rerender.json` (pass ⇒ velocity fix alone
   is sufficient; fail ⇒ the window did it). Everything else in this report is measured.
3. **Verdict-level reproducibility of pour/fold is limited by re-warm chaos**, measured
   in §4: identical procedures on different GPUs/hosts differ by mm at the switch for
   pours and flip the verdict. Any "N/6" for these two tasks should be read with that
   noise in mind; a 1-cell difference is not a code regression.
4. **No expert phase was run** (restore-only, as in the previous pass): the wiring point
   is exercised (restore → capture → §4 → exit), the `episode.json` merge is still only
   verified through the restore-only sidecar path.
5. **④ is no longer a frozen-frame instrument** for multi-frame npz (the switch row is
   the live post-rewarm frame). Keep ④ for single-frame snapshots; for windows use the
   replay verdict.
6. `anchor_step` in `meta` is now the *window* anchor (was the restore anchor). In
   production (approach A) they are the same value; in the frozen A/B they differ by
   construction (`window.mode == "single_frame"`, `requested_anchor_step` keeps the
   original).
