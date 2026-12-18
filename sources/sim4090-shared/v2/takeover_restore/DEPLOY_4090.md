# WallX policy server on the 4090 nodes — deploy runbook

**STATUS: NOT YET SERVED FROM A 4090.** The 4090 deployment is **incomplete**. Nothing has been
launched on any 4090 GPU. The blocker is pure network bandwidth copying the 24.43 GB checkpoint
(and the 9.5 GB env) from the A100 to the shared filesystem — see "Measured throughput".
The interim WallX endpoints are still the A100-hosted servers reached through node2 SSH tunnels.

Last updated: 2026-11-13 ~20:25 +08.

---

## 1. Allocation

| item | value |
|---|---|
| node | `node2` = `ssh -p 43905 root@guangdong-b-is.cloud.infini-ai.com` |
| GPU | **gpu2** (RTX 4090, 24 GB). At 20:15 it was **532 MiB used / 24 GB free** — re-verify before launch |
| port | **6040** (6030 is already bound on node2 by a pre-existing tunnel to the A100 — do not fight it) |
| staged root | `/mnt/public/hhx/Sim/v2/takeover_restore/` (shared by node1+node2) |
| code | `.../takeover_restore/wallx_run/{XPolicyLab,wall-x}` — staged, symlinks repaired |
| ckpt target | `.../takeover_restore/ckpts/wall-oss-1.0-lite-robodojo/checkpoint/` — **IN PROGRESS** |
| conda | `/mnt/public/hhx/miniconda3` on the shared fs (base + `envs/wallx` only) — **IN PROGRESS** |

`node1` is not usable: every card is tenant-occupied, and its link to the A100 measured
**0.26 MB/s** (worse than node2).

**One server per GPU. Never share a card. Re-check free memory immediately before launch** —
the cluster is taken/released minute-to-minute (a card with 8.9 GB free at 19:41 was full by 19:52).

## 2. The launch command (unchanged adapter script)

Once the ckpt + env exist, this is the exact command. It is the adapter script **unmodified**:

```bash
cd /mnt/public/hhx/Sim/v2/takeover_restore/wallx_run/XPolicyLab/policy/WallX
unset CUDA_VISIBLE_DEVICES
PATH=/mnt/public/hhx/miniconda3/bin:$PATH \
WALLX_CHECKPOINT=/mnt/public/hhx/Sim/v2/takeover_restore/ckpts/wall-oss-1.0-lite-robodojo/checkpoint \
nohup bash setup_eval_policy_server.sh \
  RoboDojo build_tower wall-oss-1.0-lite-robodojo arx_x5 ee 0 2 wallx 6040 127.0.0.1 \
  > /mnt/public/hhx/Sim/v2/takeover_restore/logs/wallx_6040.log 2>&1 &
```

Why it is unchanged: the script needs (a) `conda` on `PATH`, (b) `$(conda info --base)/etc/profile.d/conda.sh`,
(c) a conda env named `wallx`, (d) `wall-x` at `<XPolicyLab>/../wall-x`. All four are satisfied by
staging the conda tree at the identical absolute path and putting `wall-x` as a sibling of `XPolicyLab`.
`setup_eval_policy_server.sh` itself needs **no edit**. It sets
`CUDA_VISIBLE_DEVICES="${policy_gpu_id}"` from arg 7, so `2` = physical gpu2 when the launching
shell has no `CUDA_VISIBLE_DEVICES` set (unset it first).

## 3. Health + acceptance checks

```bash
# 1. health: 426 is the expected success code (upgrade-required for a non-ws GET)
curl -s -o /dev/null -w "%{http_code}\n" http://127.0.0.1:6040/          # expect 426

# 2. model really loaded (chunk/replan + keyframe memory)
grep -E "action_chunk|replan|capacity|num_candidates|select_stride|Loaded|checkpoint" \
  /mnt/public/hhx/Sim/v2/takeover_restore/logs/wallx_6040.log | head

# 3. GPU footprint (~13.6 GB expected, from the A100 reference run)
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | sed -n 3p
```

Reference from the working A100 run (from the brief, not re-measured here): load **~3.5 min**,
**~13.6 GB** resident.

## 4. Real inference check (not just an open port)

`XPolicyLab/client_server/ws/model_client.py` → `WsModelClient.call(func_name=..., obs=...)`.
`"reset"` and `"infer"` are both supported (`reset` at model_client.py:148; any non-underscore
`func_name` is forwarded, model_client.py:174-184). A `reset`-only check is **not** sufficient.

```python
from XPolicyLab.client_server.ws.model_client import WsModelClient
import numpy as np
c = WsModelClient(host="127.0.0.1", port=6040)      # confirm ctor args at model_client.py:30
c.call(func_name="reset")
H, W = 480, 640
obs = {
    "vision": {k: {"color": np.random.randint(0, 255, (H, W, 3), dtype=np.uint8)}
               for k in ("cam_head", "cam_left_wrist", "cam_right_wrist")},
    "state": {},                                    # keys per wall-x serving/robodojo
    "instruction": "build the tower",
    "sim_frame": 0,
    "kfmem_client_state_v1": None,                  # server returns memory state per call
}
out = c.call(func_name="infer", obs=obs)            # expect {"actions": [...], "kfmem_state": ...}
print(out.keys())
```

The response is `{actions, kfmem_state}` (WallX `model.py` docstring, lines 17-18). Actions are
EE-only: `_EE_ACTION_KEYS` must match exactly or `_validate_actions` raises. The server rejects
`{"type":"call"}` from `python -m wall_x.serving.robodojo.serve` — **only the XPolicyLab adapter
protocol works**.

## 5. Measured throughput (this is the blocker)

| route | measured | note |
|---|---|---|
| A100 local read of ckpt | **5447 MB/s** | cold offset 16 GB, 256 MB sample — A100 storage is fine |
| node2 `/mnt/public` (yrfs) write | **164 MB/s** | 128 MB `dd` — shared fs is fine |
| node2 `/mnt/public` read | **1306 MB/s** | |
| **A100 → node2, ssh, 1 stream** | **4.22 MB/s** | 256 MB |
| **A100 → node2, 8 parallel streams** | **1.96 MB/s aggregate** | parallelism is *worse* → policed/congested link |
| workstation ← A100 | 4.22 MB/s | |
| workstation → node2 | 5.02 MB/s | |
| node1 → A100 | 0.26 MB/s | node1 is useless as a second puller |
| node2 → hf-mirror.com | 2.19 MB/s | `huggingface.co` is **unreachable** (000); `hf-mirror.com` 200, modelscope 302 |
| raw TCP A100:9500 from node2 | **blocked** | only the ssh port is reachable; raw TCP is firewalled |

Consequence: 24.43 GB at 2-4 MB/s = **1.7-3.4 hours**; plus 9.5 GB env ≈ 40-80 min. The A100's
own disk and node2's yrfs are both fast — the WAN link between the two sites is the sole limit.
ICMP is blocked (ping = 100% loss). `tcp_rmem` max is 6 MB, so window sizing is not the issue.

## 6. Transfer recipes (resumable, background)

Checkpoint, chunked + resumable, work-queue so several pullers can share (do **not** use 8-way —
measured worse). Runner: `takeover_restore/bin/pull_ckpt.sh`; log `logs/pull_ckpt_0.log`.
Parts land in `ckpts/.../checkpoint/parts/`, each `pNNNN` + `pNNNN.done`, `.lock` claims a chunk.
Assemble + verify after:

```bash
cd .../ckpts/wall-oss-1.0-lite-robodojo/checkpoint
cat parts/p???? > model.safetensors        # only blocks with .done
stat -c %s model.safetensors               # must equal 24433177504
sha256sum model.safetensors                # compare with the A100 value below
```

A100 reference: `sha256sum /mnt/public/hhx/timing_value_rd/ckpts/wall-oss-1.0-lite-robodojo/checkpoint/model.safetensors`

Env: `takeover_restore/bin/pull_env.sh` (base excluding `pkgs/` and other envs, then `envs/wallx`).
The A100 `miniconda3` is **100 GB in total but only ~0.4 GB excluding `pkgs/`+`envs/`**, and
`envs/wallx` is 9.5 GB — so copy base+wallx only (~10 GB), **not** the whole 100 GB. The same
absolute path keeps `conda activate wallx` working with no rewrite. `rsync` is **not installed on
node2** — use `tar` streams over ssh.

## 7. Checkpoint format + optional bf16 halving

Single `model.safetensors`, **all 1195 tensors F32, 24.433 GB**, arch `Qwen3_5ForConditionalGeneration`.
The server footprint is ~13.6 GB, i.e. it **casts to bf16 at load**, so a bf16 copy (12.2 GB,
numerically what inference already uses) would halve transfer time. Recipe (writes to A100 `/tmp`,
never into the read-only `timing_value_rd` tree):

```python
# on the A100, with /mnt/public/hhx/miniconda3/envs/wallx/bin/python
from safetensors.torch import load_file, save_file
import torch
sd = load_file(SRC)                                   # 24 GB read is ~5 GB/s (cached)
save_file({k: v.to(torch.bfloat16) for k, v in sd.items()},
          "/tmp/wallx_bf16/model.safetensors", metadata={"format": "pt"})
```

A100 `/tmp` had 21 GB free — enough for 12.2 GB. Then pull that file instead. Caveat: if the loader
forces fp32 it will just upcast; if any code asserts `dtype==float32` it will fail — verify by
launching once.

## 8. Env pitfalls found so far

- A100 base conda is **100 GB** — copying it whole is infeasible (shared fs has 354 GB free, 96%
  full). Copy base-minus-`pkgs` + `envs/wallx` (~10 GB) at the identical absolute path.
- The staged `XPolicyLab` copy had **3 broken symlinks** (`client_server`, `utils`, `scripts`) that
  pointed at an A100-absolute path `/mnt/public/hhx/projects/RoboDojo/...`. `tar` preserves symlinks,
  so a plain copy produces a tree that cannot import. **Copy with `tar -h`** (dereference); verified
  0 broken links afterwards.
- `rsync` absent on node2 (present on the A100) — the A100 also cannot ssh *into* node2 (publickey
  denied), while node2→A100 works, so all transfers must be **pulled from node2**.

## 9. flash_attn on sm_89 — NOT VERIFIED

Could not be tested: the env is still transferring. This is the main technical risk. `flash_attn`
2.8.1 was built on the A100 (`sm_80`). RTX 4090 is `sm_89`.
`envs/wallx/.../flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so` (33 MB) has `.nv_fatbin` +
`.nvFatBinSegment` sections; `cuobjdump` is **not** installed on the A100, so the embedded cubin
arch list could not be read statically. Test once the env lands:

```bash
python -c "import torch, flash_attn; print(torch.__version__, flash_attn.__version__)"
python -c "import torch; from flash_attn import flash_attn_func; \
q=torch.randn(1,64,8,128,device='cuda',dtype=torch.bfloat16); print(flash_attn_func(q,q,q).shape)"
```

If it fails with "no kernel image is available", the escape hatches in `wall-x` are:

- `WALLX_VISION_ATTN_IMPLEMENTATION` (read in
  `wall_x/_vendor/harrix/serving/_wallx_infer/infer_config.py:327-331`) — set it to `sdpa` to move
  the vision tower off flash-attn.
- the LLM side already defaults to `_attn_implementation = "sdpa"` (same file line 327; also
  `harrix/infer/infer_config.py:415`), with `vision_config._attn_implementation = "flash_attention_2"`.
- `wall_x/model/core/attention/joint.py:19` imports `flash_attn_func` at module import, so an
  import-time failure there needs a flash_attn that at least imports on sm_89.

Rebuild only as a last resort (a source build of flash_attn takes 30-60+ min).

## 10. Pre-existing ports on node2 (do not disturb)

Long-lived `ssh -N -L` tunnels from node2 to the A100 were already present, forwarding
**6020, 6021, 6027, 6028, 6029, 6030, 6031** (plus 6032/6033). These are our own leftover b3 WallX
servers on the A100 and one is the current interim measurement endpoint. `ss -lntp` is authoritative:

```bash
ss -lntp | grep -E ":60(2|3)[0-9]"
```

**6030 on node2 is a tunnel, not a 4090 server** — a 426 there comes from the A100 through the
tunnel. That is why this runbook uses **6040**.

## 11. What remains, in order

1. Let `bin/pull_env.sh` finish (~10 GB) → `conda` usable on node2.
2. Let the checkpoint pull finish, assemble, verify size **24433177504** + sha256 vs the A100.
3. `python -c "import flash_attn"` + one real forward pass on gpu2 (section 9). Fall back to
   `WALLX_VISION_ATTN_IMPLEMENTATION=sdpa` if needed.
4. Re-check gpu2 free memory, then launch section 2 (expect ~3.5 min load, ~13.6 GB).
5. Health 426, log line for chunk/replan + keyframe memory (22/16/48), `nvidia-smi` ≈13.6 GB.
6. `reset` + `infer` round-trip (section 4) — this is the real acceptance test.

---

## 12. Session log / findings appended 2026-11-13 20:05 +08

### 12.1 Reference checksum (computed on the A100, 25 s)

```
771b82f375eedcd55a24f5a5327a2dab6b84daf142be025f7faa1fd1146a8940  model.safetensors
```
Verify the assembled copy with `sha256sum` against that value. `sha256sum` over 24 GB took **25 s**
(~1 GB/s) on the A100, which also proves the A100 can read the whole file at speed and leaves the
entire 24 GB resident in the A100 page cache (862 GB RAM free).

### 12.2 Puller bug that silently wasted 25 minutes — fixed

The first puller used 256 MB chunks, each streamed to `pNNNN.tmp` with `>` (truncate). Every dropped
connection **truncated the chunk and restarted it from zero**, so after 25 minutes it had 0 of 92
chunks complete and ~168 MB of churn. Symptom: `parts/` size oscillates and `.done` never appears.

The fix (`bin/pull_ckpt_resume.sh`) streams the whole file with `oflag=append conv=notrunc` and
resumes from `stat -c %s` of the destination, so every attempt **appends** and a drop never loses
progress. Verified monotonic: 9.99 MB → 24.93 MB in 45 s. Use this one; it is safe to re-run.

> Gotcha encountered while scripting this over ssh: `pkill -f pull_ckpt.sh` matches its **own**
> command line and kills the shell running it. Use `pkill -f "[p]ull_ckpt.sh"`.
> Also: `nohup ... &` inside an ssh command string keeps the ssh session open (the child inherits
> stdout); use `setsid nohup ... >/dev/null 2>&1 < /dev/null & disown`.

### 12.3 Env staging is per-entry resumable

`bin/pull_env_resume.sh` copies the conda base entry-by-entry (skipping `pkgs/`, `envs/`) and then
`envs/wallx` entry-by-entry, stamping each success in `logs/env_stamps/*.ok`. Re-running skips
completed entries, so a 9.5 GB copy does not have to restart from zero. This matters because the
link drops often.

### 12.4 Measured rate is highly variable — plan for the bad case

Observed A100→node2 single-stream throughput across the session ranged **0.27 → 4.22 MB/s**
(0.32 MB/s during the last measurement window, 4.22 MB/s on a quiet one). A clean 256 MB
`head -c` transfer completed at 4.22 MB/s; the long-running puller sat at 0.27–0.32 MB/s.
So the ETA for 24.43 GB spans **1.7 h (best) to 21 h (worst)**. This is the single reason the
4090 deployment did not complete inside the timebox.

### 12.5 flash_attn binary inspection — inconclusive, must be tested at runtime

The extension `flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so` (33.1 MB) contains a `.nv_fatbin`
section of **27,820,168 bytes (27.8 MB)** that is **zlib-compressed** — 1090 zlib stream headers are
present and there are **no plaintext** `sm_80` / `sm_89` / `compute_89` strings and no readable PTX
`.target` directives. `cuobjdump`/`nvdisasm` are **not installed** on the A100 (no `/usr/local/cuda*/bin`
either), so the embedded cubin arch list cannot be enumerated without transferring the file somewhere
that has the CUDA toolkit. There is a `flash_attn-2.8.1.tar.gz` next to the local checkpoint copy,
which suggests it was **built from source** — if it was built on the A100 with no `TORCH_CUDA_ARCH_LIST`,
it may contain only `sm_80` cubins, which would fail on `sm_89` with
*"no kernel image is available for execution on the device"*.
**Therefore: runtime test is mandatory** (section 9), and the `WALLX_VISION_ATTN_IMPLEMENTATION=sdpa`
escape hatch should be treated as the likely path, with a source rebuild as the fallback.

### 12.6 State at hand-off

- Code: **staged and repaired** (`wallx_run/XPolicyLab` 4.4 MB with 0 broken symlinks, `wallx_run/wall-x` 22 MB).
- Checkpoint: **partial**, `pull_ckpt_resume.sh` running detached, resumable.
- Conda: **partial**, `pull_env_resume.sh` running detached, resumable.
- **No WallX server has been started on any 4090.** Ports 6020/6021/6027/6028/6029/6030/6031 on node2
  remain the pre-existing tunnels to the A100 servers; nothing was killed or disturbed.
