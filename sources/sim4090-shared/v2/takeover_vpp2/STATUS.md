# VPP2 make_kong takeover run — status & operations

Started 2026-11-17 15:09 (+08:00) by a delegated agent. Last updated 15:59.

## What is running

| piece | where | how to check |
|---|---|---|
| VPP2 policy server (`joint2b_s100000`, Wan2.1-I2V-14B) | **A100** gpu1, `0.0.0.0:19960` | `ssh -p 41275 root@113.56.214.18 'pgrep -af setup_policy_server'` |
| ssh tunnel `127.0.0.1:19960` -> A100 | **node1** | `ss -tln \| grep 19960` on node1 |
| 3 Isaac workers (restore+anchor) | **node1** gpu5, gpu7, gpu3 | `pgrep -af takeover_restore_vpp2.py` |
| watchdog (server + worker revival) | node1, pid in `logs/watchdog_vpp2.log` | `pgrep -af watchdog_vpp2.sh` |
| output route | `/mnt/public/hhx/Sim/v2/takeover_4090/out/vpp2` | — |

Progress: `python3 /mnt/public/hhx/Sim/v2/takeover_vpp2/bin/report_vpp2.py`

## Why a tunnel

Direct TCP node1 -> A100 is **blocked**. `node1 -> A100` ssh works passwordless, so the
worker side dials `ws://127.0.0.1:19960` and `ssh -L` carries it. The driver hardcodes
`127.0.0.1`, so no host flag is involved.

## Differences from the WallX route (deliberate, minimal)

1. `bin/takeover_restore_vpp2.py` is a **copy** of `takeover_restore/bin/takeover_restore.py`
   with a 3-line diff; the shared driver was NOT modified:
   - `RD_TKO_DEPLOY` selects the deploy module (default stays WallX)
   - the stale-claim pid guard also accepts `takeover_restore`
   - `"expert"` label from `RD_TKO_EXPERT`
   Set `RD_TKO_DEPLOY=XPolicyLab.policy.VPP2.deploy` and `RD_TKO_EXPERT=VPP2`.
2. `RD_OBS_SHRINK=2`: VPP2's client uploads an obs **every simulator step** (WallX does not),
   and the A100 link is only ~6 MB/s. A/B on the live server: upload 452 -> 127 ms/step,
   infer unchanged (1.31 s), action delta mean 0.55 % / max 4.2 % of range.
3. Output route `out/vpp2`, so no cell can collide with another route. fin2's 3 solved cells
   are excluded from the list.

## Measured performance (A100 gpu1, co-tenant present)

- model load wall time **3.5 min**; VRAM **50.1 GB**; server RSS ~10 GB
- infer (10 denoise steps, replan 24, 24 actions/call): **1.31 s** uncontended, **2.13 s** with 3 workers
- per-step on a worker: ~1.6 s (sim + per-step upload + amortised infer)
- aggregate: **1.85 env-steps/s on 3 workers**; **1.17 steps/s on 5** -> the server serialises
  per-step `update_obs` behind the infer lock, so **3 workers is the optimum. Do not add more.**
- early-T cell (budget 647): ~9.5 min wall, success at ~330 suffix steps

## Time envelope for the remaining cells (budget = E_frame + 600)

40,572 env-steps left (5 early + 39 late):
- all succeed on attempt 1 -> **6.1 h**
- 50 % of late cells need 3 attempts -> **11.7 h**
- every late cell needs 3 attempts -> **17.3 h**

## Stop / restart

    # stop everything on node1
    for p in $(pgrep -f watchdog_vpp2.sh) $(pgrep -f takeover_restore_vpp2.py); do kill -9 $p; done
    # stop the server on the A100
    ssh -p 41275 root@113.56.214.18 'kill -9 $(pgrep -f setup_policy_server.py)'
