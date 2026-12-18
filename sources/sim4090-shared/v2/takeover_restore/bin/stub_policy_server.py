"""Minimal XPolicyLab-protocol policy server for physics canaries.

The RoboDojo eval client connects to a policy server eagerly (12 retries, then
it dies) and its `reset` path calls `model_client.call(func_name="reset")` even
when the run never asks the expert for an action.  A restore/drift canary is
pure physics, so dragging a 13.6 GB WallX server into it (3.5 min load, one GPU)
just to answer `reset` is wasteful -- and impossible when the cluster is busy.

This stub speaks the very same protocol (it reuses the repo's own
`PolicyServer`, so the framing/handshake/keepalive are the real ones) and
answers `reset` with the canonical keyframe-memory reset state.  Any actual
inference request raises loudly: a stub must never be mistaken for a policy, and
a success measured against one would be meaningless.

Usage:
    python stub_policy_server.py --port 6102 [--host 127.0.0.1]
"""

from __future__ import annotations

import argparse
import asyncio
import signal

#: The state `KFMemClientState.reset()` demands: version 1, no previous frame,
#: no remembered frames.  Kept literal so this file has no import-time coupling
#: to the policy adapter.
_KFMEM_RESET = {
    "version": 1,
    "prev_sim_frame": None,
    "mem_frame_ids": [],
    "rng_state": None,
}


class StubModel:
    """Answers `reset`; refuses everything that would need a real policy."""

    #: Mirrors WallX's own settings, so a client that reads these sees the same
    #: cadence it would get from the real server.
    action_chunk_length = 32
    replan_steps = 16

    def __init__(self, cfg=None):
        self.cfg = dict(cfg or {})
        self.resets = 0
        print("[stub] ready (answers reset only)", flush=True)

    def reset(self):
        self.resets += 1
        print(f"[stub] reset #{self.resets}", flush=True)
        return dict(_KFMEM_RESET)

    def _refuse(self, what):
        raise RuntimeError(
            f"stub policy server: {what} was requested but this server has no "
            f"policy. It exists so a physics-only canary can build the env. "
            f"Point the run at a real WallX server instead."
        )

    def infer(self, obs):
        self._refuse("infer")

    def infer_batch(self, obs_list):
        self._refuse("infer_batch")

    def update_obs(self, obs):
        self._refuse("update_obs")

    def get_action(self):
        self._refuse("get_action")

    def get_action_batch(self, env_idx_list=None):
        self._refuse("get_action_batch")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    args = ap.parse_args()

    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    server = PolicyServer(
        StubModel(),
        PolicyServerConfig(host=args.host, port=args.port),
    )

    async def _run():
        task = asyncio.ensure_future(server.serve_forever())
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, task.cancel)
            except NotImplementedError:
                pass
        try:
            await task
        except asyncio.CancelledError:
            pass

    print(f"[stub] ws://{args.host}:{args.port}", flush=True)
    asyncio.run(_run())


if __name__ == "__main__":
    main()
