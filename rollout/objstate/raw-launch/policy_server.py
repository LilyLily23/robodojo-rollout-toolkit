#!/usr/bin/env python3
"""Serve the RoboDojo Pi_05 model on an isolated loopback socket."""

import asyncio
import logging
from pathlib import Path
import sys

import jax
import yaml

from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from XPolicyLab.policy.Pi_05.model import Model


class EpisodeSeedModel(Model):
    def __init__(self, config, seed_file):
        self.seed_file = seed_file
        super().__init__(config)
        if self.policy._is_pytorch_model:
            raise RuntimeError("Expected the JAX Pi_05 checkpoint")

    def reset(self):
        seed = int(self.seed_file.read_text())
        self.policy._rng = jax.random.key(seed)
        super().reset()
        logging.info("Reset the trained policy for episode seed %d", seed)


async def main(source, checkpoint, task, work):
    deploy = source / "XPolicyLab/policy/Pi_05/deploy.yml"
    with deploy.open() as handle:
        config = yaml.safe_load(handle)
    config.update(
        bench_name="RoboDojo",
        task_name=task,
        ckpt_name="RoboDojo-sim-arx_x5-joint-0",
        env_cfg_type="arx_x5",
        seed=0,
        policy_name="Pi_05",
        checkpoint_path=str(checkpoint),
        action_type="joint",
        action_dim=14,
    )
    model = EpisodeSeedModel(config, work / "episode-seed")
    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
    await server.start()
    ready = work / "ready-port"
    pending = ready.with_suffix(".tmp")
    pending.write_text(server.url.rsplit(":", 1)[1] + "\n")
    pending.replace(ready)
    try:
        await asyncio.Future()
    finally:
        await server.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])))
