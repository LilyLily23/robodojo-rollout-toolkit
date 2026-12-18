"""Tower π0.5 capture RPCs over RoboDojo's production WebSocket transport."""

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

from contract import (
    ACTION_DIM, CHECKPOINT_NAME, CHECKPOINT_STEP, FLOW_STEPS, HIDDEN_DIM, HORIZON,
    INFO_METHOD, NATIVE_DIM, NORM_REPO, PROTOCOL, REQUEST_FIELD, RNG_SCHEME, TASK,
    TRAIN_CONFIG, canonical_chunk, check_hidden, check_policy_info, integer,
    pair_digest, parse_query, sha256_file,
)

CHECKPOINT_HASHES = {
    "_CHECKPOINT_METADATA": "611068068c5c4b85052e57cc1f89766349182ab736ff96dfc1b2612bb16e427e",
    "params/_METADATA": "f7b1dbf26ce9466c9d444c3a7f60dfe21767b3abc3380a455e841972eae4f274",
    "params/manifest.ocdbt": "634fea47615fa13f4c0852dc13b05d897ee1694a473d9d0605d02b834fd2befe",
    f"assets/{NORM_REPO}/norm_stats.json": "ad7dea3e3d2bcdb348945fe03422ab1adccd03baf67318b1a1d153dfe8694db5",
}
TOKENIZER_SHA256 = "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"


class CaptureModel:
    def __init__(self, stock, sampler, encode, unpack, info):
        self._stock = stock
        self._sampler = sampler
        self._encode = encode
        self._unpack = unpack
        self._info = check_policy_info(info)

    def reset(self):
        # The simulator calls the standard reset RPC. Capture has no shared episode state.
        return None

    def capture_info(self):
        return self._info

    def _encode_observation(self, obs):
        return self._encode(obs, self._stock.action_type, self._stock.robot_action_dim_info)

    def _unpack_actions(self, actions):
        return self._unpack(actions, self._stock.action_type, self._stock.robot_action_dim_info,
                            source_type="obs")

    def capture_infer(self, obs):
        from sampler import extra_sample_rng, query_rng

        if not isinstance(obs, dict):
            raise ValueError("expected a RoboDojo observation dictionary")
        query = parse_query(obs.get(REQUEST_FIELD))
        encoded = self._encode_observation(obs)
        rng = query_rng(query["policy_seed"], query["query_index"])
        transformed, _, hidden = self._sampler.infer(encoded, rng)
        actions = self._unpack_actions(transformed)
        chunk = canonical_chunk(actions)
        hidden = check_hidden(hidden)
        result = {
            "query": query, "actions": actions, "hidden": hidden,
            "pair_sha256": pair_digest(query, chunk, hidden),
        }
        if self._info["sample_k"] > 1:
            samples = [chunk]
            for index in range(1, self._info["sample_k"]):
                extra, _, _ = self._sampler.infer(encoded, extra_sample_rng(rng, index), hidden=False)
                samples.append(canonical_chunk(self._unpack_actions(extra)))
            result["action_samples"] = np.stack(samples).astype(np.float32)
        return result


def make_model():
    # Match the production environment's CUDA/cuDNN initialization order.
    import torch
    import jax
    import jaxlib
    import yaml
    from openpi.models import pi0
    from openpi.policies import policy, policy_config
    from openpi.training import config
    from XPolicyLab.policy.Pi_05 import model as stock_model

    from sampler import PolicySampler

    deploy_path = Path(stock_model.__file__).with_name("deploy.yml")
    cfg = yaml.safe_load(deploy_path.read_text())
    expected = {"checkpoint_num": CHECKPOINT_STEP, "train_config_name": TRAIN_CONFIG,
                "repo_id": NORM_REPO, "action_type": "joint"}
    if any(cfg.get(key) != value for key, value in expected.items()):
        raise ValueError(f"unexpected deployed π0.5 config values in {deploy_path}")
    checkpoint = Path(os.environ["PI05_CHECKPOINT"]).resolve(strict=True)
    cfg.update(
        bench_name="RoboDojo", task_name=TASK, ckpt_name=CHECKPOINT_NAME,
        env_cfg_type="arx_x5", seed=0, policy_name="Pi_05", action_dim=ACTION_DIM,
        checkpoint_path=str(checkpoint), protocol="ws", host="127.0.0.1",
    )
    if stock_model._resolve_pi05_model_root(cfg).resolve() != checkpoint:
        raise ValueError(f"the stock policy resolves a different checkpoint from {checkpoint}")
    for path, expected_hash in CHECKPOINT_HASHES.items():
        if sha256_file(checkpoint / path) != expected_hash:
            raise ValueError(f"fixed checkpoint signature mismatch: {checkpoint / path}")
    tokenizer = Path(os.environ["OPENPI_DATA_HOME"]) / "big_vision/paligemma_tokenizer.model"
    if sha256_file(tokenizer) != TOKENIZER_SHA256:
        raise ValueError(f"fixed π0.5 tokenizer signature mismatch: {tokenizer}")

    stock = stock_model.Model(cfg)
    sampler = PolicySampler(stock.policy)
    native = stock.policy._model
    if (not native.pi05 or (native.action_horizon, native.action_dim, native.action_out_proj.in_features)
            != (HORIZON, NATIVE_DIM, HIDDEN_DIM) or stock.policy._sample_kwargs):
        raise ValueError("unexpected π0.5 architecture or sampler overrides")
    samples = max(1, integer(int(os.environ.get("RD_PI0_SAMPLES", "1") or "1"), "RD_PI0_SAMPLES", 0, 32))
    info = {
        "protocol": PROTOCOL, "task": TASK, "checkpoint_name": CHECKPOINT_NAME,
        "checkpoint_path": str(checkpoint), "checkpoint_step": CHECKPOINT_STEP,
        "train_config_name": TRAIN_CONFIG, "norm_repo": NORM_REPO, "rng": RNG_SCHEME,
        "denoise_steps": FLOW_STEPS, "action_horizon": HORIZON, "action_dim": ACTION_DIM,
        "native_action_dim": NATIVE_DIM, "hidden_dim": HIDDEN_DIM, "action_type": "joint",
        "sample_k": samples, "prng_impl": "threefry2x32", "backend": jax.default_backend(),
        "jax_version": jax.__version__, "jaxlib_version": jaxlib.__version__,
        "threefry_partitionable": jax.config.jax_threefry_partitionable,
        "server_id": uuid4().hex, "tokenizer_sha256": TOKENIZER_SHA256,
        "checkpoint_sha256": CHECKPOINT_HASHES,
        "policy_sha256": {
            "deploy.yml": sha256_file(deploy_path),
            "model.py": sha256_file(stock_model.__file__),
            "openpi/models/pi0.py": sha256_file(pi0.__file__),
            "openpi/policies/policy.py": sha256_file(policy.__file__),
            "openpi/policies/policy_config.py": sha256_file(policy_config.__file__),
            "openpi/training/config.py": sha256_file(config.__file__),
            "sampler.py": sha256_file(Path(__file__).with_name("sampler.py")),
        },
    }
    return CaptureModel(stock, sampler, stock_model.encode_obs, stock_model.unpack_robot_state, info)


def ready(port):
    from client_server.ws.model_client import WsModelClient

    with WsModelClient(
        url=f"ws://127.0.0.1:{port}", evaluation_id=f"capture-ready-{uuid4().hex}",
        trial_id="capture-ready", max_connect_attempts=1, connect_timeout_s=3,
        handshake_timeout_s=3, request_timeout_s=5,
    ) as client:
        info = check_policy_info(client.call(func_name=INFO_METHOD))
    print(json.dumps(info, sort_keys=True))


def numerical_gate(model, obs_path, max_abs):
    from sampler import query_rng

    obs = {
        "state": np.zeros(ACTION_DIM, dtype=np.float32),
        "images": {name: np.full((224, 224, 3), gray, dtype=np.uint8) for name, gray in
                   (("cam_high", 96), ("cam_left_wrist", 112), ("cam_right_wrist", 128))},
        "instruction": "Build a tower.",
    }
    if obs_path is not None:
        with np.load(obs_path, allow_pickle=False) as supplied:
            obs = {"state": supplied["state"], "instruction": str(supplied["instruction"].item()),
                   "images": {cam: supplied[cam] for cam in obs["images"]}}
    obs = model._encode_observation(obs)
    rng = query_rng(0, 0)
    noise = np.random.default_rng(2718).standard_normal((HORIZON, NATIVE_DIM), dtype=np.float32)
    stock, stock_native, _ = model._sampler.infer(obs, rng, hidden=False, noise=noise)
    captured, captured_native, hidden = model._sampler.infer(obs, rng, noise=noise)
    check_hidden(hidden)
    results = {"policy": model.capture_info(), "fixed_noise_seed": 2718, "max_abs_threshold": max_abs,
               "observation": str(obs_path) if obs_path else "synthetic", "hidden_norm": float(np.linalg.norm(hidden))}
    for name, left, right in (("native", stock_native, captured_native), ("post_transform", stock, captured)):
        left, right = np.asarray(left, np.float64), np.asarray(right, np.float64)
        if left.shape != right.shape or not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError(f"invalid shape or non-finite values in {name} action output")
        delta = np.abs(left - right)
        results[name] = {"shape": list(left.shape), "array_equal": bool(np.array_equal(left, right)),
                         "max_abs": float(delta.max()), "mean_abs": float(delta.mean())}
    results["passed"] = (results["hidden_norm"] > 0 and
                         all(results[k]["max_abs"] <= max_abs for k in ("native", "post_transform")))
    print(json.dumps(results, sort_keys=True))
    return 0 if results["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    for mode in ("serve", "ready"):
        subparsers.add_parser(mode).add_argument("port", type=int)
    compare = subparsers.add_parser("compare", help="fixed-noise comparison with stock π0.5")
    compare.add_argument("--obs", type=Path)
    compare.add_argument("--max-abs", type=float, default=1e-5)
    args = parser.parse_args()
    if args.mode in ("serve", "ready"):
        integer(args.port, "port", 1, 65535)
    if args.mode == "ready":
        ready(args.port)
        return 0
    if args.mode == "compare" and (not np.isfinite(args.max_abs) or args.max_abs < 0):
        parser.error("--max-abs must be finite and nonnegative")
    model = make_model()
    if args.mode == "compare":
        return numerical_gate(model, args.obs, args.max_abs)

    from client_server.ws.model_server import PolicyServer, PolicyServerConfig

    logging.basicConfig(level=logging.INFO)
    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=args.port))
    print(json.dumps(model.capture_info(), sort_keys=True), flush=True)
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
