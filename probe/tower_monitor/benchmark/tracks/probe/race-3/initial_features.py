"""Extract prior-conditioned token features without changing production action inference."""

from copy import copy
import hashlib
import inspect
from pathlib import Path
from textwrap import dedent

import numpy as np
from race3_rpc import CAPTURE
from overlay import replace_once


FIXED_PRIOR_SEED = 140321
FIXED_PRIOR_SHA256 = "c20ccc598eb5121808127e5b86d0ff940a9c33c44127f5414e4e30da856320d1"


def first_pass(stock_method):
    stock_method = inspect.unwrap(stock_method)
    source = dedent(inspect.getsource(stock_method)).removeprefix("@override\n")
    source = replace_once(source, "def sample_actions(", "def diagnostic_tokens(")
    source = replace_once(source, ") -> _model.Actions:", "):")
    source = replace_once(source, "_, kv_cache = self.PaliGemma.llm([prefix_tokens, None]", "(front, _), kv_cache = self.PaliGemma.llm([prefix_tokens, None]")
    start = source.index("    def step(carry):")
    end = source.index("\n    def cond(carry):", start)
    body = source[start:end].replace("    def step(carry):\n        x_t, time = carry\n", "    x_t, time = noise, jnp.float32(1.0)\n")
    header, tail = body.split("\n", 1)
    tail = dedent(tail)
    tail = replace_once(tail, "v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])",
                        "signal = suffix_out[:, -self.action_horizon :].astype(jnp.float32)\n"
                        "observed = jnp.sum(front.astype(jnp.float32) * prefix_mask[..., None], axis=1) / jnp.sum(prefix_mask, axis=1)[:, None]\n"
                        "v_t = self.action_out_proj(signal.astype(suffix_out.dtype))")
    tail = replace_once(tail, "return x_t + dt * v_t, time + dt", "return x_t + dt * v_t, signal, observed")
    source = source[:start] + header + "\n" + "\n".join("    " + line for line in tail.splitlines()) + "\n"
    namespace = {}
    exec(compile(source, "<tower π0.5 first action-expert pass>", "exec"), stock_method.__globals__, namespace)
    return namespace["diagnostic_tokens"]


def fingerprint(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4")).hexdigest()


class DiagnosticSampler:
    def __init__(self, sampler):
        from openpi.shared import nnx_utils

        self.sampler = sampler
        policy = sampler.policy
        native = policy._model
        first = first_pass(type(native).sample_actions)
        self.forward = nnx_utils.module_jit(first.__get__(native))
        self.noise = np.load(Path(__file__).with_name("fixed-prior.float32.npy"), allow_pickle=False)
        self.noise_sha = fingerprint(self.noise)
        if self.noise.shape != (1, native.action_horizon, native.action_dim) or self.noise_sha != FIXED_PRIOR_SHA256:
            raise ValueError("Fixed initial noise identity changed")

    def latent(self, encoded, rng):
        policy = copy(self.sampler.policy)
        policy._rng = rng
        tokens, observation = None, None

        def pass_one(sample_key, obs, **kwargs):
            nonlocal tokens, observation
            actions, tokens, observation = self.forward(sample_key, obs, **kwargs)
            return actions

        policy._sample_actions = pass_one
        policy.infer(encoded, noise=self.noise)
        return np.asarray(tokens[0], dtype=np.float32), np.asarray(observation[0], dtype=np.float32)
