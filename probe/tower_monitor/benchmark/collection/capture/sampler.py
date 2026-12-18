"""Add the final action-expert hidden to the stock JAX sampler's loop carry."""

from copy import copy
import inspect
from textwrap import dedent

import jax
import numpy as np
from openpi.shared import nnx_utils

from overlay import replace_once


def sampler_with_hidden(stock_method):
    """Build a sibling method from the installed source, leaving stock inference callable."""
    stock_method = inspect.unwrap(stock_method)
    source = dedent(inspect.getsource(stock_method)).removeprefix("@override\n")
    source = replace_once(source, "def sample_actions(", "def sample_actions_with_hidden(")
    source = replace_once(source, ") -> _model.Actions:", "):")
    source = replace_once(source, "def step(carry):\n        x_t, time = carry",
                          "def step(carry):\n        x_t, time, _ = carry")
    source = replace_once(
        source,
        "v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])",
        "hidden = suffix_out[:, -self.action_horizon :]\n        v_t = self.action_out_proj(hidden)",
    )
    source = replace_once(source, "return x_t + dt * v_t, time + dt", "return x_t + dt * v_t, time + dt, hidden")
    source = replace_once(source, "x_t, time = carry", "_, time, _ = carry")
    source = replace_once(
        source,
        "x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))\n    return x_0",
        """initial_hidden = jnp.zeros(
        (batch_size, self.action_horizon, self.action_out_proj.in_features),
        dtype=self.PaliGemma.llm.module.embed_dtype,
    )
    x_0, _, last_hidden = jax.lax.while_loop(cond, step, (noise, 1.0, initial_hidden))
    return x_0, jnp.mean(last_hidden, axis=1, dtype=jnp.float32)""",
    )
    namespace = {}
    exec(compile(source, "<tower π0.5 sampler overlay>", "exec"), stock_method.__globals__, namespace)
    return namespace["sample_actions_with_hidden"]


@jax.jit
def _query_rng(seed, index):
    # Reconstruct the key BEFORE Policy.infer's split, exactly as if this episode
    # had its own freshly seeded stock policy and had made `index` prior queries.
    start = jax.random.key(seed, impl="threefry2x32")
    return jax.lax.fori_loop(0, index, lambda _, key: jax.random.split(key)[0], start)


def query_rng(seed, index):
    return _query_rng(np.uint32(seed), np.int32(index))


def extra_sample_rng(rng, sample_index):
    # The stock split stream is never advanced by auxiliary sampling.
    domain = jax.random.fold_in(rng, np.uint32(0x544F5745))
    return jax.random.fold_in(domain, np.uint32(sample_index))


class PolicySampler:
    """Reuse stock input/output transforms and isolate each call's explicit key."""

    def __init__(self, policy):
        if policy._is_pytorch_model:
            raise ValueError("tower capture requires a JAX π0.5 checkpoint")
        model = policy._model
        self.policy = policy
        method = sampler_with_hidden(type(model).sample_actions)
        self._capture = nnx_utils.module_jit(method.__get__(model))

    def infer(self, obs, rng, *, hidden=True, noise=None):
        policy = copy(self.policy)
        policy._rng = rng
        stock_sampler = policy._sample_actions
        native, pooled = None, None

        def sample(sample_rng, observation, **kwargs):
            nonlocal native, pooled
            if hidden:
                native, pooled = self._capture(sample_rng, observation, **kwargs)
            else:
                native = stock_sampler(sample_rng, observation, **kwargs)
            return native

        policy._sample_actions = sample
        actions = policy.infer(obs, noise=noise)["actions"]
        return actions, native, None if pooled is None else np.asarray(pooled[0])
