"""Capture hidden arrays from the JAX call that generates the RPC actions."""

from copy import copy
from threading import Lock

import jax
import jax.numpy as jnp
import numpy as np
from openpi.models import model as model_api
from openpi.shared import nnx_utils

from .gemma_capture import (
    CaptureGemma,
    DENOISE_STEPS,
    SELECTED_LAYERS,
    SELECTED_STEPS,
    compile_sibling,
    replace_once,
    stock_source,
)
from .text_capture import TextCapture


CAMERA_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def _prefix_modalities(observation, prefix_mask):
    if tuple(observation.images) != CAMERA_KEYS or observation.tokenized_prompt is None:
        raise ValueError("π0.5 capture requires the historical head/left/right image order and model text")
    text_width = observation.tokenized_prompt.shape[1]
    camera_width, remainder = divmod(prefix_mask.shape[1] - text_width, len(CAMERA_KEYS))
    if remainder or camera_width <= 0:
        raise ValueError("The historical π0.5 SigLIP prefix must have equal camera token widths")
    camera_masks = tuple(prefix_mask[:, i * camera_width : (i + 1) * camera_width] for i in range(len(CAMERA_KEYS)))
    return (*camera_masks, prefix_mask[:, len(CAMERA_KEYS) * camera_width :])


def sampler_with_hidden(stock_method, capture_llm):
    """Build a sibling of installed Pi0.sample_actions with its stock update and loop condition."""
    source = stock_source(stock_method).removeprefix("@override\n")
    source = replace_once(source, "def sample_actions(", "def sample_actions_with_hidden(")
    source = replace_once(source, ") -> _model.Actions:", "):")
    source = replace_once(
        source,
        "    _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)",
        """    if batch_size != 1:
        raise ValueError("π0.5 capture expects one policy query at a time")
    modality_masks = _prefix_modalities(observation, prefix_mask)
    # module_jit builds a private NNX graph for this method call. The original
    # bridge, its parameter state, and the stock policy stay available as before.
    self.PaliGemma.llm.module = _capture_llm
    _, kv_cache, vlm_pooled, _ = self.PaliGemma.llm(
        [prefix_tokens, None], mask=prefix_attn_mask, positions=positions, modality_masks=modality_masks
    )""",
    )
    source = replace_once(
        source,
        "    def step(carry):\n        x_t, time = carry",
        """    def step(carry):
        x_t, time, index, pooled, finals, selected, times = carry
        capture_selected = (index == SELECTED_STEPS[0] - 1) | (index == SELECTED_STEPS[1] - 1)""",
    )
    source = replace_once(
        source,
        "        (prefix_out, suffix_out), _ = self.PaliGemma.llm(",
        "        (prefix_out, suffix_out), _, step_pooled, step_selected = self.PaliGemma.llm(",
    )
    source = replace_once(
        source,
        "            adarms_cond=[None, adarms_cond],\n        )",
        "            adarms_cond=[None, adarms_cond],\n            capture_selected=capture_selected,\n        )",
    )
    source = replace_once(
        source,
        "        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])",
        """        final_hidden = suffix_out[:, -self.action_horizon :]
        v_t = self.action_out_proj(final_hidden)
        pooled = pooled.at[index].set(step_pooled[:, 0])
        finals = finals.at[index].set(final_hidden[0].astype(jnp.bfloat16))
        selected = jax.lax.cond(
            capture_selected,
            lambda out: out.at[(index != 0).astype(jnp.int32)].set(step_selected[:, 0]),
            lambda out: out,
            selected,
        )
        times = times.at[index].set(time)""",
    )
    source = replace_once(
        source,
        "        return x_t + dt * v_t, time + dt",
        "        return x_t + dt * v_t, time + dt, index + 1, pooled, finals, selected, times",
    )
    source = replace_once(source, "    def cond(carry):\n        x_t, time = carry", "    def cond(carry):\n        time = carry[1]")
    source = replace_once(
        source,
        "    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))\n    return x_0",
        """    depth = _capture_llm.configs[1].depth
    width = _capture_llm.configs[1].width
    token_shape = (self.action_horizon, width)
    initial = (
        noise, 1.0, jnp.int32(0),
        jnp.zeros((DENOISE_STEPS, depth + 1, width), dtype=jnp.bfloat16),
        jnp.zeros((DENOISE_STEPS, *token_shape), dtype=jnp.bfloat16),
        jnp.zeros((len(SELECTED_STEPS), len(SELECTED_LAYERS), *token_shape), dtype=jnp.bfloat16),
        jnp.zeros((DENOISE_STEPS,), dtype=jnp.asarray(dt).dtype),
    )
    x_0, _, steps, pooled, finals, selected, times = jax.lax.while_loop(cond, step, initial)
    step_indices = jnp.asarray(SELECTED_STEPS, dtype=jnp.int32)
    hidden = {
        "vlm_pooled": vlm_pooled[:, 0],
        "ae_pooled": jnp.swapaxes(pooled, 0, 1),
        "ae_final_tokens": finals,
        "ae_selected_tokens": jnp.swapaxes(selected, 0, 1),
        "denoise_t": times,
        "token_ids": observation.tokenized_prompt[0],
        "token_mask": modality_masks[-1][0],
        "modality_valid_counts": jnp.stack([mask[0].sum(dtype=jnp.int32) for mask in modality_masks]),
        "selected_layers": jnp.asarray(SELECTED_LAYERS, dtype=jnp.int32),
        "selected_steps": step_indices,
        "selected_t": times[step_indices - 1],
    }
    return x_0, hidden, steps""",
    )
    return compile_sibling(source, stock_method, "sample_actions_with_hidden", {
        "_capture_llm": capture_llm,
        "_prefix_modalities": _prefix_modalities,
        "DENOISE_STEPS": DENOISE_STEPS,
        "SELECTED_LAYERS": SELECTED_LAYERS,
        "SELECTED_STEPS": SELECTED_STEPS,
    })


def _compare_actions(stock, captured):
    stock, captured = np.asarray(stock), np.asarray(captured)
    same_shape = stock.shape == captured.shape
    finite = same_shape and np.isfinite(stock).all() and np.isfinite(captured).all()
    return {
        "bitwise_equal": bool(finite and stock.dtype == captured.dtype and stock.tobytes() == captured.tobytes()),
        "max_abs_diff": float(np.max(np.abs(stock.astype(np.float64) - captured.astype(np.float64)))) if finite else None,
    }


class PolicySampler:
    """Reuse Policy.infer and expose the hidden record separately from its normal result."""

    def __init__(self, policy):
        if policy._is_pytorch_model or not getattr(policy._model, "pi05", False):
            raise ValueError("Hidden capture requires the historical JAX π0.5 policy")
        model = policy._model
        llm = model.PaliGemma.llm.module
        if (model.action_horizon != 50 or model_api.IMAGE_KEYS != CAMERA_KEYS
                or tuple((c.depth, c.width) for c in llm.configs) != ((18, 2048), (18, 1024))
                or jnp.dtype(llm.embed_dtype) != jnp.bfloat16
                or int(policy._sample_kwargs.get("num_steps", DENOISE_STEPS)) != DENOISE_STEPS):
            raise ValueError("Hidden capture requires the historical 18-block BF16 π0.5 checkpoint and ten 50-action steps")
        method = sampler_with_hidden(type(model).sample_actions, CaptureGemma.from_stock(llm))
        self._capture = nnx_utils.module_jit(method.__get__(model))
        self.policy = policy
        self._lock = Lock()

    def _infer(self, obs, noise, rng, *, capture):
        policy = copy(self.policy)
        if rng is not None:
            policy._rng = rng
        stock_sampler = policy._sample_actions
        text = TextCapture()
        if capture:
            policy._input_transform = text.wrap(policy._input_transform)
        native, hidden, steps = None, None, None

        def sample(sample_rng, observation, **kwargs):
            nonlocal native, hidden, steps
            if capture:
                native, hidden, steps = self._capture(sample_rng, observation, **kwargs)
            else:
                native = stock_sampler(sample_rng, observation, **kwargs)
            return native

        policy._sample_actions = sample
        try:
            output = policy.infer(obs, noise=noise)
        finally:
            if rng is None:
                self.policy._rng = policy._rng
        if capture:
            hidden, steps = jax.device_get((hidden, steps))
            if int(steps) != DENOISE_STEPS:
                raise RuntimeError(f"Stock π0.5 loop executed {steps} steps, expected {DENOISE_STEPS}")
            instruction, state, known = text.masks(hidden["token_ids"], hidden["token_mask"])
            hidden.update(instruction_token_mask=instruction, state_token_mask=state, text_span_known=known)
        return output, hidden, native

    def infer(self, obs, *, noise=None, rng=None):
        """Return (stock-format policy output, unbatched hidden arrays)."""
        with self._lock:
            output, hidden, _ = self._infer(obs, noise, rng, capture=True)
        return output, hidden

    def verify_equivalence(self, obs, *, rng, noise):
        """Compare native and policy-transformed actions using a fixed pre-split key and noise."""
        if rng is None or noise is None:
            raise ValueError("Action equivalence requires both an explicit policy key and explicit noise")
        with self._lock:
            stock, _, stock_native = self._infer(obs, noise, rng, capture=False)
            captured, _, captured_native = self._infer(obs, noise, rng, capture=True)
        native = _compare_actions(stock_native, captured_native)
        transformed = _compare_actions(stock["actions"], captured["actions"])
        return {"bitwise_equal": native["bitwise_equal"] and transformed["bitwise_equal"],
                "native": native, "transformed": transformed}
