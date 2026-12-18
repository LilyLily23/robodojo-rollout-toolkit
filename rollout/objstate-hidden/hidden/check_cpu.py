"""Compare stock and captured π0.5 actions on CPU with a fixed observation and noise.

Run from probe-2round with the historical OpenPI environment and JAX_PLATFORMS=cpu.
The cached stock PaliGemma tokenizer is required.
"""

import argparse
from pathlib import Path
from threading import Lock

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from openpi import transforms
from openpi.models import gemma, pi0, tokenizer
from openpi.policies import policy
from openpi.shared import nnx_utils

from .gemma_capture import CaptureGemma
from .sampler import CAMERA_KEYS, PolicySampler, _compare_actions, sampler_with_hidden
from .text_capture import TextCapture


class _ImageTokens(nnx.Module):
    def __call__(self, images, *, train=False):
        # Give the experts nonidentical image tokens with a cheap encoder.
        channels = images[:, 0, :3, 0:1]
        return jnp.repeat(channels, 16, axis=-1), None


class _SmallPi05(pi0.Pi0):
    def __init__(self):
        pi0._model.BaseModel.__init__(self, action_dim=5, action_horizon=50, max_token_len=64)
        self.pi05 = True
        self.deterministic = True
        small_gemma = gemma.Module(
            configs=[gemma.Config(width, 18, 24, 2, 1, 8) for width in (16, 8)],
            embed_dtype="bfloat16",
            adarms=True,
        )
        rngs = nnx.Rngs(77)
        llm = nnx.bridge.ToNNX(small_gemma)
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True])
        self.PaliGemma = nnx.Dict(llm=llm, img=_ImageTokens())
        self.action_in_proj = nnx.Linear(5, 8, rngs=rngs)
        self.time_mlp_in = nnx.Linear(8, 8, rngs=rngs)
        self.time_mlp_out = nnx.Linear(8, 8, rngs=rngs)
        self.action_out_proj = nnx.Linear(8, 5, rngs=rngs)


def _check_spans(stock_tokenizer, prompt, state):
    ids, mask = stock_tokenizer.tokenize(prompt, state)
    text = TextCapture(prompt, state, stock_tokenizer._tokenizer)
    instruction, discrete_state, known = text.masks(ids, mask)
    assert known and instruction.any() and discrete_state.any()
    assert not np.any(instruction & discrete_state)
    assert not np.any((instruction | discrete_state) & ~mask)
    np.testing.assert_array_equal(text.masks(ids[:5], mask[:5])[0], instruction[:5])
    assert not text.masks(ids[:5], mask[:5])[1].any()
    wrong = ids.copy()
    wrong[0] += 1
    assert not text.masks(wrong, mask)[2]


def _check_reduced_width():
    model = _SmallPi05()
    stock_tokenizer = tokenizer.PaligemmaTokenizer(model.max_token_len)
    stock = policy.Policy(model, transforms=[transforms.TokenizePrompt(stock_tokenizer, discrete_state_input=True)])
    prompt = "四角いボウルを_積んで\nください。"
    state = np.linspace(-1.05, 1.05, 5, dtype=np.float32)
    _check_spans(stock_tokenizer, prompt, state)
    images = {
        key: np.random.default_rng(index).uniform(-1, 1, (224, 224, 3)).astype(np.float32)
        for index, key in enumerate(CAMERA_KEYS)
    }
    obs = {"image": images, "image_mask": dict(zip(CAMERA_KEYS, (True, False, True), strict=True)),
           "state": state, "prompt": prompt}
    rng = jax.random.key(42)
    noise = np.random.default_rng(43).normal(size=(50, 5)).astype(np.float32)
    previous_rng = np.asarray(jax.random.key_data(stock._rng)).copy()

    # The production constructor enforces checkpoint widths. Exercise the same
    # sampler, batching and stock Policy glue with smaller random weights here.
    capture = object.__new__(PolicySampler)
    capture.policy = stock
    capture._lock = Lock()
    method = sampler_with_hidden(type(model).sample_actions, CaptureGemma.from_stock(model.PaliGemma.llm.module))
    capture._capture = nnx_utils.module_jit(method.__get__(model))

    equivalence = capture.verify_equivalence(obs, rng=rng, noise=noise)
    assert equivalence["bitwise_equal"], equivalence
    _, hidden = capture.infer(obs, rng=rng, noise=noise)
    np.testing.assert_array_equal(jax.random.key_data(stock._rng), previous_rng)
    np.testing.assert_array_equal(hidden["selected_layers"], (6, 12, 16))
    np.testing.assert_array_equal(hidden["selected_steps"], (1, 10))
    np.testing.assert_array_equal(hidden["selected_t"], hidden["denoise_t"][[0, 9]])
    times = [np.float32(1)]
    for _ in range(9):
        times.append(times[-1] + np.float32(-0.1))
    np.testing.assert_array_equal(hidden["denoise_t"], times)
    assert hidden["text_span_known"] and hidden["instruction_token_mask"].any() and hidden["state_token_mask"].any()
    ids, valid = stock_tokenizer.tokenize(prompt, state)
    np.testing.assert_array_equal(hidden["token_ids"], ids)
    np.testing.assert_array_equal(hidden["token_mask"], valid)
    np.testing.assert_array_equal(hidden["modality_valid_counts"], (3, 0, 3, valid.sum()))
    for key, shape in {
        "vlm_pooled": (19, 4, 16), "ae_pooled": (19, 10, 8),
        "ae_final_tokens": (10, 50, 8), "ae_selected_tokens": (3, 2, 50, 8),
    }.items():
        assert hidden[key].shape == shape and hidden[key].dtype == jnp.bfloat16, key
        assert np.isfinite(hidden[key]).all() and np.any(hidden[key]), key
    assert not np.any(hidden["vlm_pooled"][:, 1])
    np.testing.assert_allclose(hidden["ae_final_tokens"].astype(np.float32).mean(axis=1),
                               hidden["ae_pooled"][-1].astype(np.float32), rtol=0.004, atol=0.001)
    for index, layer in enumerate(hidden["selected_layers"]):
        np.testing.assert_allclose(hidden["ae_selected_tokens"][index].astype(np.float32).mean(axis=1),
                                   hidden["ae_pooled"][layer - 1][[0, 9]].astype(np.float32), rtol=0.004, atol=0.001)

    # The implicit RNG path uses exactly one stock advance and generated noise.
    expected = stock.infer(obs)
    expected_rng = np.asarray(jax.random.key_data(stock._rng)).copy()
    stock._rng = jax.random.wrap_key_data(previous_rng)
    actions, _ = capture.infer(obs)
    assert _compare_actions(expected["actions"], actions["actions"])["bitwise_equal"]
    np.testing.assert_array_equal(jax.random.key_data(stock._rng), expected_rng)
    print("CPU π0.5 capture check passed", equivalence)


def _check_checkpoint(robodojo):
    import yaml
    from XPolicyLab.policy.Pi_05.model import Model

    policy_dir = robodojo.resolve() / "XPolicyLab/policy/Pi_05"
    with (policy_dir / "deploy.yml").open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    checkpoint = "RoboDojo-sim-arx_x5-joint-0"
    config.update(
        bench_name="RoboDojo",
        task_name="stack_bowls",
        ckpt_name=checkpoint,
        env_cfg_type="arx_x5",
        seed=0,
        checkpoint_path=str(policy_dir / "checkpoints" / checkpoint / "59999"),
        action_type="joint",
        action_dim=14,
    )
    sampler = PolicySampler(Model(config).policy)
    random = np.random.default_rng(112)
    obs = {
        "images": {name: random.integers(0, 256, (3, 224, 224), dtype=np.uint8)
                   for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
        "state": np.array([0.0] * 6 + [0.04] + [0.0] * 6 + [0.04], dtype=np.float32),
        "prompt": "ボウルを積み重ねてください。",
    }
    rng = jax.random.key(42)
    noise = random.standard_normal((50, 32), dtype=np.float32)
    result = sampler.verify_equivalence(obs, rng=rng, noise=noise)
    assert result["bitwise_equal"], result
    print("Canonical CPU action equivalence", result)
    output, hidden = sampler.infer(obs, rng=rng, noise=noise)
    expected_shapes = {
        "vlm_pooled": (19, 4, 2048), "ae_pooled": (19, 10, 1024),
        "ae_final_tokens": (10, 50, 1024), "ae_selected_tokens": (3, 2, 50, 1024),
    }
    for key, shape in expected_shapes.items():
        assert hidden[key].shape == shape and hidden[key].dtype == jnp.bfloat16, key
    assert output["actions"].shape == (50, 14)
    np.testing.assert_array_equal(hidden["modality_valid_counts"], (256, 256, 256, 63))
    assert hidden["token_ids"].shape == hidden["token_mask"].shape == (200,)
    assert hidden["text_span_known"] and not np.any(hidden["instruction_token_mask"] & hidden["state_token_mask"])
    assert hidden["instruction_token_mask"].sum() == 8 and hidden["state_token_mask"].sum() == 43
    np.testing.assert_array_equal(hidden["selected_t"], hidden["denoise_t"][[0, 9]])
    print("Canonical CPU capture arrays", {key: (value.shape, str(value.dtype)) for key, value in hidden.items()})
    print("Canonical CPU capture times", hidden["denoise_t"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robodojo", type=Path, help="test the historical checkpoint in this checkout")
    args = parser.parse_args()
    if jax.default_backend() != "cpu":
        parser.error("run with JAX_PLATFORMS=cpu")
    if args.robodojo is None:
        _check_reduced_width()
    else:
        _check_checkpoint(args.robodojo)


if __name__ == "__main__":
    main()
