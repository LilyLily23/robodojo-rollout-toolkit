"""Attach capture outputs to the stock Gemma scan and final normalization."""

import inspect
from textwrap import dedent

from flax import linen as nn
import jax
import jax.numpy as jnp
from openpi.models import gemma


SELECTED_LAYERS = (6, 12, 16)
SELECTED_STEPS = (1, 10)
DENOISE_STEPS = 10


def replace_once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise RuntimeError(f"π0.5 capture could not match stock source: {anchor[:120]!r}")
    return source.replace(anchor, replacement, 1)


def stock_source(method):
    return dedent(inspect.getsource(inspect.unwrap(method)))


def compile_sibling(source, method, name, overlay_globals):
    namespace = {}
    scope = dict(inspect.unwrap(method).__globals__, **overlay_globals)
    exec(compile(source, f"<π0.5 capture {name}>", "exec"), scope, namespace)
    return namespace[name]


def _pool_modalities(tokens, masks):
    means = []
    offset = 0
    for valid in masks:
        width = valid.shape[1]
        group = tokens[:, offset : offset + width]
        summed = jnp.sum(jnp.where(valid[..., None], group, 0), axis=1, dtype=jnp.float32)
        count = valid.sum(axis=1, dtype=jnp.int32)
        means.append(summed / jnp.maximum(count, 1)[:, None])
        offset += width
    assert offset == tokens.shape[1]
    return jnp.stack(means, axis=1).astype(jnp.bfloat16)


def _pool_actions(tokens):
    return jnp.mean(tokens, axis=1, dtype=jnp.float32).astype(jnp.bfloat16)


class _CaptureBlock(gemma.Block):
    @nn.compact
    def __call__(self, carry, kv_cache, positions, attn_mask, adarms_cond, deterministic,
                 modality_masks, capture_selected, layer):
        embedded, selected = carry
        # Run the original attention, MLP, and both residual updates in the same scope.
        embedded, kv_cache = super().__call__(embedded, kv_cache, positions, attn_mask, adarms_cond, deterministic)
        if embedded[0] is not None:
            pooled = _pool_modalities(embedded[0], modality_masks)
        else:
            tokens = embedded[1]
            pooled = _pool_actions(tokens)
            matches = layer == jnp.asarray(SELECTED_LAYERS)
            selected = jax.lax.cond(
                capture_selected & jnp.any(matches),
                lambda out: out.at[jnp.argmax(matches)].set(tokens.astype(jnp.bfloat16)),
                lambda out: out,
                selected,
            )
        return (embedded, selected), (kv_cache, pooled)


def _capture_setup():
    stock = gemma.Module.setup
    source = stock_source(stock)
    source = replace_once(source, "        Block,", "        _CaptureBlock,")
    source = replace_once(
        source,
        "),  # 0=kv_cache, 1=positions, 2=mask, 3=adarms_cond, 4=deterministic",
        "    nn.broadcast,  # modality masks\n"
        "            nn.broadcast,  # capture selected action tokens at this denoising step\n"
        "            0,  # one-based block number\n"
        "        ),",
    )
    return compile_sibling(source, stock, "setup", {"_CaptureBlock": _CaptureBlock})


def _capture_call():
    stock = gemma.Module.__call__
    source = stock_source(stock).removeprefix("@at.typecheck\n")
    source = replace_once(
        source,
        '    deterministic: bool = True,\n) -> tuple[Sequence[at.Float[at.Array, "b _t _d"] | None], KVCache]:',
        "    deterministic: bool = True,\n    modality_masks=None,\n    capture_selected=False,\n):",
    )
    source = replace_once(
        source,
        "    embedded, kv_cache = self.layers(embedded, kv_cache, positions, mask, adarms_cond, deterministic)",
        """    vlm = embedded[0] is not None
    selected = None if vlm else jnp.zeros(
        (len(SELECTED_LAYERS), *embedded[1].shape), dtype=jnp.bfloat16
    )
    (embedded, selected), (kv_cache, pooled) = self.layers(
        (embedded, selected), kv_cache, positions, mask, adarms_cond, deterministic,
        modality_masks, capture_selected, jnp.arange(1, self.configs[0].depth + 1)
    )""",
    )
    source = replace_once(source, "    return [", "    normalized = [")
    source = replace_once(
        source,
        "    ], kv_cache",
        """    ]
    final_pooled = _pool_modalities(normalized[0], modality_masks) if vlm else _pool_actions(normalized[1])
    pooled = jnp.concatenate((pooled, final_pooled[None]), axis=0)
    return normalized, kv_cache, pooled, selected""",
    )
    return compile_sibling(source, stock, "__call__", {
        "SELECTED_LAYERS": SELECTED_LAYERS,
        "_pool_modalities": _pool_modalities,
        "_pool_actions": _pool_actions,
    })


class CaptureGemma(gemma.Module):
    """Same names and parameter axes as the stock Linen module."""

    setup = _capture_setup()
    __call__ = _capture_call()

    @classmethod
    def from_stock(cls, module):
        if type(module) is not gemma.Module:
            raise TypeError(f"Expected the stock Gemma Linen module, got {type(module)!r}")
        return cls(configs=module.configs, embed_dtype=module.embed_dtype, dropout=module.dropout,
                   dropout_bdims=module.dropout_bdims, adarms=module.adarms)
