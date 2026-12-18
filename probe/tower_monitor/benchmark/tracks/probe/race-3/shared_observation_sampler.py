"""Reuse the same-observation visual-language cache across independent π0.5 draws."""

import numpy as np


def denoise_tokens(model, observation, prefix_mask, cache, noisy_actions, timestep):
    import einops
    import jax.numpy as jnp
    from openpi.models.pi0 import make_attn_mask

    batch_size = noisy_actions.shape[0]
    tokens, mask, causal, conditioning = model.embed_suffix(observation, noisy_actions, jnp.broadcast_to(timestep, batch_size))
    attention = jnp.concatenate([einops.repeat(prefix_mask, "b p -> b s p", s=tokens.shape[1]), make_attn_mask(mask, causal)], axis=-1)
    positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(mask, axis=-1) - 1
    (_, output), _ = model.PaliGemma.llm([None, tokens], mask=attention, positions=positions,
                                         kv_cache=cache, adarms_cond=[None, conditioning])
    return output[:, -model.action_horizon:]


def sample_with_cache(model, single_observation, noise, *, fixed_prior=None, num_steps=10):
    import jax
    import jax.numpy as jnp
    from openpi.models.model import preprocess_observation
    from openpi.models.pi0 import make_attn_mask

    if single_observation.state.shape[0] != 1:
        raise ValueError("The cache is shared only across samples of one observation")
    observation = preprocess_observation(None, single_observation, train=False)
    tokens, prefix_mask, prefix_causal = model.embed_prefix(observation)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    (prefix_output, _), cache = model.PaliGemma.llm([tokens, None], mask=make_attn_mask(prefix_mask, prefix_causal), positions=positions)
    token_readout = None
    if fixed_prior is not None:
        token_readout = denoise_tokens(model, observation, prefix_mask, cache, fixed_prior, jnp.float32(1.)).astype(jnp.float32)
    prefix_readout = jnp.sum(prefix_output.astype(jnp.float32) * prefix_mask[..., None], axis=1) / jnp.sum(prefix_mask, axis=1)[:, None]

    count = noise.shape[0]
    observations = jax.tree.map(lambda value: jnp.broadcast_to(value, (count, *value.shape[1:])), observation)
    masks = jnp.broadcast_to(prefix_mask, (count, prefix_mask.shape[1]))
    # Gemma scans transformer layers in axis 0, followed by the cache's batch axis.
    caches = jax.tree.map(lambda value: jnp.broadcast_to(value, (value.shape[0], count, *value.shape[2:])), cache)
    dt = -1. / num_steps

    def advance(carry):
        actions, time = carry
        suffix = denoise_tokens(model, observations, masks, caches, actions, time)
        velocity = model.action_out_proj(suffix)
        return actions + dt * velocity, time + dt

    def unfinished(carry):
        return carry[1] >= -dt / 2

    actions, _ = jax.lax.while_loop(unfinished, advance, (noise, 1.))
    return actions, token_readout, prefix_readout


class SharedObservationSampler:
    def __init__(self, stock):
        from openpi.shared.nnx_utils import module_jit

        self.stock = stock
        self.policy = stock._sampler.policy
        self.sample = module_jit(sample_with_cache.__get__(self.policy._model))

    def __call__(self, encoded, draws, fixed_prior=None):
        import jax
        import jax.numpy as jnp
        from openpi.models.model import Observation
        from contract import canonical_chunk

        copied = jax.tree.map(lambda value: value, encoded)
        transformed = self.policy._input_transform(copied)
        data = jax.tree.map(lambda value: jnp.asarray(value)[None, ...], transformed)
        observation = Observation.from_dict(data)
        noise = jnp.asarray(np.concatenate([noise for _, noise in draws], axis=0))
        prior = None if fixed_prior is None else jnp.asarray(fixed_prior)
        chunks, tokens, prefix = self.sample(observation, noise, fixed_prior=prior, **self.policy._sample_kwargs)
        state = np.asarray(data['state'][0])
        command_batch = []
        for chunk in np.asarray(chunks):
            private_decoded = self.policy._output_transform({'state': state, 'actions': chunk})['actions']
            command_batch.append(canonical_chunk(self.stock._unpack_actions(private_decoded)))
        return np.stack(command_batch), None if tokens is None else np.asarray(tokens[0]), np.asarray(prefix[0])
