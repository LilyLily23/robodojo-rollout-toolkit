"""Serve separate fixed-prior token features and genuine same-observation action draws."""

import argparse
import asyncio
import hashlib
import json
import logging
from time import perf_counter_ns

import numpy as np

from initial_features import DiagnosticSampler, FIXED_PRIOR_SEED, fingerprint
from race3_rpc import HEADER, TimedPolicy, observation_digest, parse_query
from contract import ACTION_DIM, HIDDEN_DIM, HORIZON, canonical_chunk, integer

METHOD = "race3_diagnostic"
SCHEMA = "tower-pi05-token-and-sample-diagnostic/v1"
DRAWS = "_tower_draw_count"


def diagnostic_digest(header, tokens, observation, actions):
    digest = hashlib.sha256(json.dumps(header, sort_keys=True, separators=(",", ":")).encode())
    for value in (tokens, observation, actions):
        digest.update(np.ascontiguousarray(value, dtype="<f4"))
    return digest.hexdigest()


def diagnostic_key(policy_seed, step):
    import jax
    from sampler import query_rng

    rng = jax.random.fold_in(query_rng(policy_seed,step//HORIZON),np.uint32(0x44494147))
    return jax.random.fold_in(rng,np.uint32(step))


def independent_draws(rng, count, native_width):
    import jax
    from sampler import extra_sample_rng

    for index in range(count):
        part = extra_sample_rng(rng,index+1)
        noise = jax.random.normal(jax.random.split(part)[1],(1,HORIZON,native_width))
        yield part,np.asarray(noise)


class DiagnosticPolicy(TimedPolicy):
    def __init__(self, stock):
        super().__init__(stock)
        self.diagnostic = DiagnosticSampler(stock._sampler)

    def race3_capture_info(self):
        return super().race3_capture_info() | {"diagnostic_schema":SCHEMA, "fixed_noise_seed":FIXED_PRIOR_SEED,
            "fixed_noise_sha256":self.diagnostic.noise_sha, "token_representation":"last action-expert layer before projection at first reverse-flow model call",
            "observation_representation":"masked mean of output visual-language trunk prefix tokens",
            "draw_seed_scheme":"stock q floor RNG, then diagnostic domain, observed control step and independent sample index folds"}

    def race3_diagnostic(self, observations):
        sent = perf_counter_ns()
        header = parse_query(observations[HEADER])
        draws = integer(observations.get(DRAWS,0),"same-observation sample count",0,32)
        if draws == 1:
            raise ValueError("Entropy comparison needs more than one independent draw")
        encoded = self.stock._encode_observation(observations)
        digest, components = observation_digest(encoded)
        step = header["query_step"]
        rng = diagnostic_key(header["policy_seed"], step)
        tokens, prefix = self.diagnostic.latent(encoded,rng)
        ready_tokens = perf_counter_ns()
        repeated, noise_hashes = [],[]
        first_draw_ms = None
        for index,(part,noise) in enumerate(independent_draws(rng,draws,self.stock.capture_info()["native_action_dim"])):
            transformed, _, _ = self.stock._sampler.infer(encoded,part,hidden=False,noise=noise)
            repeated.append(canonical_chunk(self.stock._unpack_actions(transformed)))
            noise_hashes.append(fingerprint(noise))
            if index == 0:
                first_draw_ms = (perf_counter_ns()-ready_tokens)/1e6
        actions = np.asarray(repeated,dtype=np.float32).reshape(draws,HORIZON,ACTION_DIM)
        if tokens.shape != (HORIZON,HIDDEN_DIM) or prefix.ndim != 1 or not np.isfinite(tokens).all() or not np.isfinite(prefix).all():
            raise ValueError("Invalid first denoising tokens or observation embedding")
        if len(set(noise_hashes)) != draws:
            raise ValueError("Repeated noise samples")
        ready_samples = perf_counter_ns()
        return {"schema":SCHEMA,"query":header,"tokens":tokens,"observation_features":prefix,"samples":actions,
                "rpc_payload_sha256":diagnostic_digest(header,tokens,prefix,actions),"noise_sha256":self.diagnostic.noise_sha,
                "action_draw_noise_sha256":noise_hashes,"observation_sha256":digest,"observation_components_sha256":components,
                "computed_tokens_ms":(ready_tokens-sent)/1e6,"computed_draws_ms":(ready_samples-ready_tokens)/1e6,
                "first_draw_ms":first_draw_ms,"execution":False}


def main():
    from client_server.ws.model_server import PolicyServer, PolicyServerConfig
    from server import make_model

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("port",type=int)
    a=p.parse_args()
    integer(a.port,"port",1,65535)
    logging.basicConfig(level=logging.INFO)
    model=DiagnosticPolicy(make_model())
    print(json.dumps(model.race3_capture_info(),sort_keys=True),flush=True)
    asyncio.run(PolicyServer(model,PolicyServerConfig(host="127.0.0.1",port=a.port)).serve_forever())


if __name__=="__main__":
    main()
