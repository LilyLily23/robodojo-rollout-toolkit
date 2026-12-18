# π0.5 hidden capture

`PolicySampler(stock_policy).infer(obs, noise=None, rng=None)` runs the historical OpenPI input and output transforms and returns the normal policy result plus one unbatched hidden record. The default uses the loaded policy's RNG stream. An explicit pre-split policy key isolates the call from that stream.

The stock Gemma block runs within its original Linen parameter scope. The capture reads each block after its residual updates and appends the final normalization separately. The prefix populates the original KV cache as it yields the camera and text means. The original denoising loop computes velocity and actions, yielding hidden signals from the action expert before projection. Selected intermediate action tokens are retained at the first and last denoising steps. The stock observation, attention masks, positions, loop predicate, step update, and checkpoint parameter layout are reused.

| Field | Shape | Layout |
| --- | --- | --- |
| `vlm_pooled` | `[19, 4, 2048]` | Block, modality, feature. Modalities are head, left wrist, right wrist, and valid text. |
| `ae_pooled` | `[19, 10, 1024]` | Block, step, feature. Each value pools the 50 action positions. |
| `ae_final_tokens` | `[10, 50, 1024]` | Step, action position, feature. Taken after final normalization and before velocity projection. |
| `ae_selected_tokens` | `[3, 2, 50, 1024]` | Selected block, selected step, action position, feature. |

The four arrays use BF16. Means accumulate in FP32, and a modality with zero valid tokens has a zero mean. In the pooled arrays, positions 0–17 are blocks 1–18 and position 18 is the final normalization. `selected_layers` contains `[6, 12, 16]`, `selected_steps` contains `[1, 10]`, and `selected_t` contains the model times at these one-based steps. `denoise_t` contains all ten model times before each update.

`token_ids` and `token_mask` reflect the actual model text, including padding in the fixed sequence of 200 positions. `modality_valid_counts` follows the VLM modality order. The aligned `instruction_token_mask` and `state_token_mask` contain the zero-based token positions for the cleaned instruction and discretized normalized state. The mapper verifies the visible IDs with the same SentencePiece model. It excludes framing tokens and pieces that straddle a content boundary with non-whitespace characters. `text_span_known` records whether that mapping was verified. A verified span can be empty if it falls beyond the truncated sequence. An unverified map yields two empty masks.

## CPU checks

Run from the Sim workspace with the cached PaliGemma tokenizer available. The command checks the canonical checkpoint against stock `Policy.infer` using a synthetic three-camera observation with a Japanese instruction, the same pre-split key, and the same explicit `(50, 32)` float32 noise. It compares the model-native actions and the policy-transformed actions separately. Omit `--robodojo projects/RoboDojo` for a quicker reduced-width check using the same stock 18-block code. That check covers a masked wrist, exact timestep values, selected-token pooling, text truncation, and the implicit RNG advance.

```bash
JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
PYTHONPATH=projects/RoboDojo:.delivery-20261201-stage/probe-2round \
projects/RoboDojo/XPolicyLab/policy/Pi_05/openpi/.venv/bin/python -B \
  -m hidden.check_cpu --robodojo projects/RoboDojo
```

On the local CPU, `RoboDojo-sim-arx_x5-joint-0/59999` with `pi05_base_aloha_full_sim_arx-x5_seed_0` and `arx_x5_sim` produced bitwise-identical actions in both comparisons. Maximum absolute difference was `0.0`. The fixture returned all four specified BF16 shapes, modality counts `[256, 256, 256, 63]`, and verified Japanese instruction and state masks with 8 and 43 tokens. The four BF16 outputs total 2,338,816 bytes per query. The selected-layer buffer inside the Gemma scan is 307,200 bytes. Runtime peak memory and added latency depend on the compiled device executable.
