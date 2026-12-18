#!/usr/bin/env python3
"""Report the original checkpoint and full-attention cache size before assigned FLORA inference."""
from __future__ import annotations

import argparse
import json
import struct
from collections import Counter
from pathlib import Path

from fetch_flora import MODEL, REVISION
from stage import sha


def read_tensor_header(path):
    with path.open("rb") as source:
        length = struct.unpack("<Q", source.read(8))[0]
        if not 0 < length < 64 * 2**20:
            raise ValueError(f"Invalid safetensors header size in {path}")
        return json.loads(source.read(length))


def role(name):
    if name.startswith("model.visual."):
        return "vision"
    if ".layers." in name:
        return "text_layers"
    if name.startswith("lm_head."):
        return "output_projection"
    return "text_other"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--max-input", type=int, default=11172)
    parser.add_argument("--max-output", type=int, default=640)
    args = parser.parse_args()
    config = json.loads((args.snapshot / "config.json").read_text())["text_config"]
    receipt_path = args.snapshot / "verified-sha256.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt["model"] != MODEL or receipt["revision"] != REVISION or min(args.max_output, args.max_input) < 1:
        raise ValueError("Expected the published original FLORA snapshot and a positive clip budget")
    sizes, dtypes = Counter(), Counter()
    for filename in receipt["files"]:
        if not filename.endswith(".safetensors"):
            continue
        tensors = read_tensor_header(args.snapshot / filename)
        for name, tensor in tensors.items():
            if name == "__metadata__":
                continue
            a, b = tensor["data_offsets"]
            sizes[role(name)] += b - a
            dtypes[tensor["dtype"]] += b - a
    context = args.max_input + args.max_output
    count = config["layer_types"].count("full_attention")
    kv_cache = 2 * count * config["num_key_value_heads"] * config["head_dim"] * context * 2
    output = {"model_receipt_sha256": sha(receipt_path), "tensor_bytes_by_role": sizes, "tensor_bytes_by_dtype": dtypes,
              "full_attention_layer_count": count, "sequence_bound_tokens": context, "full_attention_kv_bytes": kv_cache,
              "note": "Transient activations, vision processing, GPU context and linear recurrent layers contribute additional memory"}
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
