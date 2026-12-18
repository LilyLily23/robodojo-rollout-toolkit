#!/usr/bin/env python3
"""Preserve official FLORA Dense windows and BF16 weights using one GPU with CPU offload."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import torch
import xgrammar
from transformers import AutoConfig, AutoProcessor, GenerationConfig, LogitsProcessorList, Qwen3_5ForConditionalGeneration
from xgrammar.contrib.hf import LogitsProcessor

from fetch_flora import MODEL, REVISION
from stage import sha


def elapsed(start):
    return (perf_counter_ns() - start) / 1_000_000


class TimedGrammar(LogitsProcessor):
    def __init__(self, grammar, label):
        super().__init__(grammar)
        self.label = label
        self.start = perf_counter_ns()
        self.tokens = []

    def __call__(self, input_ids, scores):
        constrained = super().__call__(input_ids, scores)
        self.tokens.append(elapsed(self.start))
        if len(self.tokens) == 1 or len(self.tokens) % 32 == 0:
            print(f"{self.label}: generated candidate {len(self.tokens)} at {self.tokens[-1]:.0f} ms", flush=True)
        return constrained


def resumed_calls(parts, weights_hash, jobs_hash):
    records = {}
    for root in parts:
        with (root / "calls.jsonl").open(encoding="utf-8") as file:
            for line in file:
                row = json.loads(line)
                key = (row["id"], row["clip"])
                if row.get("weights_receipt_sha256") != weights_hash or row.get("jobs_sha256") != jobs_hash:
                    raise ValueError(f"Reuse requires identical real model artifacts and input receipt in {root}")
                if "text" not in row or key in records:
                    raise ValueError(f"A continuation needs one observed generation per clip in {root}")
                records[key] = (root, row)
    return records


def approved_jobs(bundle, ids):
    source = bundle / "jobs.jsonl"
    provenance = json.loads((bundle / "input-provenance.json").read_text())
    by_id = {row["id"]: row["media_sha256"] for row in provenance["episodes"]}
    jobs = []
    with source.open(encoding="utf-8") as content:
        for line in content:
            row = json.loads(line)
            identifier = row["id"]
            if identifier not in ids:
                continue
            if re.fullmatch(r"T-[0-9A-F]{8}", identifier) is None or len(row["videos"]) != 3:
                raise ValueError("Nonanonymous FLORA input")
            paths = [(bundle / m).resolve(strict=True) for m in row["videos"]]
            if any(path.parent != bundle / "episodes" / identifier or sha(path) != by_id[identifier][path.name] for path in paths):
                raise ValueError(f"Offline input differs from reviewed capture {identifier}")
            jobs.append({**row, "videos": [str(path) for path in paths]})
    if len(jobs) != len(ids) or not jobs:
        raise ValueError("Selected episodes are missing or duplicated")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--gpu-gib", type=int, default=34)
    parser.add_argument("--cpu-gib", type=int, default=44)
    parser.add_argument("--max-windows", type=int)
    parser.add_argument("--processor-only", action="store_true")
    parser.add_argument("--resume-from", type=Path, nargs="+", default=[])
    args = parser.parse_args()
    if args.max_windows is not None and args.max_windows < 1:
        parser.error("Window limit must be positive")
    if args.processor_only and args.resume_from:
        parser.error("Only actual generations can be continued")
    snapshot = args.snapshot.resolve(strict=True)
    sys.path.insert(0, str(snapshot))
    from batch_utils import core
    from batch_utils.dense_reward import summarize
    from batch_utils.engine import COLLAGE_VIDEO_SIZE, render

    checkpoint = snapshot / "verified-sha256.json"
    if not args.processor_only:
        provenance = json.loads(checkpoint.read_text())
        if provenance["model"] != MODEL or provenance["revision"] != REVISION:
            raise ValueError("Wrong FLORA release")
        for name, digest in provenance["files"].items():
            if not (snapshot / name).resolve().is_relative_to(snapshot) or sha(snapshot / name) != digest:
                raise ValueError(f"Incorrect original snapshot artifact {name}")
        if torch.cuda.device_count() != 1:
            raise RuntimeError("Select one assigned GPU")
    jobs = approved_jobs(args.bundle.resolve(strict=True), args.ids)
    weights_hash = None if args.processor_only else sha(checkpoint)
    jobs_hash = sha(args.bundle / "jobs.jsonl")
    available = resumed_calls(args.resume_from, weights_hash, jobs_hash)
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter_ns()
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    generation = GenerationConfig.from_pretrained(snapshot, local_files_only=True)
    grammar_tokenizer = xgrammar.TokenizerInfo.from_huggingface(processor.tokenizer, vocab_size=config.text_config.vocab_size,
                                                                stop_token_ids=generation.eos_token_id)
    grammar = xgrammar.GrammarCompiler(grammar_tokenizer, max_threads=2).compile_regex(core.dense_regex())
    model = None
    runtime_kernels = None
    if not args.processor_only:
        from transformers.models.qwen3_5 import modeling_qwen3_5

        runtime_kernels = {name: getattr(modeling_qwen3_5, name, None) is not None for name in (
            "causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule")}
        runtime_kernels["all_fast_paths"] = bool(getattr(modeling_qwen3_5, "is_fast_path_available", False))
        print(f"Transformers linear attention kernels: {runtime_kernels}", flush=True)
        config.output_hidden_states = False
        config.text_config.output_hidden_states = False
        gpu_free, gpu_total = torch.cuda.mem_get_info()
        if args.gpu_gib * 2**30 >= gpu_free:
            raise RuntimeError(f"Requested GPU weight memory exceeds available memory ({gpu_free}/{gpu_total} bytes)")
        model = Qwen3_5ForConditionalGeneration.from_pretrained(snapshot, config=config, dtype=torch.bfloat16,
                    device_map="auto", max_memory={0: f"{args.gpu_gib}GiB", "cpu": f"{args.cpu_gib}GiB"},
                    attn_implementation="sdpa", local_files_only=True).eval()
        if "disk" in model.hf_device_map.values():
            raise RuntimeError("Unplanned disk offload would exceed the run window")
    setup_ms = elapsed(start)
    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("TOWER_RACE3_JOB_ID", str(os.getpid()))
    print(f"job={job_id}, setup_ms={setup_ms:.0f}, mode={'processor-only' if model is None else 'BF16 CPU offload'}", flush=True)
    n_windows, n_reused, wall = 0, 0, perf_counter_ns()
    with ((args.output / "calls.jsonl").open("x", encoding="utf-8") as calls,
          (args.output / "started-calls.jsonl").open("x", encoding="utf-8") as requests,
          (args.output / "dense.jsonl").open("x", encoding="utf-8") as output):
        for job in jobs:
            collage = core.Collage(job["videos"])
            windows = core.dense_windows(collage.num_frames, collage.fps)
            if args.max_windows is not None:
                todo = windows[:max(0, args.max_windows - n_windows)]
                if not todo:
                    break
            else:
                todo = windows
            collage.frames(sorted({i for window in todo for i in window.frame_indices}))
            outputs, decoded = [], []
            for window in todo:
                start = perf_counter_ns()
                frames = collage.frames(window.frame_indices)
                metadata = core.video_metadata(window.frame_indices, collage.fps, collage.num_frames)
                sampling = metadata.pop("do_sample_frames")
                prompt = render(processor, core.dense_messages(job["task"], window), thinking=False)
                inputs = processor(text=[prompt], videos=[frames], videos_kwargs={"size": COLLAGE_VIDEO_SIZE,
                    "video_metadata": [metadata], "do_sample_frames": sampling}, return_tensors="pt")
                token_count = int(inputs.input_ids.shape[1])
                if inputs.video_grid_thw.tolist() != [[32, collage.height // 16, collage.width // 16]]:
                    raise RuntimeError("Transformers changed official Dense sampled frames or collage size")
                if token_count + core.DENSE_MAX_TOKENS > 16384:
                    raise RuntimeError(f"Input exceeds official nominal context for {job['id']}")
                prep_ms = elapsed(start)
                signature = {"id": job["id"], "clip": window.index, "anchor_frame": window.anchor,
                             "width": collage.width, "height": collage.height, "visual_grid": inputs.video_grid_thw.tolist(),
                             "frames": list(window.frame_indices), "input_tokens": token_count,
                             "processor_video_tensor_sha256": sha256(inputs.pixel_values_videos.contiguous().numpy()).hexdigest(),
                             "processor_input_ids_sha256": sha256(inputs.input_ids.contiguous().numpy()).hexdigest(),
                             "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
                             "weights_receipt_sha256": weights_hash, "jobs_sha256": jobs_hash}
                record = {**signature, "prepare_ms": prep_ms}
                if model is not None:
                    cached = available.pop((job["id"], window.index), None)
                    if cached:
                        original, saved = cached
                        if any(saved[key] != value for key, value in signature.items()):
                            raise ValueError(f"Cannot reuse a changed official clip: {job['id']}/{window.index}")
                        record = {**saved, "reused_from_calls_sha256": sha(original / "calls.jsonl")}
                        answer = record["text"]
                        n_reused += 1
                    else:
                        start = perf_counter_ns()
                        label = f"{job['id']} {window.index + 1}/{len(windows)}"
                        requests.write(json.dumps({**signature, "job": job_id, "started_monotonic_ns": start}) + "\n")
                        requests.flush()
                        print(f"Started {label}: {token_count} input tokens", flush=True)
                        constraint = TimedGrammar(grammar, label)
                        inputs.pixel_values_videos = inputs.pixel_values_videos.to(torch.bfloat16)
                        inputs = inputs.to("cuda")
                        try:
                            with torch.inference_mode():
                                tokens = model.generate(**inputs, do_sample=False, use_cache=True, max_new_tokens=core.DENSE_MAX_TOKENS,
                                                         pad_token_id=processor.tokenizer.pad_token_id, logits_to_keep=1,
                                                         logits_processor=LogitsProcessorList([constraint]), output_hidden_states=False)
                        except Exception as failure:
                            requests.write(json.dumps({**signature, "job": job_id, "failure": type(failure).__name__,
                                                       "wall_ms_before_error": elapsed(start), "candidate_token_count": len(constraint.tokens),
                                                       "last_candidate_token_ms": constraint.tokens[-1] if constraint.tokens else None}) + "\n")
                            requests.flush()
                            raise
                        generated = tokens[0, token_count:]
                        answer = processor.tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                        record.update({"generation_ms": elapsed(start), "first_token_ms": constraint.tokens[0],
                                       "last_candidate_logits_ms": constraint.tokens[-1], "candidate_token_count": len(constraint.tokens),
                                       "output_tokens": int(generated.shape[0]), "text": answer, "generation_job": job_id})
                    result = core.parse_dense(answer)
                    record.update({"validated": result.valid, "error": result.error,
                                   "unmatched_rationales": result.unmatched_rationales, "missing_rationales": result.missing_rationales})
                    outputs.append(answer)
                    decoded.append(result)
                calls.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                calls.flush()
                n_windows += 1
                print(f"{job['id']} clip {window.index + 1}/{len(windows)}: {token_count} in, "
                      f"{record.get('output_tokens', 0)} out, {record.get('generation_ms', 0):.0f} ms, "
                      f"valid={record.get('validated')}", flush=True)
            if len(decoded) == len(windows):
                row = summarize(job, collage, windows, decoded, outputs, core.DENSE_TAIL_TRIM_S, True)
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                output.flush()
            collage.release()
    if available:
        raise ValueError("Some provided continuation clips were not consumed")
    report = {"job": job_id, "model": MODEL, "revision": REVISION, "weights_sha256": weights_hash,
              "offline_lookahead": True, "processor_only": args.processor_only, "windows": n_windows,
              "reused_generation_receipts": n_reused, "generations_started_here": 0 if args.processor_only else n_windows - n_reused,
              "jobs_sha256": jobs_hash, "media_provenance_sha256": sha(args.bundle / "input-provenance.json"),
              "setup_ms": setup_ms, "wall_ms": elapsed(wall), "runner_sha256": sha(Path(__file__)),
              "official_reuse": ["weights", "window frames", "collage geometry", "prompt", "regex", "greedy", "parser", "stitching"],
              "output_sha256": {item.name: sha(item) for item in args.output.glob("*.jsonl")},
              "runtime": "Transformers BF16 with Accelerate CPU offload, XGrammar and PyTorch SDPA"}
    if model is not None:
        report["active_linear_attention_kernels"] = runtime_kernels
        report["device_map_entries"] = Counter(str(x) for x in model.hf_device_map.values())
        report["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
