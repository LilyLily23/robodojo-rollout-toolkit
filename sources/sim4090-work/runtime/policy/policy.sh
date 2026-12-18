#!/usr/bin/env bash
set -euo pipefail

usage() {
  printf 'Usage: %s {pi05|wallx} {dry-run|check|cuda|assets|serve|probe} [task] [port]\n' "$0"
}
fail() {
  printf '%s\n' "$*" >&2
  exit 1
}

if [[ "${1:-}" == --help ]]; then
  usage
  exit 0
fi
if (( $# < 2 || $# > 4 )); then
  usage >&2
  exit 2
fi

policy=$1
mode=$2
task=${3:-pour_liquid_into_cup}
runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=$(cd -- "$runtime/../.." && pwd -P)
data=${POLICY_DATA_ROOT:-/shared/public/hehexie/Sim}
host=${POLICY_HOST:-127.0.0.1}
cache="$runtime/cache/$policy"
policy_overrides=()

case "$policy" in
  pi05)
    source_root=${PI05_SOURCE:-$root/projects/RoboDojo}
    name=Pi_05
    checkpoint_name=RoboDojo-sim-arx_x5-joint-0
    checkpoint=${PI05_CHECKPOINT:-$data/pi05_ckpt/$checkpoint_name/59999}
    tokenizer=${PI05_TOKENIZER:-$data/pi05_cache/big_vision/paligemma_tokenizer.model}
    python="$root/.venv-pi05/bin/python"
    default_port=6410
    policy_overrides+=(action_type=joint action_dim=14)
    ;;
  wallx)
    source_root=${WALLX_SOURCE:-$root/v2/takeover_restore/wallx_run}
    name=WallX
    checkpoint_name=wall-oss-1.0-lite-robodojo
    checkpoint=${WALLX_CHECKPOINT:-$data/v2/takeover_4090/ckpts/$checkpoint_name/checkpoint}
    python="$root/.venv-wallx/bin/python"
    default_port=6420
    policy_overrides+=(action_type=ee device=cuda:0)
    ;;
  *) fail "Unknown policy: $policy" ;;
esac

port=${4:-$default_port}
[[ "$port" =~ ^[0-9]{1,5}$ ]] && (( 10#$port >= 1 && 10#$port <= 65535 )) || fail "Invalid port: $port"
port=$((10#$port))
policy_dir="$source_root/XPolicyLab/policy/$name"
entrypoint="$source_root/XPolicyLab/setup_policy_server.py"
deploy="$policy_dir/deploy.yml"
export PYTHONPATH="$source_root:$source_root/XPolicyLab"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME="$cache" TMPDIR="$runtime/tmp"
export HF_HOME="$cache/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export CUDA_CACHE_PATH="$cache/cuda"
if [[ "$policy" == pi05 ]]; then
  export PYTHONPATH="$PYTHONPATH:$policy_dir/openpi/src:$policy_dir/openpi/packages/openpi-client/src"
  export OPENPI_DATA_HOME="$cache/openpi"
  export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.40}
else
  export PYTHONPATH="$PYTHONPATH:$source_root/wall-x"
  export WALLX_VISION_ATTN_IMPLEMENTATION=${WALLX_VISION_ATTN_IMPLEMENTATION:-sdpa}
fi

command=("$python" -u "$entrypoint" --config_path "$deploy" --protocol ws --host "$host" --port "$port"
  --overrides bench_name=RoboDojo "task_name=$task" "ckpt_name=$checkpoint_name" env_cfg_type=arx_x5
  seed=0 "policy_name=$name" "checkpoint_path=$checkpoint" "${policy_overrides[@]}")

if [[ "$mode" == assets ]]; then
  if [[ "$policy" == pi05 ]]; then
    exec python3 -B "$runtime/verify_assets.py" "$policy" "$checkpoint" "$tokenizer"
  fi
  exec python3 -B "$runtime/verify_assets.py" "$policy" "$checkpoint"
fi

if [[ "$mode" == dry-run ]]; then
  printf 'cd %q\n' "$policy_dir"
  printf 'PYTHONPATH=%q\n' "$PYTHONPATH"
  printf 'CUDA_VISIBLE_DEVICES=%q\n' "${CUDA_VISIBLE_DEVICES:-<set one GPU>}"
  if [[ "$policy" == pi05 ]]; then
    printf 'XLA_PYTHON_CLIENT_MEM_FRACTION=%q\nOPENPI_DATA_HOME=%q\nTokenizer=%q\n' \
      "$XLA_PYTHON_CLIENT_MEM_FRACTION" "$OPENPI_DATA_HOME" "$tokenizer"
  else
    printf 'WALLX_VISION_ATTN_IMPLEMENTATION=%q\n' "$WALLX_VISION_ATTN_IMPLEMENTATION"
  fi
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi

[[ -x "$python" ]] || fail "Missing policy Python: $python"
[[ -r "$entrypoint" && -r "$deploy" ]] || fail "Missing policy source under: $source_root"
mkdir -p -- "$cache" "$TMPDIR"
cd -- "$policy_dir"

case "$mode" in
  check)
    CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu exec "$python" -u "$runtime/check.py" "$policy" cpu "${command[@]:3}"
    ;;
  cuda)
    [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != *,* ]] || fail 'Set CUDA_VISIBLE_DEVICES to one visible GPU.'
    JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false exec "$python" -u "$runtime/check.py" "$policy" cuda
    ;;
  serve)
    [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "$CUDA_VISIBLE_DEVICES" != *,* ]] || fail 'Set CUDA_VISIBLE_DEVICES to one visible GPU.'
    if [[ "$policy" == pi05 ]]; then
      for file in "$checkpoint/params/_METADATA" "$checkpoint/params/manifest.ocdbt" \
        "$checkpoint/assets/arx_x5_sim/norm_stats.json" "$tokenizer"; do
        [[ -s "$file" ]] || fail "Missing or empty Pi_05 asset: $file"
      done
      mkdir -p -- "$OPENPI_DATA_HOME/big_vision"
      cached="$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
      (
        flock 9
        if ! cmp -s -- "$tokenizer" "$cached"; then
          cp -- "$tokenizer" "$cached"
        fi
      ) 9>"$OPENPI_DATA_HOME/.prepare.lock"
      export JAX_PLATFORMS=cuda
    else
      for file in "$checkpoint/"{config.json,config.yml,global_step.pth,model.safetensors,normalizer_action.pth,normalizer_propri.pth} \
        "$checkpoint/../assets/processor/"{chat_template.jinja,processor_config.json,tokenizer.json,tokenizer_config.json}; do
        [[ -s "$file" ]] || fail "Missing or empty WallX asset: $file"
      done
    fi
    exec "${command[@]}"
    ;;
  probe)
    CUDA_VISIBLE_DEVICES= exec "$python" -u "$runtime/probe.py" "$policy" "$host" "$port" "$task"
    ;;
  *) fail "Unknown mode: $mode" ;;
esac
