#!/usr/bin/env bash
set -euo pipefail
umask 077
runtime=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$runtime/../.." && pwd)
venv=$root/.venv-sim

if [[ $# -eq 0 ]]; then
    if [[ ! -x "$venv/bin/python" ]]; then
        uv venv --managed-python --python 3.11 --no-python-downloads "$venv"
    fi
    python=$venv/bin/python
    install_vendors() {
        local requirements=$1 index=$2 fallback=${3:-$2}
        if ! uv pip install --offline --no-deps --python "$python" --index "$index" -r "$runtime/$requirements"; then
            uv pip install --no-deps --python "$python" --index "$fallback" -r "$runtime/$requirements"
        fi
    }
    install_vendors requirements-isaac.txt https://pypi.nvidia.com
    install_vendors requirements-cu128.txt https://download.pytorch.org/whl/cu128 https://download-r2.pytorch.org/whl/cu128
    uv pip install --offline --no-deps --python "$python" -r "$runtime/requirements-pypi.txt" ||
        uv pip install --no-deps --python "$python" -r "$runtime/requirements-pypi.txt"
elif [[ $# -ne 1 || $1 != --sources-only ]]; then
    printf 'Usage: %s [--sources-only]\n' "$0" >&2
    exit 2
fi

python=$venv/bin/python
vendor=$root/projects/robodojo-x1pro/third_party
stage=$runtime/sources
lab=(isaaclab isaaclab_assets isaaclab_contrib isaaclab_mimic isaaclab_rl isaaclab_tasks)

# Build metadata in runtime/sim. The packages and extension payloads stay in the migrated source tree.
"$python" -B - "$vendor" "$stage" "${lab[@]}" <<'PY'
from pathlib import Path
import shutil
import sys

vendor, stage = map(Path, sys.argv[1:3])


def stage_package(source, destination, entry_names):
    destination.mkdir(parents=True, exist_ok=True)
    for name in entry_names:
        entry = source / name
        if not entry.exists():
            raise FileNotFoundError(entry)
        target = destination / name
        if name in {"setup.py", "pyproject.toml"}:
            shutil.copy2(entry, target)
        elif target.is_symlink():
            if target.readlink() != entry:
                raise RuntimeError(f"Unexpected link {target} -> {target.readlink()}")
        else:
            target.symlink_to(entry, target_is_directory=entry.is_dir())


lab = vendor / 'IsaacLab'
stage_package(lab, stage / 'IsaacLab', ('apps',))
for name in sys.argv[3:]:
    source = lab / 'source' / name
    entries = ['setup.py', 'pyproject.toml', 'config', name]
    if (source / 'data').is_dir():
        entries.append('data')
    stage_package(source, stage / 'IsaacLab' / 'source' / name, entries)
stage_package(vendor / 'curobo', stage / 'curobo', ('setup.py', 'pyproject.toml', 'README.md', 'LICENSE', 'curobo', 'robot'))
PY

editables=()
for name in "${lab[@]}"; do
    editables+=(-e "$stage/IsaacLab/source/$name")
done
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO=0.0.0
export CUROBO_USE_PYBIND=0
export PYTHONDONTWRITEBYTECODE=1
uv pip install --offline --no-deps --no-build-isolation --python "$python" "${editables[@]}" -e "$stage/curobo"
