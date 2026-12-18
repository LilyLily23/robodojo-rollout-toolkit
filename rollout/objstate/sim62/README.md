# RoboDojo on Isaac Sim 6.2

`run_legacy.py` selects the vendored Isaac Lab Python sources in a process that uses the Isaac Sim 6.2 experience and deprecated compatibility extensions. It preserves the existing Torch and WXYZ conventions used by RoboDojo and cuRobo. Run with the private Python 3.12 environment and an allocated GPU, from a staged copy of this directory.

```bash
base="$HOME/Projects/Sim"
py="$base/.venv-raw-20261201-sim62/bin/python"
lab="$base/projects/robodojo-x1pro/third_party/IsaacLab"
repo="$base/projects/RoboDojo"

"$py" -B -u run_legacy.py --smoke renderer
"$py" -B -u run_legacy.py --lab "$lab" --smoke legacy
"$py" -B -u run_legacy.py --lab "$lab" --repo "$repo" --smoke legacy

# Use the existing autonomous rollout command's Python entry and arguments.
"$py" -B -u run_legacy.py --lab "$lab" --repo "$repo" \
  --entry /absolute/path/to/the/rollout_entry.py -- --headless <rollout-args>
```

The first command plays the timeline and waits up to 12 synchronized Kit ticks for a nonuniform synthetic RGB frame from Replicator's tiled CUDA path. `--smoke renderer-cpu` tests an ordinary CPU RGB render product. `--smoke renderer-experimental` tests the modern `TiledCameraSensor` on the same scene. The second command checks legacy imports, a PhysX step, and the tiled CUDA path after the legacy launcher initializes. The third also imports RoboDojo's `TaskEnv`, which requires RoboDojo dependencies and the pinned cuRobo package. Pass `--curobo /path/to/curobo` to use a source checkout explicitly. The production entry retains its own configuration, action loop, and artifact writer. For a first task smoke use one environment and one seed, and check the first camera observation, one action, one reset, and the emitted rollout files.

The vendored Lab experience requires `isaacsim.asset.browser`, which Sim 6 removed, and pins URDF importer 2.4.31. This wrapper selects the installed `isaacsim.exp.base.python.kit` and enables the legacy core, camera, PhysX and Replicator extensions. For a different installed experience use `--experience` before `--entry`. The launcher maps the renderer to the CUDA-visible ordinal for Slurm jobs. The checks print failures before Kit shuts down.

If legacy Lab fails after Kit has started, use the traceback to isolate the first API or dependency break. `isaaclab_tasks` imports its registered task packages eagerly, so a failure from an unrelated environment can arise while RoboDojo imports `parse_env_cfg`. An isolated alternative is loading the vendored `parse_cfg.py` without the eager task-package initializer, since RoboDojo registers `IsaacRLEnv-V0` itself. Any replacement of the legacy camera path needs to preserve capture shape, color order, and frame alignment at the observation boundary.

[NVIDIA Isaac Sim 6.2 legacy prim API](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/deprecated/isaacsim.core.prims/docs/index.html) · [NVIDIA Isaac Sim 6.2 legacy camera API](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/deprecated/isaacsim.sensors.camera/docs/index.html) · [NVIDIA Isaac Sim 6.2 launcher API](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/extensions/isaacsim.simulation_app/docs/index.html)
