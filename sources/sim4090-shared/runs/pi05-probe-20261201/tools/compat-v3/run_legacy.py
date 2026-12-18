#!/usr/bin/env python3
"""Run a read-only checkout's legacy Isaac Lab Python on the Isaac Sim 6.2 Kit app."""

import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import runpy
import sys
import traceback
from types import ModuleType


RENDER_ARGS = (
    "--/app/updateOrder/checkForHydraRenderComplete=1000",
    "--/app/renderer/waitIdle=true",
    "--/app/hydraEngine/waitIdle=true",
    "--/omni/replicator/asyncRendering=false",
)
RENDER_EXTENSIONS = ("omni.replicator.core", "omni.syntheticdata")
LEGACY_EXTENSIONS = RENDER_EXTENSIONS + (
    "isaacsim.core.api",
    "isaacsim.core.cloner",
    "isaacsim.core.prims",
    "isaacsim.core.simulation_manager",
    "isaacsim.core.utils",
    "isaacsim.core.version",
    "isaacsim.replicator.behavior",
    "isaacsim.sensors.camera",
    "isaacsim.storage.native",
    "isaacsim.util.debug_draw",
    "omni.kit.primitive.mesh",
    "omni.kit.viewport.window",
    "omni.physx.bundle",
    "omni.physx.tensors",
    "semantics.schema.property",
)


def kit_args(extensions):
    return [arg for ext in extensions for arg in ("--enable", ext)] + list(RENDER_ARGS)


def use_legacy_sources(lab, curobo):
    source = lab.resolve(strict=True) / "source"
    packages = ["isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_contrib", "isaaclab_mimic", "isaaclab_rl"]
    paths = [source / package for package in packages]
    for path, package in zip(paths, packages, strict=True):
        if not (path / package / "__init__.py").is_file():
            raise FileNotFoundError(f"Missing vendored package {package} in {path}")
    if curobo is not None:
        curobo = curobo.resolve(strict=True)
        if not (curobo / "curobo" / "batch_motion_planner.py").is_file():
            raise FileNotFoundError(f"Missing pinned cuRobo source in {curobo}")
        paths.append(curobo)
    sys.path[:0] = [str(path) for path in paths]
    import isaaclab

    if Path(isaaclab.__file__).resolve().parent != paths[0] / "isaaclab":
        raise RuntimeError(f"Expected vendored Isaac Lab, imported {isaaclab.__file__}")
    print(f"Isaac Lab {isaaclab.__version__} from {isaaclab.__file__}", flush=True)


def alias_legacy_physics_tensors():
    # Kit 110.4 flattened the tensor API; Isaac Lab 0.54.3 imports impl.api.
    # Install the old spelling only after Kit has enabled the real extension.
    import omni.physics.tensors as tensors

    path = "omni.physics.tensors.impl"
    if path in sys.modules or find_spec(path) is not None:
        return
    from omni.physics.tensors import api

    # The old deformable modules also evaluate these annotations at import.
    soft_body_annotations = {
        "SoftBodyView": "DeformableBodyView",
        "SoftBodyMaterialView": "DeformableMaterialView",
    }

    def legacy_attribute(name):
        return getattr(api, soft_body_annotations.get(name, name))

    legacy_api = ModuleType(f"{path}.api")
    legacy_api.__getattr__ = legacy_attribute
    impl = ModuleType(path)
    impl.__path__ = []
    impl.api = legacy_api
    sys.modules[path] = impl
    sys.modules[legacy_api.__name__] = legacy_api
    tensors.impl = impl
    print("Using Sim tensor API at the legacy Isaac Lab import path", flush=True)


def restore_legacy_physx_acquisition():
    import omni.physx as physx

    if not hasattr(physx, "acquire_physx_interface"):
        # Kit 110.4 stopped re-exporting the native acquisition function.
        # Its public getter still calls this same native binding.
        from omni.physx.bindings._physx import acquire_physx_interface

        physx.acquire_physx_interface = acquire_physx_interface
        print("Restored legacy PhysX acquisition export from the native binding", flush=True)


def restore_legacy_mdl_helper():
    from isaacsim.replicator.behavior.utils import scene_utils

    if hasattr(scene_utils, "create_mdl_material"):
        return
    import omni.kit.commands
    import omni.usd
    from pxr import Sdf, UsdShade

    def create_mdl_material(mtl_url: str, mtl_name: str, mtl_path: str) -> UsdShade.Material:
        # Preserve the Isaac Sim 5.1 command and the authored shader inputs.
        omni.kit.commands.execute("CreateMdlMaterialPrim", mtl_url=mtl_url, mtl_name=mtl_name, mtl_path=mtl_path)
        stage = omni.usd.get_context().get_stage()
        mtl_prim = stage.GetPrimAtPath(mtl_path)
        shader = UsdShade.Shader(omni.usd.get_shader_from_material(mtl_prim, get_prim=True))
        shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
        shader.CreateInput("project_uvw", Sdf.ValueTypeNames.Bool)
        shader.CreateInput("texture_scale", Sdf.ValueTypeNames.Float2)
        shader.CreateInput("texture_rotate", Sdf.ValueTypeNames.Float)
        return UsdShade.Material(mtl_prim)

    scene_utils.create_mdl_material = create_mdl_material
    print("Restored legacy MDL material helper", flush=True)


def patch_legacy_launcher(experience):
    # Only the entry point owns the simulation lifecycle. Override the old
    # Lab experience before it initializes Kit, including for dict callers.
    from isaaclab.app import AppLauncher

    original_init = AppLauncher.__init__

    def launch(self, launcher_args=None, **kwargs):
        if isinstance(launcher_args, argparse.Namespace):
            launcher_args = vars(launcher_args)
        config = dict(launcher_args or {})
        duplicates = config.keys() & kwargs.keys()
        if duplicates:
            raise ValueError(f"Duplicate AppLauncher settings {sorted(duplicates)}")
        config.update(kwargs)
        config["experience"] = experience
        supplied = (config.get("kit_args") or "").strip()
        config["kit_args"] = " ".join([supplied, *kit_args(LEGACY_EXTENSIONS)]).strip()
        if str(config.get("device", "cuda:0")).startswith("cuda") and "active_gpu" not in config:
            # Legacy AppLauncher sets active_gpu to the CUDA ordinal. Kit 6.2
            # treats it as a physical ordinal. Override its resolved launch
            # config before startup so Slurm's CUDA mask is honored.
            original_create_app = self._create_app

            def create_app():
                app_config = self._sim_app_config
                visible_ordinal = app_config.pop("active_gpu", 0)
                app_config["active_cuda_gpus"] = [visible_ordinal]
                app_config["multi_gpu"] = False
                original_create_app()

            self._create_app = create_app
        original_init(self, config)
        alias_legacy_physics_tensors()
        restore_legacy_physx_acquisition()
        restore_legacy_mdl_helper()

    AppLauncher.__init__ = launch
    return AppLauncher


def run_smoke(app, check, *args):
    try:
        check(app, *args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        app.close(wait_for_replicator=False, exit_code=1)
        raise
    app.close(wait_for_replicator=False)


def check_rgb(app, mode="renderer"):
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    from pxr import Gf, UsdGeom, UsdLux

    stage = app.context.get_stage()
    cube = UsdGeom.Cube.Define(stage, "/World/SmokeCube")
    cube.CreateSizeAttr(1.0)
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.8, 0.15, 0.05)])
    UsdLux.DomeLight.Define(stage, "/World/SmokeLight").CreateIntensityAttr(1000)
    camera_path = "/World/SmokeCamera"
    camera = UsdGeom.Camera.Define(stage, camera_path)
    camera.AddTranslateOp().Set(Gf.Vec3d(0, 0, 4))
    resolution = (64, 48)
    print(f"Creating one {mode} RGB render product", flush=True)
    if mode == "renderer-experimental":
        from isaacsim.sensors.experimental.rtx import TiledCameraSensor

        sensor = TiledCameraSensor(camera_path, resolution=resolution[::-1], annotators=["rgb"])

        def read_frame():
            frame, _ = sensor.get_data("rgb")
            return frame
    else:
        if mode == "renderer-cpu":
            product = rep.create.render_product(camera_path, resolution=resolution)
            device = "cpu"
        else:
            product = rep.create.render_product_tiled(cameras=[camera_path], tile_resolution=resolution)
            device = "cuda"
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device=device, do_array_copy=False)
        rgb.attach([product.path])

        def read_frame():
            return rgb.get_data(device=device)

    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    timeline.commit()
    expected_sizes = {resolution[0] * resolution[1] * channels for channels in (3, 4)}
    rep.orchestrator.set_capture_on_play(False)
    for tick in range(1, 13):
        app.update()
        rep.orchestrator.step(rt_subframes=4, pause_timeline=False, wait_for_render=True)
        frame = read_frame()
        if isinstance(frame, dict):
            frame = frame.get("data")
        if frame is None:
            shape = None
            continue
        if hasattr(frame, "detach"):
            frame = frame.detach().cpu()
        if hasattr(frame, "numpy"):
            frame = frame.numpy()
        frame = np.asarray(frame)
        shape = frame.shape
        if frame.size in expected_sizes:
            frame = frame.reshape(resolution[1], resolution[0], -1)
            if np.max(np.ptp(frame[..., :3].reshape(-1, 3), axis=0)) >= 2:
                print(f"PASS {mode} RGB {frame.shape} {frame.dtype} at tick {tick}", flush=True)
                return
    raise RuntimeError(f"No nonuniform {mode} RGB frame after 12 ticks, last shape {shape}")


def check_legacy(app, device, repo):
    from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext
    from isaacsim.core.prims import SingleArticulation, SingleClothPrim, SingleRigidPrim, XFormPrim
    from isaacsim.sensors.camera import Camera

    print("PASS Isaac Lab and legacy Sim imports", flush=True)
    sim = SimulationContext(SimulationCfg(device=device, dt=1 / 60, physx=PhysxCfg()))
    sim.reset()
    sim.step(render=False)
    print("PASS legacy Isaac Lab PhysX step", flush=True)
    check_rgb(app)
    if repo is not None:
        from env.environment.task_env import TaskEnv

        print(f"PASS {TaskEnv.__module__} import", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", type=Path, help="Legacy Isaac Lab checkout root")
    parser.add_argument("--curobo", type=Path, help="Optional pinned cuRobo checkout root")
    parser.add_argument("--repo", type=Path, help="RoboDojo root to use as the working directory")
    parser.add_argument("--experience", default="isaacsim.exp.base.python.kit")
    parser.add_argument("--device", default="cuda:0", help="Simulation device for legacy smoke")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", choices=("renderer", "renderer-cpu", "renderer-experimental", "legacy"))
    mode.add_argument("--entry", type=Path, help="Existing rollout entry point")
    parser.add_argument("entry_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    entry = args.entry.resolve(strict=True) if args.entry is not None else None
    lab = args.lab.resolve(strict=True) if args.lab is not None else None
    curobo = args.curobo.resolve(strict=True) if args.curobo is not None else None
    repo = args.repo.resolve(strict=True) if args.repo is not None else None
    sys.dont_write_bytecode = True
    if repo is not None:
        os.chdir(repo)
        sys.path.insert(0, str(repo))
    if args.smoke and args.smoke.startswith("renderer"):
        from isaacsim.simulation_app import SimulationApp

        extensions = RENDER_EXTENSIONS
        if args.smoke == "renderer-experimental":
            extensions += ("isaacsim.sensors.experimental.rtx",)
        app = SimulationApp({
            "headless": True,
            "active_cuda_gpus": [0],
            "multi_gpu": False,
            "extra_args": kit_args(extensions),
        })
        run_smoke(app, check_rgb, args.smoke)
        return
    if lab is None:
        parser.error("--lab is required for legacy smoke and rollout entry")
    use_legacy_sources(lab, curobo)
    launcher = patch_legacy_launcher(args.experience)
    if entry is not None:
        forwarded = args.entry_args[1:] if args.entry_args[:1] == ["--"] else args.entry_args
        wrapper = Path(__file__).resolve()
        experience = Path(args.experience)
        if experience.is_absolute() or (repo is not None and (repo / experience).is_file()):
            experience = experience.resolve(strict=True)
        wrapper_options = [str(wrapper), "--lab", str(lab), "--experience", str(experience)]
        if repo is not None:
            wrapper_options.extend(("--repo", str(repo)))
        if curobo is not None:
            wrapper_options.extend(("--curobo", str(curobo)))
        wrapper_options.extend(("--entry", str(entry), "--"))
        original_execv = os.execv

        def execv(path, argv):
            # RoboDojo may exec its own entry on a recoverable PhysX failure.
            if str(path) == sys.executable and len(argv) > 1 and str(argv[1]) == str(entry):
                argv = [argv[0], "-B", "-u", *wrapper_options, *argv[2:]]
            original_execv(path, argv)

        sys.argv[1:] = forwarded
        sys.path.append(str(entry.parent))
        os.execv = execv
        try:
            runpy.run_path(str(entry), run_name="__main__")
        finally:
            os.execv = original_execv
        return
    app = launcher(headless=True, enable_cameras=True, device=args.device).app
    run_smoke(app, check_legacy, args.device, repo)


if __name__ == "__main__":
    main()
