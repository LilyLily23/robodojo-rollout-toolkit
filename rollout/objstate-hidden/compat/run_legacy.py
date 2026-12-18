#!/usr/bin/env python3
"""Run a read-only checkout's legacy Isaac Lab Python on the Isaac Sim 6.2 Kit app."""

import argparse
from functools import wraps
from importlib.util import find_spec
from inspect import signature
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


def restore_neutral_particle_material_keywords():
    from omni.physx.scripts import particleUtils

    original = particleUtils.add_pbd_particle_material
    parameters = signature(original).parameters
    removed = tuple(name for name in ("drag", "lift") if name not in parameters)
    if not removed or getattr(original, "_robodojo_legacy_keywords", False):
        return

    @wraps(original)
    def add_pbd_particle_material(*args, **kwargs):
        for name in removed:
            value = kwargs.pop(name, None)
            if value is not None:
                raise ValueError(f"Isaac Sim no longer supports explicit PBD particle material {name}={value!r}")
        return original(*args, **kwargs)

    # RoboDojo always passes both kwargs. The old helper authored neither
    # property for None, which is the value in the pinned liquid assets.
    add_pbd_particle_material._robodojo_legacy_keywords = True
    particleUtils.add_pbd_particle_material = add_pbd_particle_material
    print("Accepted unset legacy PBD particle material keywords", flush=True)


def restore_legacy_physics_material_binding():
    from pxr import PhysxSchema, UsdPhysics, UsdShade

    if hasattr(PhysxSchema, "PhysxDeformableBodyAPI"):
        return
    from isaaclab.sim.utils import prims

    original = prims.bind_physics_material
    if getattr(original, "_robodojo_modern_deformable_schema", False):
        return

    @prims.apply_nested
    def bind_physics_material(prim_path, material_path, stage=None, stronger_than_descendants=True):
        if stage is None:
            stage = prims.get_current_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise ValueError(f"Target prim '{prim_path}' does not exist.")
        material_prim = stage.GetPrimAtPath(material_path)
        if not material_prim.IsValid():
            raise ValueError(f"Physics material '{material_path}' does not exist.")
        applied = prim.GetPrimTypeInfo().GetAppliedAPISchemas()
        deformable = {"OmniPhysicsDeformableBodyAPI", "PhysicsDeformableBodyAPI", "PhysicsCurvesDeformableSimAPI"}
        if not (prim.HasAPI(PhysxSchema.PhysxSceneAPI) or prim.HasAPI(UsdPhysics.CollisionAPI)
                or prim.IsA(PhysxSchema.PhysxParticleSystem) or deformable.intersection(applied)):
            return False
        binding = UsdShade.MaterialBindingAPI
        api = binding(prim) if prim.HasAPI(binding) else binding.Apply(prim)
        strength = (UsdShade.Tokens.strongerThanDescendants if stronger_than_descendants
                    else UsdShade.Tokens.weakerThanDescendants)
        api.Bind(UsdShade.Material(material_prim), bindingStrength=strength, materialPurpose="physics")
        return True

    bind_physics_material._robodojo_modern_deformable_schema = True
    # Already-imported Isaac Lab callers hold a reference to the decorated old
    # function. Update only that exact reference, including simulation_context.
    for name, module in tuple(sys.modules.items()):
        if name.startswith("isaaclab.") and getattr(module, "bind_physics_material", None) is original:
            module.bind_physics_material = bind_physics_material
    print("Using supported PhysX schemas for legacy Isaac Lab material binding", flush=True)


def restore_legacy_fluid_grid_precision():
    from types import FunctionType

    import numpy as np
    from env.scene_manager.objects import fluid

    original = fluid.generate_particles_in_convex_mesh
    if int(np.__version__.split(".", 1)[0]) < 2 or getattr(original, "_robodojo_fluid_grid_precision", False):
        return

    class LegacyGridNumpy:
        def __getattr__(self, name):
            return getattr(np, name)

        def min(self, vertices, axis):
            return np.min(vertices, axis=axis).astype(np.float64, copy=False)

        def max(self, vertices, axis):
            return np.max(vertices, axis=axis).astype(np.float64, copy=False)

    # NumPy 1 promoted float32 bounds to float64 in the grid arithmetic.
    # Keep that precision only in the legacy fluid generator. Its original
    # Delaunay input, samples, containment check and velocity logic are reused.
    bindings = dict(original.__globals__, np=LegacyGridNumpy())
    generate = FunctionType(original.__code__, bindings, original.__name__, original.__defaults__, original.__closure__)
    generate = wraps(original)(generate)
    generate._robodojo_fluid_grid_precision = True
    fluid.generate_particles_in_convex_mesh = generate


def repair_legacy_bottle_collider_ownership():
    from pxr import UsdPhysics
    from env.scene_manager.objects.rigid import RigidObject

    original = RigidObject._setup_physics
    if getattr(original, "_robodojo_bottle_collider_ownership", False):
        return
    asset = ("Rigid", "wuliangye", "00000", "object.usdz")

    @wraps(original)
    def setup_physics(self):
        asset_path = getattr(self, "usd_path", None)
        if asset_path and Path(asset_path).parts[-len(asset):] == asset:
            stage = self.prim.GetStage()
            body_path = self.prim.GetPath()
            body = stage.GetPrimAtPath(body_path.AppendPath("World/Aligned/mesh"))
            if body.IsValid() and body.HasAPI(UsdPhysics.RigidBodyAPI):
                collider = stage.GetPrimAtPath(body.GetPath().AppendChild("mesh"))
                if not (self.prim.HasAPI(UsdPhysics.RigidBodyAPI) and collider.IsValid()
                        and collider.HasAPI(UsdPhysics.CollisionAPI)
                        and collider.GetAttribute("physics:collisionEnabled").Get()
                        and collider.GetAttribute("physics:approximation").Get() == "convexDecomposition"):
                    raise RuntimeError(f"Unexpected body or collider layout on the legacy bottle at {body_path}")
                # The referenced USD has a dynamic body beneath RoboDojo's new
                # body. Unapply its API in the simulation stage so the existing
                # convex-decomposed mesh belongs to the wrapper body.
                if not body.RemoveAPI(UsdPhysics.RigidBodyAPI) or body.HasAPI(UsdPhysics.RigidBodyAPI):
                    raise RuntimeError(f"Could not transfer the legacy bottle collider to {body_path}")
                print(f"Assigned the original legacy bottle collider to {body_path}", flush=True)
        return original(self)

    setup_physics._robodojo_bottle_collider_ownership = True
    RigidObject._setup_physics = setup_physics


def install_layout_stability_diagnostic():
    if os.environ.get("RD_LEGACY_STABILITY_DIAGNOSTIC") != "1":
        return
    from env.scene_manager.layout_manager import LayoutManager

    original = LayoutManager.check_layout_stability
    if getattr(original, "_robodojo_stability_diagnostic", False):
        return

    def report(frame, event, result):
        if event == "return" and result is False:
            outer = frame.f_back.f_locals
            check = frame.f_locals
            print(f"Layout stability rejection at {frame.f_code.co_filename}:{frame.f_lineno}, "
                  f"step={outer.get('step')} env={outer.get('env_idx')} actor={outer.get('actor')!r}, "
                  f"previous_position={check.get('prev_pos')} current_position={check.get('cur_pos')} "
                  f"previous_rotation={check.get('prev_rot')} current_rotation={check.get('cur_rot')} "
                  f"max_angle={check.get('angle')} max_position_delta={check.get('eps')}", flush=True)
        return report

    def trace(frame, event, arg):
        if (event == "call" and frame.f_code.co_name == "is_stable" and frame.f_back is not None
                and frame.f_back.f_code is original.__code__):
            frame.f_trace_lines = False
            return report
        return None

    @wraps(original)
    def check_with_diagnostic(*args, **kwargs):
        previous = sys.gettrace()
        if previous is not None:
            raise RuntimeError("Layout stability diagnostics require an unused Python trace hook")
        sys.settrace(trace)
        try:
            return original(*args, **kwargs)
        finally:
            sys.settrace(previous)

    check_with_diagnostic._robodojo_stability_diagnostic = True
    LayoutManager.check_layout_stability = check_with_diagnostic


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
        restore_neutral_particle_material_keywords()
        restore_legacy_physics_material_binding()
        repair_legacy_bottle_collider_ownership()
        restore_legacy_fluid_grid_precision()
        install_layout_stability_diagnostic()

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
