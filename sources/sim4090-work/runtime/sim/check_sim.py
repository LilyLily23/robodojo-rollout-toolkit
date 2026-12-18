"""Start an Isaac Lab scene on a single GPU and inspect the arm4 robot USD."""

import argparse
import os
import sys
import traceback
from threading import Timer
from pathlib import Path

from isaaclab.app import AppLauncher


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--physics-only", action="store_true")
render = not parser.parse_args().physics_only

launcher = AppLauncher(
    headless=True,
    enable_cameras=render,
    experience="" if render else "isaaclab.python.headless.kit",
    device="cuda:0",
    multi_gpu=False,
    fast_shutdown=True,
    kit_args=os.environ["SIM_KIT_ARGS"],
)
app = launcher.app
sim = None
exit_code = 1
try:
    import carb.settings
    import omni.usd
    from pxr import Usd, UsdPhysics
    import torch
    import warp as wp

    import isaaclab.sim as sim_utils
    from isaaclab.assets import RigidObject, RigidObjectCfg
    from curobo.kinematics import Kinematics, KinematicsCfg
    from curobo.types import JointState

    assert torch.cuda.device_count() == 1, torch.cuda.device_count()
    tensor = torch.arange(5, device="cuda:0")
    assert (tensor ** 2).sum().item() == 30
    print(f"TORCH_CUDA_OK version={torch.__version__} gpu={torch.cuda.get_device_name(0)} sum=30")

    wp.init()
    warp_value = wp.clone(wp.array([2.0, 3.0], dtype=wp.float32, device="cuda:0"))
    assert warp_value.numpy().tolist() == [2.0, 3.0]
    print(f"WARP_CUDA_OK version={wp.__version__} device={wp.get_device('cuda:0')}")

    settings = carb.settings.get_settings()
    renderer = settings.get("/renderer/activeGpu")
    expected = int(os.environ["SIM_KIT_ARGS"].split("--/renderer/activeGpu=", 1)[1].split()[0])
    assert renderer == expected, (renderer, expected)
    assert not settings.get("/renderer/multiGpu/enabled")
    print(f"ISAAC_STARTED renderer={renderer} physics={settings.get('/physics/cudaDevice')}")

    robot_path = Path(os.environ["RD_ROOT"]) / "Assets/Robots/x5/ARX.usd"
    print(f"ARM4_USD_OPEN file={robot_path}")
    robot_stage = Usd.Stage.Open(str(robot_path))
    robot_prim = robot_stage.GetDefaultPrim()
    joints = [str(prim.GetPath()) for prim in robot_stage.Traverse() if prim.IsA(UsdPhysics.Joint)]
    errors = [error for prim in robot_stage.Traverse() for error in prim.GetPrimIndex().localErrors]
    assert not errors, errors
    assert robot_prim and joints, (robot_path, robot_prim, joints)
    print(f"ARM4_USD_OK file={robot_path.resolve()} root={robot_prim.GetPath()} physics_joints={len(joints)}")

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1 / 60, device="cuda:0"))
    light = sim_utils.DistantLightCfg(intensity=3000.0)
    light.func("/World/Light", light)
    cube = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Cube",
            spawn=sim_utils.CuboidCfg(
                size=(0.15, 0.15, 0.15),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.2),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.2, 0.1)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.8)),
        )
    )
    if render:
        sim.set_camera_view(eye=(1.5, 1.5, 1.0), target=(0.0, 0.0, 0.35))
    sim.reset()
    cube.update(0.0)
    before = cube.data.root_pos_w[0, 2].item()
    for _ in range(8):
        sim.step(render=render)
        cube.update(sim.get_physics_dt())
    after = cube.data.root_pos_w[0, 2].item()
    assert 0.1 < after < before, (before, after)
    assert cube.data.root_pos_w.is_cuda
    assert omni.usd.get_context().get_stage().GetPrimAtPath("/World/Cube").IsValid()
    print(f"ISAAC_PHYSX_OK steps=8 device={sim.device} z_before={before:.6f} z_after={after:.6f}")

    kin = Kinematics(KinematicsCfg.from_robot_yaml_file("franka.yml"))
    state = kin.compute_kinematics(
        JointState.from_position(torch.zeros((1, kin.get_dof()), device="cuda:0"), joint_names=kin.joint_names)
    )
    end_effector = state.tool_poses.get_link_pose(kin.tool_frames[0]).position
    assert end_effector.is_cuda and end_effector.shape[-1] == 3 and torch.isfinite(end_effector).all().item()
    print(f"CUROBO_CUDA_OK dof={kin.get_dof()} ee={end_effector.tolist()}")
except Exception:
    traceback.print_exc()
    print("SIM_SMOKE_FAIL", file=sys.stderr, flush=True)
else:
    exit_code = 0
    print("SIM_SMOKE_PASS", flush=True)
finally:
    # Kit's stage close can block on a headless job. Keep this bounded once all
    # test assertions and logs have completed, as the X1 Pro preview does.
    def finish_after_cleanup_timeout():
        print("SIM_CLEANUP_TIMEOUT seconds=12", file=sys.stderr, flush=True)
        os._exit(exit_code)

    cleanup = Timer(12, finish_after_cleanup_timeout)
    cleanup.daemon = True
    cleanup.start()
    if sim is not None:
        sim.stop()
    app.close(wait_for_replicator=False)
    cleanup.cancel()
sys.exit(exit_code)
