#!/usr/bin/env python3
"""Run the historical farm driver with the private six-series simulator."""

from importlib.metadata import version
import os
from pathlib import Path
import runpy
import sys

import run_legacy


def defer_make_kong_ik():
    # This task executes joint commands for both Pi0.5 arms and the archived
    # support-arm motion. Build the unchanged planner only if an IK call uses it.
    from env.robot_manager.robot_manager import RobotManager

    initialize = RobotManager._setup_planner
    solve = RobotManager.solve_ik

    def defer(self, robot):
        if robot.robot_type == 'arm':
            deferred = self.__dict__.setdefault('_deferred_probe_planners', {})
            deferred.setdefault(robot.robot_name, robot)

    def solve_on_first_use(self, target_pose, env_idx, robot, trans='world'):
        deferred = self.__dict__.get('_deferred_probe_planners', {})
        name = robot.robot_name
        if name not in self.ik_solver and name in deferred:
            print(f'Initializing historical IK on first use for {name}', flush=True)
            initialize(self, deferred.pop(name))
        return solve(self, target_pose, env_idx, robot, trans)

    RobotManager._setup_planner = defer
    RobotManager.solve_ik = solve_on_first_use
    print('Deferred unused eager cuRobo warmup for the make_kong joint-action path.', flush=True)


def configure_farm_renderer(launcher):
    initialize = launcher.__init__

    def init(self, *args, **kwargs):
        initialize(self, *args, **kwargs)
        import atexit
        import carb.settings
        from camera_materials import install_camera_material_overrides

        settings = carb.settings.get_settings()
        settings.set('/rtx/post/aa/op', 4)
        root = Path(os.environ['RD_ROOT'])
        seed = Path(os.environ.get('RD_PROBE_CAMERA_SEED',
                                  '/shared/public/hehexie/Sim/runs/repair-1126/production/http-materials/seed'))
        stand = root / 'Assets/Object/RoboDojo/Geometry/camera_stand/00000/object.usd'
        materials = install_camera_material_overrides(seed, stand)
        atexit.register(materials.close)
        if os.environ.get('RD_PROBE_DEFER_MAHJONG_IK') == '1':
            import json

            episode = json.loads(Path(os.environ['RD_PROBE_EPISODE']).read_bytes())
            if episode['task'] != 'make_kong':
                raise ValueError('The lazy planner wrapper requires a make_kong probe')
            defer_make_kong_ik()
        print('Farm renderer uses DLAA and verified original camera-stand materials.', flush=True)

    launcher.__init__ = init
    return launcher


if __name__ == '__main__':
    root = Path(os.environ['RAW_SIM_ROOT']).resolve(strict=True)
    repo = Path(os.environ['RD_ROOT']).resolve(strict=True)
    third_party = root / 'projects/robodojo-x1pro/third_party'
    farm = Path(__file__).resolve().parents[1] / 'alignment/run_aligned_farm.py'
    if version('isaacsim').startswith('5.1.'):
        from isaaclab.app import AppLauncher

        configure_farm_renderer(AppLauncher)
        sys.path.insert(0, str(farm.parent))
        runpy.run_path(str(farm), run_name='__main__')
        sys.exit(0)
    sys.argv[1:] = ['--lab', str(third_party / 'IsaacLab'), '--curobo', str(third_party / 'curobo'),
                    '--repo', str(repo), '--entry', str(farm), '--', *sys.argv[1:]]
    legacy_launcher = run_legacy.patch_legacy_launcher
    run_legacy.patch_legacy_launcher = lambda experience: configure_farm_renderer(legacy_launcher(experience))
    run_legacy.main()
