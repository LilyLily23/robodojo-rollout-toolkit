#!/usr/bin/env python3
"""Run the historical farm driver with the private six-series simulator."""

import os
from pathlib import Path
import sys

import run_legacy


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
        seed = Path('/shared/public/hehexie/Sim/runs/repair-1126/production/http-materials/seed')
        stand = root / 'Assets/Object/RoboDojo/Geometry/camera_stand/00000/object.usd'
        materials = install_camera_material_overrides(seed, stand)
        atexit.register(materials.close)
        print('Farm renderer uses DLAA and verified original camera-stand materials.', flush=True)

    launcher.__init__ = init
    return launcher


if __name__ == '__main__':
    root = Path(os.environ['RAW_SIM_ROOT']).resolve(strict=True)
    repo = Path(os.environ['RD_ROOT']).resolve(strict=True)
    third_party = root / 'projects/robodojo-x1pro/third_party'
    farm = '/shared/public/hehexie/Sim/v2/farm_r1124/ops/farm_rollout_r1124.py'
    sys.argv[1:] = ['--lab', str(third_party / 'IsaacLab'), '--curobo', str(third_party / 'curobo'),
                    '--repo', str(repo), '--entry', farm, '--', *sys.argv[1:]]
    legacy_launcher = run_legacy.patch_legacy_launcher
    run_legacy.patch_legacy_launcher = lambda experience: configure_farm_renderer(legacy_launcher(experience))
    run_legacy.main()
