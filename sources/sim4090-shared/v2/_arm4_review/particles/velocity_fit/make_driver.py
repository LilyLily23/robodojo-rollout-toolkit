from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()
i = source.index('            print(f"[tko] restore mode:')
body = '''            from particle_probe import run as run_particle_probe

            def restore_for_probe(row):
                report, _ = _restore_scene_to_step(
                    env, ALL_ROBOTS, _cell_obj, int(_objdata["step_idx"][row]),
                    args.restore_settle, data=_objdata,
                )
                return report

            return run_particle_probe(
                env, ALL_ROBOTS, _objdata, prefix_acts, out_dir, _anchor,
                switch_step, restore_for_probe,
            )
'''
source = source[:i] + body + source[i:]
dest = Path(sys.argv[2])
compile(source, str(dest), "exec")
dest.write_text(source)
