#!/usr/bin/env python3
"""Add a cloth branch to validate_capture() in takeover_wallx/scripts/objstate.py.

Why: `velocity.ok` is computed only from fluid objects (+the +1 m/s probe) and
`isosurface.ok` only from the fluid Isosurface mesh.  A fold_clothes snapshot has
garments and no fluid, so both are vacuously False and every fold capture was
reported `capture_invalid`, although the cloth evidence is complete:
`checks.velocity.garment[key].write == "cloth_view:ok"` and a one-substep
displacement of 0.036-1.04 mm.

The branch is additive and only taken when the snapshot has garments and no
fluid (`cloth_only_no_isosurface`), so pour cells keep byte-identical numbers.

Usage: patch_validate_capture.py <src> <dst>
"""
import ast
import hashlib
import sys

OLD_MD5 = "ced7dd6831957380b0c75a363e9b54b9"

OLD_BLOCK = '''    iso["ok"] = bool(wb) and all(v.get("exact") for v in wb) and any(
        iso["changed_after_one_substep"].values())
    vel_rep["ok"] = bool(
        (any(isinstance(v, dict) and v.get("ratio") for v in vel_rep["objects"].values())
         or vel_rep.get("probe_velocity_1ms", {}).get("dx_mm")))
    rep["isosurface"] = iso
    rep["velocity"] = vel_rep
'''

NEW_BLOCK = '''    iso["ok"] = bool(wb) and all(v.get("exact") for v in wb) and any(
        iso["changed_after_one_substep"].values())
    vel_rep["ok"] = bool(
        (any(isinstance(v, dict) and v.get("ratio") for v in vel_rep["objects"].values())
         or vel_rep.get("probe_velocity_1ms", {}).get("dx_mm")))
    # ---- cloth branch (fold_clothes) ---------------------------------------
    # The two instruments above are fluid-only: `velocity.ok` looks at fluid
    # objects plus the +1 m/s probe, `isosurface.ok` at the fluid Isosurface
    # mesh.  A fold snapshot has garments and no fluid, so both were vacuously
    # False and every fold capture was reported capture_invalid even though the
    # cloth evidence is complete.  Cloth evidence = the GPU cloth view accepted
    # the recorded velocities (`cloth_view:ok`, i.e. write returned :ok) AND one
    # 4 ms substep moved the cloth points by a plausible amount (measured
    # 0.036-1.04 mm).  Additive and only taken for garment-only snapshots, so
    # pour cells return exactly the numbers they did before.
    if data.get("garment_names") and not data.get("fluid_names"):
        cloth = {"mode": "cloth_only_no_isosurface", "objects": {},
                 "plausible_range_mm": [CLOTH_DISP_MIN_MM, CLOTH_DISP_MAX_MM],
                 "note": ("cloth has no Isosurface mesh on this backend; the fluid-only "
                          "velocity/isosurface gates are replaced by the GPU cloth-view "
                          "write plus the measured one-substep displacement")}
        _cloth_ok = True
        for _ck, _ce in vel_rep["garment"].items():
            _rms = _ce.get("rms_disp_mm_1substep")
            _w = _ce.get("write") or ""
            _good = bool(_ce.get("velocity_recorded")) and _w.endswith(":ok") and isinstance(
                _rms, float) and CLOTH_DISP_MIN_MM < _rms <= CLOTH_DISP_MAX_MM
            cloth["objects"][_ck] = {"velocity_write": _w, "velocity_consumed": _good,
                                     "rms_disp_mm_1substep": _rms,
                                     "scale_dx_vs_vx_dt": _ce.get("scale_dx_vs_vx_dt")}
            _cloth_ok = _cloth_ok and _good
        cloth["ok"] = bool(cloth["objects"]) and _cloth_ok
        if cloth["ok"]:
            vel_rep["fluid_instruments_ok"] = vel_rep["ok"]
            vel_rep["ok"] = True
            iso["fluid_instruments_ok"] = iso["ok"]
            iso["ok"] = True
            iso["mode"] = "cloth_no_isosurface"
        rep["cloth"] = cloth
    rep["isosurface"] = iso
    rep["velocity"] = vel_rep
'''

OLD_CONST_ANCHOR = '''def validate_capture(env, path: str, robots=None, archive=None, next_action=None,'''
NEW_CONST_ANCHOR = '''# Cloth displacement accepted for one 4 ms substep (measured 0.036-1.04 mm on the
# 13 unblocked fold cells).  Lower bound is "moved at all", upper bound is ~5x the
# largest measured value and still far below a control step (40 ms) of motion.
CLOTH_DISP_MIN_MM = 1e-6
CLOTH_DISP_MAX_MM = 5.0


def validate_capture(env, path: str, robots=None, archive=None, next_action=None,'''


def main():
    src, dst = sys.argv[1], sys.argv[2]
    raw = open(src, "rb").read()
    have = hashlib.md5(raw).hexdigest()
    if have != OLD_MD5:
        sys.exit("REFUSE: %s md5=%s, expected %s" % (src, have, OLD_MD5))
    text = raw.decode("utf-8")
    assert text.count(OLD_BLOCK) == 1, "anchor count %d" % text.count(OLD_BLOCK)
    assert text.count(OLD_CONST_ANCHOR) == 1
    out = text.replace(OLD_BLOCK, NEW_BLOCK).replace(OLD_CONST_ANCHOR, NEW_CONST_ANCHOR)
    compile(out, dst, "exec")                       # syntax gate before writing

    # AST gate: only validate_capture() (and the two new module constants) differ.
    a = ast.parse(text)
    b = ast.parse(out)

    def key(n):
        if isinstance(n, ast.Assign):
            return ("Assign", tuple(sorted(t.id for t in n.targets if isinstance(t, ast.Name))))
        return (type(n).__name__, getattr(n, "name", None))

    an = [key(n) for n in a.body]
    bn_all = [key(n) for n in b.body]
    new_keys = [("Assign", ("CLOTH_DISP_MAX_MM",)), ("Assign", ("CLOTH_DISP_MIN_MM",))]
    bn = [k for k in bn_all if k not in new_keys]
    assert an == bn, "top-level node list changed: %s" % (set(bn_all) ^ set(an))
    changed = []
    for na, nb in zip(a.body, [n for n in b.body if key(n) not in new_keys]):
        if ast.dump(na) != ast.dump(nb):
            changed.append(getattr(na, "name", key(na)[0]))
    print("top-level nodes: %d -> %d (+2 constants); changed: %s" % (len(an), len(bn_all), changed))
    assert changed == ["validate_capture"], changed
    with open(dst, "wb") as f:
        f.write(out.encode("utf-8"))
    print("wrote %s  md5=%s" % (dst, hashlib.md5(out.encode()).hexdigest()))


if __name__ == "__main__":
    main()
