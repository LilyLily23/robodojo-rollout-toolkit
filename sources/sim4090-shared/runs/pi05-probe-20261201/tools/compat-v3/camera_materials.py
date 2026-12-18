"""Opt-in local material assets for the replay's original camera stand."""

from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory


_URL_ROOT = "https://omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/"
_STAND_SUFFIX = ("Object", "RoboDojo", "Geometry", "camera_stand", "00000", "object.usd")
_SHADER_ROOT = "/root/base_br/rsd455/RSD455/Looks"
_MODULE_PATHS = {
    "Aluminum_Cast": "Base/Metals/Aluminum_Cast.mdl",
    "Aluminum_Anodized": "Base/Metals/Aluminum_Anodized.mdl",
    "Plastic_ABS": "Base/Plastics/Plastic_ABS.mdl",
}
# The original camera stand modules and their active relative texture dependencies.
_ORIGINALS = {
    "Base/Metals/Aluminum_Cast.mdl": (2006, "78c3edb2398c7a48618ebe011a9a9d09802e56e1af041ea7797b115f934bce53"),
    "Base/Metals/Aluminum_Cast/Aluminum_Cast_BaseColor.png": (
        1154931, "03ab7494d37e1f6551a26894628c5fe03a65b4d85a09ed11337e184852a580b3"
    ),
    "Base/Metals/Aluminum_Cast/Aluminum_Cast_N.png": (
        6557833, "812c0161ea14abc581cb35c47b33dc6005c089f8e82dca6cb4dd4832deb0556c"
    ),
    "Base/Metals/Aluminum_Cast/Aluminum_Cast_ORM.png": (
        4198310, "571eba5a99da444b681609a722a29914490c6dae45d230dac471a45875211a4c"
    ),
    "Base/Metals/Aluminum_Anodized.mdl": (
        1586, "5469bfef01fbd8c4b1784ed90884a29d93eb68ce6f27a8ae61803411ea3fb713"
    ),
    "Base/Metals/Aluminum_Anodized/Aluminum_Anodized_BaseColor.png": (
        16903, "d1d042502d7d94bca13cee10c63ab5b3801fb0a46e26d79169e13f5b9c7b5a31"
    ),
    "Base/Metals/Aluminum_Anodized/Aluminum_Anodized_Normal.png": (
        3321558, "6dc1cb1b23a9abd766188a85ccbad1a2639d0a9a334f284e359c6c5d4438608e"
    ),
    "Base/Metals/Aluminum_Anodized/Aluminum_Anodized_ORM.png": (
        637843, "768f2dbb4f702a9624b912b431efd1a6a8e0ff3e93744cf54f3866ef8f7986e9"
    ),
    "Base/Plastics/Plastic_ABS.mdl": (1522, "996caa235e62010e15fcf8c820ffdf502a3c276fc416d3f95298e325adf44616"),
}


def _verified_materials(seed_dir):
    seed_dir = Path(seed_dir).resolve(strict=True)
    manifest = seed_dir / "verified.json"
    if manifest.is_symlink():
        raise ValueError(f"Unexpected material manifest symlink {manifest}")
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, dict) or len(rows) != len(_ORIGINALS):
        raise ValueError("Expected the nine verified camera stand materials")
    allowed_urls = {_URL_ROOT + relative: relative for relative in _ORIGINALS}
    verified = {}
    for name, row in rows.items():
        if not re.fullmatch(r"[0-9a-f]{64}\.(mdl|png)", name) or not isinstance(row, dict):
            raise ValueError(f"Malformed material manifest entry {name!r}")
        url = row.get("url")
        if not isinstance(url, str) or url not in allowed_urls:
            raise ValueError(f"Unexpected material URL {url!r}")
        relative = allowed_urls[url]
        basename = Path(relative).name
        if relative in verified or row.get("local_name") != basename or not name.endswith(Path(basename).suffix):
            raise ValueError(f"Invalid or repeat material path for {url}")
        size, digest = _ORIGINALS[relative]
        if (row.get("bytes"), row.get("sha256")) != (size, digest):
            raise ValueError(f"Material manifest does not match the verified original for {url}")
        source = seed_dir / name
        if source.is_symlink() or not source.is_file() or source.stat().st_size != size:
            raise ValueError(f"Unexpected material file {source}")
        data = source.read_bytes()
        if len(data) != size or sha256(data).hexdigest() != digest:
            raise ValueError(f"Material bytes do not match the verified original for {url}")
        verified[relative] = data
    return verified


def _stand_attributes(camera_stand_path):
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(camera_stand_path))
    if not layer or layer.defaultPrim != "root":
        raise ValueError(f"Unexpected camera stand layer {camera_stand_path}")
    expected = {
        Sdf.Path(f"{_SHADER_ROOT}/{material}/Shader.info:mdl:sourceAsset"): _URL_ROOT + relative
        for material, relative in _MODULE_PATHS.items()
    }
    allowed = {_URL_ROOT + relative for relative in _ORIGINALS}
    found = {}

    def inspect(path):
        if not path.IsPropertyPath():
            return
        attr = layer.GetAttributeAtPath(path)
        if attr and isinstance(attr.default, Sdf.AssetPath) and attr.default.path in allowed:
            found[path] = attr.default.path

    layer.Traverse(Sdf.Path.absoluteRootPath, inspect)
    if found != expected:
        raise ValueError(f"Unexpected MDL asset opinions in camera stand layer {camera_stand_path}")
    return {path: (url[len(_URL_ROOT):], layer.GetAttributeAtPath(path).variability) for path, url in expected.items()}


class CameraMaterialOverrides:
    """Own a private mirror and author camera-stand shader paths in memory."""

    def __init__(self, seed_dir, camera_stand_path, *, scratch_dir=None):
        self.camera_stand_path = Path(camera_stand_path).resolve(strict=True)
        if self.camera_stand_path.parts[-len(_STAND_SUFFIX):] != _STAND_SUFFIX:
            raise ValueError(f"Unexpected camera stand path {self.camera_stand_path}")
        self._attributes = _stand_attributes(self.camera_stand_path)
        verified = _verified_materials(seed_dir)
        self._directory = TemporaryDirectory(prefix="camera-materials-", dir=scratch_dir)
        self.mirror_root = Path(self._directory.name).resolve() / "Materials" / "2023_1"
        self._uninstall = None
        try:
            for relative, data in verified.items():
                destination = self.mirror_root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("xb") as stream:
                    stream.write(data)
        except Exception:
            self.close()
            raise

    def matches(self, usd_path):
        if not usd_path:
            return False
        path = Path(usd_path)
        return path.parts[-len(_STAND_SUFFIX):] == _STAND_SUFFIX and path.resolve() == self.camera_stand_path

    def author(self, stage, prim_path):
        """Pre-author the three opinions before the normal USD reference is added."""
        from pxr import Sdf

        if stage is None:
            raise RuntimeError("Camera stand material overrides require an active USD stage")
        prim_path = Sdf.Path(prim_path)
        if not prim_path.IsAbsolutePath() or not prim_path.IsPrimPath():
            raise ValueError(f"Invalid camera stand prim path {prim_path}")
        session = stage.GetSessionLayer()
        opinions = []
        for authored_path, (relative, variability) in self._attributes.items():
            path = authored_path.ReplacePrefix(Sdf.Path("/root"), prim_path)
            value = Sdf.AssetPath(str(self.mirror_root / relative))
            existing = session.GetAttributeAtPath(path)
            if existing is None:
                opinions.append((path, value, variability))
            elif existing.typeName != Sdf.ValueTypeNames.Asset or existing.default != value:
                raise ValueError(f"Conflicting camera stand material opinion at {path}")

        # Match the ordinary add_reference_to_stage definition before the session
        # layer creates ancestor overs for the camera stand's shaders.
        stand = stage.GetPrimAtPath(prim_path)
        if not stand or not stand.IsDefined():
            stage.DefinePrim(prim_path, "Xform")
        with Sdf.ChangeBlock():
            for path, value, variability in opinions:
                prim = Sdf.CreatePrimInLayer(session, path.GetPrimPath())
                attr = Sdf.AttributeSpec(prim, path.name, Sdf.ValueTypeNames.Asset, variability)
                attr.default = value

    def close(self):
        """Release the wrapper and private mirror after the simulation app closes."""
        if self._uninstall is not None:
            self._uninstall()
            self._uninstall = None
        self._directory.cleanup()


def install_camera_material_overrides(seed_dir, camera_stand_path, *, scratch_dir=None):
    """Install for this process after Kit starts and before any scene is built."""
    from env.scene_manager.objects.geometry import GeometryObject, get_current_stage

    original = GeometryObject.__init__
    if getattr(original, "_camera_material_override", False):
        raise RuntimeError("Camera stand material overrides are already installed")
    overrides = CameraMaterialOverrides(seed_dir, camera_stand_path, scratch_dir=scratch_dir)

    @wraps(original)
    def create(obj, prim_path, usd_path, *args, **kwargs):
        if overrides.matches(usd_path):
            overrides.author(get_current_stage(), prim_path)
        return original(obj, prim_path, usd_path, *args, **kwargs)

    def uninstall():
        if GeometryObject.__init__ is create:
            GeometryObject.__init__ = original

    create._camera_material_override = True
    overrides._uninstall = uninstall
    GeometryObject.__init__ = create
    return overrides
