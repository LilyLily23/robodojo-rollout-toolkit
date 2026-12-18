"""Verify the deployed checkpoint layout against the old policy's manifest."""

from hashlib import md5, sha256
import json
from pathlib import Path
import sys


def file_size(path, expected):
    actual = path.stat().st_size if path.is_file() else None
    if actual != expected:
        raise ValueError(f"{path}: expected {expected:,} bytes, got {actual}")
    return actual


def file_md5(path, expected):
    actual = md5(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"{path}: expected MD5 {expected}, got {actual}")
    print(f"md5={actual} path={path}")


def verify_pi05(checkpoint, tokenizer):
    manifest = Path(__file__).with_name("pi05-assets.tsv")
    files = [line.split("\t", 1) for line in manifest.read_text().splitlines()]
    total = sum(file_size(checkpoint / name, int(size)) for size, name in files)
    print(f"files={len(files)} bytes={total} checkpoint={checkpoint}")
    norm_stats = checkpoint / "assets/arx_x5_sim/norm_stats.json"
    norm_digest = sha256(norm_stats.read_bytes()).hexdigest()
    if norm_digest != "ad7dea3e3d2bcdb348945fe03422ab1adccd03baf67318b1a1d153dfe8694db5":
        raise ValueError(f"Normalization statistics differ: {norm_stats}")
    print(f"sha256={norm_digest} path={norm_stats}")
    file_size(tokenizer, 4_264_023)
    file_md5(tokenizer, "1420adc9856720a559e8a87284b195e2")


def verify_wallx(checkpoint):
    sidecars = {
        "config.json": 3_573,
        "config.yml": 10_140,
        "global_step.pth": 1_285,
        "normalizer_action.pth": 2_165,
        "normalizer_propri.pth": 2_165,
        "../assets/processor/chat_template.jinja": 7_755,
        "../assets/processor/processor_config.json": 1_300,
        "../assets/processor/tokenizer.json": 19_993_231,
        "../assets/processor/tokenizer_config.json": 1_139,
    }
    for name, size in sidecars.items():
        file_size(checkpoint / name, size)
    file_md5(checkpoint / "normalizer_action.pth", "6f2e81e6b6e6871ae7b36bbe904543d0")
    file_md5(checkpoint / "normalizer_propri.pth", "f1febd4ce9555e6a38e9d0f202fbc625")
    weights = checkpoint / "model.safetensors"
    size = file_size(weights, 24_433_177_504)
    with weights.open("rb") as stream:
        header_size = int.from_bytes(stream.read(8), "little")
        if not 2 <= header_size <= 100_000_000:
            raise ValueError(f"Invalid safetensors header size: {header_size}")
        header = json.loads(stream.read(header_size))
    tensors = [value for key, value in header.items() if key != "__metadata__"]
    last_offset = max(tensor["data_offsets"][1] for tensor in tensors)
    if 8 + header_size + last_offset != size:
        raise ValueError("Safetensors header and file size disagree")
    print(f"sidecars={len(sidecars)} tensors={len(tensors)} bytes={size} checkpoint={checkpoint}")


def main():
    policy, checkpoint, *args = sys.argv[1:]
    try:
        if policy == "pi05":
            verify_pi05(Path(checkpoint), Path(args[0]))
        else:
            verify_wallx(Path(checkpoint))
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
