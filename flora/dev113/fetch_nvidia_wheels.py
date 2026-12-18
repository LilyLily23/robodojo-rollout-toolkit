"""Fetch the CUDA 12.9 wheel set for torch 2.11.0+cu129 from a fast PyPI mirror.

pip's own HTTP client stalls against this mirror, so we curl the wheels ourselves.
"""
import html
import os
import re
import subprocess
import sys
import zipfile
from urllib.request import urlopen

MIRROR = "https://mirrors.aliyun.com/pypi"
OUT = "/mnt/public/_flora_scratch/wheels/cu12"
os.makedirs(OUT, exist_ok=True)


def simple_links(name):
    url = f"{MIRROR}/simple/{name}/"
    with urlopen(url, timeout=30) as f:
        page = f.read().decode("utf-8", "replace")
    return [html.unescape(m) for m in re.findall(r'href="([^"]+)"', page)]


def ver_key(v):
    return [int(x) if x.isdigit() else 0 for x in re.split(r"[.\-+]", v)]


def compatible(filename):
    if not filename.endswith(".whl"):
        return False
    parts = filename[:-4].split("-")
    if len(parts) < 5:
        return False
    py, abi, plat = parts[-3], parts[-2], parts[-1]
    if plat == "any":
        return py in ("py3", "py2.py3", "cp312", "py2") and abi == "none"
    if "x86_64" not in plat or "manylinux" not in plat:
        return False
    return py in ("py3", "cp312", "py2.py3") and abi in ("none", "cp312", "abi3")


def pick(name, spec):
    """spec: '==1.2.3' | '>=1.2.3' | None"""
    links = simple_links(name)
    best = None
    for link in links:
        fn = link.rsplit("/", 1)[-1].split("#")[0]
        if not compatible(fn):
            continue
        m = re.match(re.escape(name.replace("-", "_")) + r"-([0-9][^-]*)-", fn)
        if not m:
            continue
        ver = m.group(1)
        if spec and spec.startswith("=="):
            want = spec[2:]
            if want.endswith(".*"):
                if not ver.startswith(want[:-2]):
                    continue
            elif ver != want:
                continue
        elif spec and spec.startswith(">="):
            if ver_key(ver) < ver_key(spec[2:]):
                continue
        if best is None or ver_key(ver) > ver_key(best[0]):
            best = (ver, link if link.startswith("http") else MIRROR.rstrip("/") + "/simple/" + name + "/" + link, fn)
    if best is None:
        raise SystemExit(f"no wheel for {name} {spec}")
    return best


def fetch(name, spec):
    ver, link, fn = pick(name, spec)
    dest = os.path.join(OUT, fn)
    if os.path.exists(dest) and os.path.getsize(dest) > 100_000:
        print(f"have {fn}")
        return dest
    link = link.replace("/simple/" + name + "/../../", "/")
    print(f"get {fn} <- {link}", flush=True)
    subprocess.run(["curl", "-sSL", "--retry", "10", "--retry-all-errors", "--retry-delay", "2",
                    "-C", "-", "-o", dest, link], check=True)
    return dest


def main():
    pins = []
    # exact pins from the cuda-toolkit 12.9.1 metapackage
    tk = fetch("cuda-toolkit", "==12.9.1")
    with zipfile.ZipFile(tk) as z:
        meta = [n for n in z.namelist() if n.endswith(".dist-info/METADATA")][0]
        for line in z.read(meta).decode().splitlines():
            m = re.match(r"Requires-Dist: ([A-Za-z0-9_.\-]+)==([^;]+)", line)
            if m and m.group(1).startswith("nvidia"):
                pins.append((m.group(1), "==" + m.group(2).strip()))
    pins += [
        ("nvidia-cudnn-cu12", "==9.17.1.4"),
        ("nvidia-cusparselt-cu12", "==0.7.1"),
        ("nvidia-nccl-cu12", "==2.28.9"),
        ("nvidia-nvshmem-cu12", "==3.4.5"),
        ("cuda-bindings", ">=12.9.4"),
        ("nvidia-cudnn-frontend", ">=1.19.1"),
        ("nvidia-cutlass-dsl", "==4.5.2"),
    ]
    for name, spec in pins:
        try:
            fetch(name, spec)
        except Exception as exc:  # keep going; pip will complain if something is missing
            print(f"FAIL {name}{spec}: {exc}", flush=True)
    print("done", len(os.listdir(OUT)), "wheels in", OUT)


if __name__ == "__main__":
    main()
