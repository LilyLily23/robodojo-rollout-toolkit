"""Print the sole GPU UUID visible to the CUDA driver in a Slurm step."""

import ctypes as ct
from uuid import UUID


def check(code, call):
    if code != 0:
        raise RuntimeError(f"{call} failed with CUDA driver error {code}")


def main():
    driver = ct.CDLL("libcuda.so.1")
    check(driver.cuInit(0), "cuInit")
    count = ct.c_int()
    check(driver.cuDeviceGetCount(ct.byref(count)), "cuDeviceGetCount")
    if count.value != 1:
        raise RuntimeError(f"Expected one visible CUDA device, got {count.value}")
    device = ct.c_int()
    check(driver.cuDeviceGet(ct.byref(device), 0), "cuDeviceGet")
    raw_uuid = (ct.c_ubyte * 16)()
    check(driver.cuDeviceGetUuid(ct.byref(raw_uuid), device), "cuDeviceGetUuid")
    print(f"GPU-{UUID(bytes=bytes(raw_uuid))}")


if __name__ == "__main__":
    main()
