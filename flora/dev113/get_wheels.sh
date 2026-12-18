#!/bin/bash
set -x
cd /mnt/public/_flora_scratch/wheels
V=https://wheels.vllm.ai/ee0da84ab9e04ac7610e28580af62c365e898389/vllm-0.24.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl
T=https://download.pytorch.org/whl/cu129/torch-2.11.0%2Bcu129-cp312-cp312-manylinux_2_28_x86_64.whl
curl -C - -L --retry 20 --retry-all-errors --retry-delay 3 -o vllm_cu129.whl "$V"
curl -C - -L --retry 20 --retry-all-errors --retry-delay 3 -o torch_cu129.whl "$T"
ls -la
