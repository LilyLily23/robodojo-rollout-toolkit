#!/bin/bash
set -x
while pgrep -f "fetch_nvidia_wheels.py" >/dev/null; do sleep 10; done
ls /mnt/public/_flora_scratch/wheels/cu12 | wc -l
/root/flora_work/flora-venv/bin/pip install --no-index --no-cache-dir --timeout 60 \
  --find-links /mnt/public/_flora_scratch/wheels/cu12 \
  --find-links /mnt/public/_flora_scratch/wheels \
  "/mnt/public/_flora_scratch/wheels/vllm-0.24.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
  "/mnt/public/_flora_scratch/wheels/torch-2.11.0+cu129-cp312-cp312-manylinux_2_28_x86_64.whl" 2>&1 | tail -30
echo "PIP_EXIT=${PIPESTATUS[0]}"
CUDA_VISIBLE_DEVICES=4 /root/flora_work/flora-venv/bin/python -c "
import torch
print(\"torch\", torch.__version__)
print(\"cuda_avail\", torch.cuda.is_available())
print(\"device\", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
x=torch.randn(2048,2048,device=\"cuda\",dtype=torch.bfloat16)
print(\"matmul ok\", float((x@x).sum()))
"
echo "DONE $(date +%H:%M:%S)"
