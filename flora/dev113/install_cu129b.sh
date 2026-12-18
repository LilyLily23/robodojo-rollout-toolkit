#!/bin/bash
set -x
cd /mnt/public/_flora_scratch/wheels
cp -n vllm_cu129.whl "vllm-0.24.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl"
cp -n torch_cu129.whl "torch-2.11.0+cu129-cp312-cp312-manylinux_2_28_x86_64.whl"
ls -la *.whl
/root/flora_work/flora-venv/bin/pip install --no-cache-dir --timeout 30 --retries 10 \
  --index-url https://mirrors.aliyun.com/pypi/simple/ \
  "/mnt/public/_flora_scratch/wheels/vllm-0.24.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl" \
  "/mnt/public/_flora_scratch/wheels/torch-2.11.0+cu129-cp312-cp312-manylinux_2_28_x86_64.whl"
echo "PIP_EXIT=$?"
CUDA_VISIBLE_DEVICES=4 /root/flora_work/flora-venv/bin/python -c "
import torch
print(\"torch\", torch.__version__)
print(\"cuda_avail\", torch.cuda.is_available())
print(\"device\", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
x=torch.randn(1024,1024,device=\"cuda\",dtype=torch.bfloat16)
print(\"matmul ok\", float((x@x).sum()))
"
echo "DONE $(date +%H:%M:%S)"
