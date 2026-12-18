#!/bin/bash
set -x
while pgrep -x curl >/dev/null; do sleep 10; done
ls -la /mnt/public/_flora_scratch/wheels/
/root/flora_work/flora-venv/bin/pip install --no-cache-dir --timeout 30 --retries 10 \
  --index-url https://mirrors.aliyun.com/pypi/simple/ \
  /mnt/public/_flora_scratch/wheels/vllm_cu129.whl /mnt/public/_flora_scratch/wheels/torch_cu129.whl
echo "PIP_EXIT=$?"
CUDA_VISIBLE_DEVICES=4 /root/flora_work/flora-venv/bin/python -c "
import torch
print(\"torch\", torch.__version__, \"cuda_avail\", torch.cuda.is_available())
print(\"device\", torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
x=torch.randn(1024,1024,device=\"cuda\",dtype=torch.bfloat16); print(\"matmul ok\", (x@x).sum().item())
"
echo "DONE $(date +%H:%M:%S)"
