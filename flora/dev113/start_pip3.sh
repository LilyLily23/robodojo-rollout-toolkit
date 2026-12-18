#!/bin/bash
set -x
/root/flora_work/flora-venv/bin/pip install --no-cache-dir --timeout 30 --retries 10 \
  --index-url https://mirrors.aliyun.com/pypi/simple/ \
  --extra-index-url https://wheels.vllm.ai/0.24.0/cu129/ \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  "vllm==0.24.0+cu129" "torch==2.11.0+cu129"
