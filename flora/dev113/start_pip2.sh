#!/bin/bash
set -x
/root/flora_work/flora-venv/bin/pip install --no-cache-dir \
  --index-url https://pypi.org/simple \
  --extra-index-url https://wheels.vllm.ai/0.24.0/cu129/ \
  --extra-index-url https://download.pytorch.org/whl/cu129 \
  "vllm==0.24.0+cu129"
