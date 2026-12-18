#!/bin/bash
export HF_HUB_DISABLE_XET=1
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME=/mnt/public/_flora_scratch/flora_cache
export HF_HUB_ENABLE_HF_TRANSFER=1
cd /root/flora_work
exec /root/flora_work/flora-venv/bin/python dl.py
