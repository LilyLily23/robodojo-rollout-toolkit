import os, time, json
os.environ.setdefault("HF_ENDPOINT","https://hf-mirror.com")
from huggingface_hub import snapshot_download
t0=time.time()
p=snapshot_download("nvidia/Flora-Rewarder", max_workers=8)
print("DONE", p, round(time.time()-t0,1), "s", flush=True)
