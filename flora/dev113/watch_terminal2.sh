#!/bin/bash
# Adaptive: prefer 1 card with a big free window, else 2 cards each >=34G (TP=2).
OUT=/root/flora_work/pour_term_out.jsonl
LOG=/root/flora_work/logs/terminal_watch2.log
export HF_HUB_DISABLE_XET=1 HF_ENDPOINT=https://hf-mirror.com HF_HOME=/mnt/public/_flora_scratch/flora_cache
export TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/mnt/public/conda/envs/self_forcing
export PATH=$CUDA_HOME/bin:$PATH FLASHINFER_CUDA_ARCH_LIST=8.0
export LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib/stubs
export CPATH=$CUDA_HOME/targets/x86_64-linux/include:$CUDA_HOME/include
MODEL_DIR=$(ls -d /mnt/public/_flora_scratch/flora_cache/hub/models--nvidia--Flora-Rewarder/snapshots/* | head -1)
run() {
  echo "$(date +%H:%M:%S) launch dev=$1 tp=$2 util=$3" >> $LOG
  cd /root/flora_work/Flora
  CUDA_VISIBLE_DEVICES=$1 timeout 1200 /root/flora_work/flora-venv/bin/python -m rewarder.batch_utils.terminal_reward \
    --model "$MODEL_DIR" --jobs /root/flora_work/pour_term_jobs.jsonl \
    --output "$OUT" --with-rationale --tensor-parallel-size $2 --max-num-seqs 2 \
    --gpu-memory-utilization $3 --max-model-len 16384 --overwrite >> /root/flora_work/logs/terminal_final2.log 2>&1
  if [ -s "$OUT" ]; then echo "$(date +%H:%M:%S) DONE $(wc -l < $OUT)" >> $LOG; return 0; fi
  echo "$(date +%H:%M:%S) failed" >> $LOG; return 1
}
for i in $(seq 1 60); do
  MEM=$(nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits)
  ONE=$(echo "$MEM" | awk -F", " '{f=$3-$2; if(f>=62000) print $1" "f}' | sort -k2 -rn | head -1)
  if [ -n "$ONE" ]; then
    G=$(echo $ONE|cut -d" " -f1); F=$(echo $ONE|cut -d" " -f2)
    U=$(python3 -c "print(round(min(0.72,($F-3000)/81920),3))")
    run $G 1 $U && exit 0
  fi
  TWO=$(echo "$MEM" | awk -F", " '{f=$3-$2; if(f>=35000) print $1" "f}' | sort -k2 -rn | head -2)
  N=$(echo "$TWO" | grep -c .)
  if [ "$N" -ge 2 ]; then
    G1=$(echo "$TWO"|sed -n 1p|cut -d" " -f1); G2=$(echo "$TWO"|sed -n 2p|cut -d" " -f1)
    F2=$(echo "$TWO"|sed -n 2p|cut -d" " -f2)
    U=$(python3 -c "print(round(min(0.44,($F2-2500)/81920),3))")
    run "$G1,$G2" 2 $U && exit 0
  fi
  sleep 30
done
echo "$(date +%H:%M:%S) GAVE UP" >> $LOG
