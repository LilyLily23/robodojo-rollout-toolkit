#!/bin/bash
# Cluster env wrapper. Usage: w_env.sh <gpu> <cmd...>
# Uses the x1pro env exactly as its README prescribes (shared HOME/cache under
# the install dir). Per-node isolation via HOME/XDG made Kit segfault, so
# concurrency is kept at one Isaac instance per GPU instead.
GPU=$1; shift
B=/mnt/public/cwy/robodojo-x1pro
export HOME=$B/home XDG_CACHE_HOME=$B/cache/xdg XDG_CONFIG_HOME=$B/home/.config XDG_DATA_HOME=$B/home/.local/share
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH=$B/sysroot/usr/lib/x86_64-linux-gnu
export OMP_NUM_THREADS=8 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export CUDA_VISIBLE_DEVICES=$GPU
cd /mnt/public/hhx/Sim || exit 1
exec "$@"
