#!/bin/bash
# Source me: common env for TimingValue-RD Isaac workers on cluster node1.
# Node-local writable state goes to /opt/rd_home (overlay disk, 95G). NOT /tmp, NOT /mnt/public.
export B=/mnt/public/cwy/robodojo-x1pro
export RD_NODE_HOME=/opt/rd_home
mkdir -p "$RD_NODE_HOME"/{.cache,.config,.local/share,.local/state,logs}
export HOME="$RD_NODE_HOME"
export XDG_CACHE_HOME="$RD_NODE_HOME/.cache"
export XDG_CONFIG_HOME="$RD_NODE_HOME/.config"
export XDG_DATA_HOME="$RD_NODE_HOME/.local/share"
export XDG_STATE_HOME="$RD_NODE_HOME/.local/state"
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export LD_LIBRARY_PATH="$B/sysroot/usr/lib/x86_64-linux-gnu"
export OMP_NUM_THREADS=8
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PRIVACY_CONSENT=YES
export RD_ROOT=/mnt/public/hhx/Sim/projects/RoboDojo
export RD_ROOT_DATA=/mnt/public/hhx/Sim
export PYTHON="$B/env/bin/python"
