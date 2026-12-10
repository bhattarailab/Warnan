#!/bin/bash
if [[ -f .env ]]; then
    set -a
    source .env
    set +a
fi

if [[ -n "${ACTIVATE:-}" ]]; then
    eval "${ACTIVATE}"
fi

export HF_HOME=${HF_HOME:-$PWD/.hf_cache}
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

if [[ "${CLUSTER:-}" == "alps" ]]; then
    export NCCL_SOCKET_IFNAME=hsn
    export GLOO_SOCKET_IFNAME=hsn
    export FI_CXI_DISABLE_HOST_REGISTER=1
    export FI_CXI_DEFAULT_CQ_SIZE=131072
    export FI_MR_CACHE_MONITOR=userfaultfd
fi

mkdir -p logs
