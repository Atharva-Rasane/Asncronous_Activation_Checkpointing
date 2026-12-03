#!/usr/bin/env bash
set -euo pipefail

image=$1
deps=$2
master_addr=$3
master_port=$4
shift 4

if [[ ${DELTA_RUNTIME_BUNDLED:-0} != 1 ]]; then
    export APPTAINERENV_PYTHONPATH="$deps"
fi
export APPTAINERENV_OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export APPTAINERENV_NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
CHECKMATE_DISABLE_MODEL_MMAP=${CHECKMATE_DISABLE_MODEL_MMAP:-1}
for key in HF_HOME HF_HUB_OFFLINE LOCAL_KERNELS CHECKMATE_ATTENTION CHECKMATE_TRACE CHECKMATE_NETWORK CHECKMATE_DISABLE_MODEL_MMAP; do
    if [[ -v $key ]]; then
        export "APPTAINERENV_$key=${!key}"
    fi
done
if [[ -v CUDA_VISIBLE_DEVICES ]]; then
    export APPTAINERENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"
fi
# Delta's private Slingshot IP interface avoids the management-network path.
if [[ ! -v NCCL_SOCKET_IFNAME && -d /sys/class/net/hsn0 ]]; then
    export NCCL_SOCKET_IFNAME="=hsn0"
fi
for key in NCCL_SOCKET_IFNAME NCCL_IB_DISABLE NCCL_NET NCCL_NET_PLUGIN NCCL_DEBUG_SUBSYS; do
    if [[ -v $key ]]; then
        export "APPTAINERENV_$key=${!key}"
    fi
done

cuda_home=/opt/nvidia/hpc_sdk/Linux_x86_64/26.5/cuda/13.2
[[ -x $cuda_home/bin/nvcc ]] || { echo "Delta CUDA toolkit missing: $cuda_home" >&2; exit 1; }
export APPTAINERENV_CUDA_HOME="$cuda_home"
export APPTAINERENV_TRITON_CACHE_DIR="/tmp/checkmate-triton-${SLURM_JOB_ID:?}"
mkdir -p -- "$APPTAINERENV_TRITON_CACHE_DIR"
if [[ -n ${CHECKMATE_OFI_DIR:-} ]]; then
    export APPTAINERENV_LD_LIBRARY_PATH="$CHECKMATE_OFI_DIR:/.singularity.d/libs"
    export APPTAINERENV_NCCL_NET_PLUGIN="$CHECKMATE_OFI_DIR/libnccl-net-ofi.so"
    export APPTAINERENV_FI_PROVIDER=cxi
    export APPTAINERENV_FI_CXI_DISABLE_HOST_REGISTER=1
    export APPTAINERENV_FI_MR_CACHE_MONITOR=userfaultfd
fi

if [[ ${CHECKMATE_STAGE_MODEL_LOCAL:-1} == 1 ]]; then
    train_args=("$@")
    for ((i = 1; i < ${#train_args[@]} - 1; i++)); do
        if [[ ${train_args[i]} == --model ]]; then
            source_model=${train_args[i+1]}
            model_cache="/tmp/checkmate-model-${SLURM_JOB_ID:?}/${source_model##*/}"
            mkdir -p -- "$model_cache"
            if [[ ! -f $model_cache/.complete ]]; then
                cp -aL -- "$source_model/." "$model_cache/"
                touch "$model_cache/.complete"
            fi
            train_args[i+1]=$model_cache
            set -- "${train_args[@]}"
            break
        fi
    done
fi

exec apptainer exec --nv --cleanenv --bind "/u,/work,/scratch,/tmp,/projects,$cuda_home" \
    "$image" python -m torch.distributed.run \
    --nnodes=4 --nproc-per-node=4 --node-rank="${SLURM_NODEID:?}" \
    --master-addr="$master_addr" --master-port="$master_port" "$@"
