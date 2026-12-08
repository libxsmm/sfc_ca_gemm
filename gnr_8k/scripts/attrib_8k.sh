#!/bin/bash
# Attribution experiments for 8192^3 (best config) on GNR socket 0; run from the worktree.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
NUMA="numactl --interleave=0,1,2 -C 0-127"
l2() { echo "--- brgemm_l2 K=$1 brcount=$2 $3"; env $3 ${NUMA} ./brgemm_l2 $1 $2 40000 4000 1024 2>&1 | grep -E "FLOPs/cycle"; }
gm() { echo "--- gemm KL=$1 kbf=$2 layers=$3 iters=$4 $5"; env $5 ${NUMA} ./sfc_ca_gemm 8192 8192 8192 32 32 32 $2 $1 $3 $4 0 BF16 1 1 2>&1 | grep -E "Measured freq|layers"; }
l2 4096 16
l2 4096 128
l2 512 16
l2 4096 16 "LIBXSMM_X86_AMX_GEMM_STREAMING_A=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0"
gm 2 8 -1 20
gm 2 8 1 200
gm 2 8 -1 20 "SFC_CA_GEMM_FORCE_BETA0=1"
gm 2 8 1 200 "SFC_CA_GEMM_FORCE_BETA0=1"
gm 2 8 -1 20 "LIBXSMM_X86_AMX_GEMM_STREAMING_A=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0"
gm 2 8 -1 20 "SFC_CA_GEMM_SKIP_REDUCTION=1"
gm 1 8 1 200
gm 2 8 -1 20
