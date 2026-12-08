#!/bin/bash
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
for cf in 0 1; do for kb in "4096 16" "4096 32" "4096 128" "512 16"; do
  echo -n "C_F32=$cf K/brcount=$kb: "; BRGEMM_L2_C_F32=$cf numactl --interleave=0,1,2 -C 0-127 ./brgemm_l2 $kb 40000 4000 1024 2>&1 | grep "FLOPs/cycle" | cut -c24-60
done; done
