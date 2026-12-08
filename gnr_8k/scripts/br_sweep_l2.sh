#!/bin/bash
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
for br in 4 8 12 16 20 24 32 48 64 128; do
  echo -n "brcount=$br: "; numactl --interleave=0,1,2 -C 0-127 ./brgemm_l2 4096 $br 30000 3000 1024 2>&1 | grep "FLOPs/cycle" | cut -c24-34
done
