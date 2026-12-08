#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock): GEMM phase vs reduction for KL=3 best config, 8192^3 vs 8192x8192x12288.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=126
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
export SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8 SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1
for p in "8192 5" "12288 8"; do for sk in 0 1; do export SFC_CA_GEMM_SKIP_REDUCTION=$sk; read -r K kbf <<< "$p"
  for r in 1 2; do
    echo "== K=$K kbf=$kbf SKIP_REDUCTION=$sk rep $r"
    numactl --interleave=0,1,2 -C 0-41,42-83,85-126 ./sfc_ca_gemm 8192 8192 $K 32 32 32 $kbf 3 -1 5 0 BF16 2 1 2>&1 | grep -E "^Time|Measured freq|Autocalculated|Uneven"
  done
done; done
