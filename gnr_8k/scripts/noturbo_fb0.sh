#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock): FIRST_BETA0 on the best 8192^3 KL3 config.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=126
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
export SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8 SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1
for v in "default red|" "owner128|SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=128" "default red FIRST_BETA0|SFC_CA_GEMM_FIRST_BETA0=1" "owner128 FIRST_BETA0|SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=128 SFC_CA_GEMM_FIRST_BETA0=1"; do
  printf "%-26s" "${v%%|*}"
  for r in 1 2 3; do printf " | %s" "$(env ${v#*|} numactl --interleave=0,1,2 -C 0-41,42-83,85-126 ./sfc_ca_gemm 8192 8192 8192 32 32 32 5 3 -1 5 0 BF16 2 1 2>&1 | awk '/^Time is/{g=$5; gsub(/\(/,"",g)} /^Measured freq/{f=$3; p=$10} END{printf "%6.1f TF %s @%s", g/1000, p, f}')"; done; echo
done
