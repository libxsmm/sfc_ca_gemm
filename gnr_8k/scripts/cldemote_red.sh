#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). CLDEMOTE of C tiles x reduction variant, 8192^3 KL=3 kbf=5 m2 best config; ms per iteration (14 layers).
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=126
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
export SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8 SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1
NUMA="numactl --interleave=0,1,2 -C 0-41,42-83,85-126"
echo "Check-norm 2048x2048x8192 KL3 owner + CLDEMOTE_C=2: $(SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=128 SFC_CA_GEMM_CLDEMOTE_C=2 $NUMA ./sfc_ca_gemm 2048 2048 8192 32 32 32 5 3 1 1 1 BF16 2 1 2>&1 | sed -n 's/^Check-norm *: *//p')"
for red in "default|" "owner 128|SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=128" "fine|SFC_CA_GEMM_REDUCTION=fine" "no reduction|SFC_CA_GEMM_SKIP_REDUCTION=1"; do
  for cd in 0 1 2; do
    s=""
    for r in 1 2 3; do
      s="$s $(env ${red#*|} SFC_CA_GEMM_CLDEMOTE_C=$cd $NUMA ./sfc_ca_gemm 8192 8192 8192 32 32 32 5 3 -1 5 0 BF16 2 1 2>&1 | awk '/^Time is/{printf "%7.2f", $3}')"
    done
    printf "%-14s CLDEMOTE_C=%d %s\n" "${red%%|*}" $cd "$s"
  done
done
