#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). Reduction SW prefetch / streaming stores, 8192^3 KL=3 kbf=5 m2 best config; ms per iteration (14 layers).
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=126
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
export SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8 SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1
NUMA="numactl --interleave=0,1,2 -C 0-41,42-83,85-126"
OW="SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=128"
echo "Check-norm 2048x2048x8192 KL3 (ref 0.0036937): owner PF2 NT $(env $OW SFC_CA_GEMM_RED_PF=2 SFC_CA_GEMM_RED_NT=1 $NUMA ./sfc_ca_gemm 2048 2048 8192 32 32 32 5 3 1 1 1 BF16 2 1 2>&1 | sed -n 's/^Check-norm *: *//p' | cut -c1-9)  vec PF2 NT $(env SFC_CA_GEMM_REDUCTION=vec SFC_CA_GEMM_RED_PF=2 SFC_CA_GEMM_RED_NT=1 $NUMA ./sfc_ca_gemm 2048 2048 8192 32 32 32 5 3 1 1 1 BF16 2 1 2>&1 | sed -n 's/^Check-norm *: *//p' | cut -c1-9)"
for v in "owner|$OW" \
         "owner PF1 T0|$OW SFC_CA_GEMM_RED_PF=1 SFC_CA_GEMM_RED_PF_HINT=0" "owner PF2 T0|$OW SFC_CA_GEMM_RED_PF=2 SFC_CA_GEMM_RED_PF_HINT=0" \
         "owner PF4 T0|$OW SFC_CA_GEMM_RED_PF=4 SFC_CA_GEMM_RED_PF_HINT=0" "owner PF8 T0|$OW SFC_CA_GEMM_RED_PF=8 SFC_CA_GEMM_RED_PF_HINT=0" \
         "owner PF2 T1|$OW SFC_CA_GEMM_RED_PF=2 SFC_CA_GEMM_RED_PF_HINT=1" "owner PF4 T2|$OW SFC_CA_GEMM_RED_PF=4 SFC_CA_GEMM_RED_PF_HINT=2" \
         "owner PF2 T0 +own|$OW SFC_CA_GEMM_RED_PF=2 SFC_CA_GEMM_RED_PF_ALL=1" \
         "owner NT|$OW SFC_CA_GEMM_RED_NT=1" "owner PF2 T0 NT|$OW SFC_CA_GEMM_RED_PF=2 SFC_CA_GEMM_RED_NT=1" \
         "vec|SFC_CA_GEMM_REDUCTION=vec" "vec PF2 T0|SFC_CA_GEMM_REDUCTION=vec SFC_CA_GEMM_RED_PF=2" "vec NT|SFC_CA_GEMM_REDUCTION=vec SFC_CA_GEMM_RED_NT=1" \
         "no reduction|SFC_CA_GEMM_SKIP_REDUCTION=1"; do
  s=""
  for r in 1 2 3; do
    s="$s $(env ${v#*|} $NUMA ./sfc_ca_gemm 8192 8192 8192 32 32 32 5 3 -1 5 0 BF16 2 1 2>&1 | awk '/^Time is/{printf "%7.2f", $3}')"
  done
  printf "%-20s %s\n" "${v%%|*}" "$s"
done
