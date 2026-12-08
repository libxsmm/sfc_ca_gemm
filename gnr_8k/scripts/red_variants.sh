#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). C reduction variants for KL=3 (one K-layer per SNC), 8192^3 kbf=5, best GEMM config.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=126
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
export SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8 SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
NUMA="numactl --interleave=0,1,2 -C 0-41,42-83,85-126"
VARIANTS=("default (separate parallel for)|" "locks|SFC_CA_GEMM_REDUCTION=locks" "vec (in-region AVX-512)|SFC_CA_GEMM_REDUCTION=vec"
  "owner grain 1|SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=1" "owner grain 2|SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=2"
  "owner grain 32|SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=32" "fine (in-loop, last finisher)|SFC_CA_GEMM_REDUCTION=fine"
  "tree grain 2|SFC_CA_GEMM_REDUCTION=tree" "no reduction (C incomplete)|SFC_CA_GEMM_SKIP_REDUCTION=1")
echo "### correctness 2048x2048xK, Check-norm"
for v in "${VARIANTS[@]}"; do
  printf "%-34s" "${v%%|*}"
  for cfg in "8192 5 3" "8192 4 2" "8192 4 4" "3072 3 5"; do read -r K kbf kl <<< "$cfg"
    printf " KL%s:%s" $kl "$(env ${v#*|} $NUMA ./sfc_ca_gemm 2048 2048 $K 32 32 32 $kbf $kl 1 1 1 BF16 2 1 2>&1 | sed -n 's/^Check-norm *: *\([0-9.e-]*\).*/\1/p' | cut -c1-9)"
  done; echo
done
echo "### 8192^3 KL=3 kbf=5 m2, 14 layers, F/c (of 1024) and ms/iteration"
for v in "${VARIANTS[@]}"; do
  s=""
  for r in 1 2 3; do
    s="$s $(env ${v#*|} $NUMA ./sfc_ca_gemm 8192 8192 8192 32 32 32 5 3 -1 5 0 BF16 2 1 2>&1 | \
      awk '/^Time is/{t=$3} /^Measured freq/{f=$7} END{printf "%5.1f/%6.2fms", f, t}')"
  done
  printf "%-34s %s\n" "${v%%|*}" "$s"
done
