#!/bin/bash
# Turbo ON (paper conditions). 8192^3 on GNR socket 0: paper build vs current best, 64 B vs 2 MB alignment, FIRST_BETA0.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
tf() { awk '/^Time is/{g=$5; gsub(/\(/,"",g)} /^Measured freq/{f=$3} /Check-norm/{c=$3} END{if (c != "") printf "check %s ", c; printf "%6.1f TF @%s", g/1000, f}'; }
BEST="LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
  SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8 SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1
  SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=128 OMP_NUM_THREADS=126"
K3="numactl --interleave=0,1,2 -C 0-41,42-83,85-126"
echo "### correctness 2048x2048x8192 KL3 kbf5 (ref 0.0036937)"
for b in sfc_ca_gemm sfc_ca_gemm_align64; do for fb in 0 1; do
  echo "$b FIRST_BETA0=$fb: $(env $BEST SFC_CA_GEMM_FIRST_BETA0=$fb $K3 ./$b 2048 2048 8192 32 32 32 5 3 1 1 1 BF16 2 1 2>&1 | tf)"
done; done
echo "### 8192^3, 3 reps"
r3() { local t=$1; shift; printf "%-52s" "$t"; for r in 1 2 3; do printf " | %s" "$("$@" 2>&1 | tf)"; done; echo; }
r3 "paper build KL4 kbf1 m2 128thr" bash -c 'cd ${PAPER_DIR:?set PAPER_DIR to a build of the paper version} && env LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1 OMP_NUM_THREADS=128 numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 8192 8192 8192 32 32 32 1 4 -1 5 0 BF16 2 1 0 0'
for b in sfc_ca_gemm sfc_ca_gemm_align64; do for fb in 0 1; do
  r3 "best KL3 kbf5 m2 owner128 $b FIRST_BETA0=$fb" env $BEST SFC_CA_GEMM_FIRST_BETA0=$fb $K3 ./$b 8192 8192 8192 32 32 32 5 3 -1 5 0 BF16 2 1
done; done
