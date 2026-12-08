#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). Cross-die homing vs cross-die sharing.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 SFC_CA_GEMM_PF_C=1
CPUS=("0-41" "42-83" "85-126")
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
echo "### A) 3 independent 8192^3 KL=1 kbf=16 problems at once (F/c of 1024)"
for mem in local interleave; do
  for n in 0 1 2; do
    m=$([[ $mem == local ]] && echo "--membind=$n" || echo "--interleave=0,1,2")
    ( env OMP_NUM_THREADS=42 numactl $m -C ${CPUS[$n]} ./sfc_ca_gemm 8192 8192 8192 32 32 32 16 1 -1 3 0 BF16 1 1 2>&1 | fpc > /tmp/x_${n}_$$.txt ) &
  done; wait
  echo "memory $mem: SNC0 $(cat /tmp/x_0_$$.txt)  SNC1 $(cat /tmp/x_1_$$.txt)  SNC2 $(cat /tmp/x_2_$$.txt)"
  rm -f /tmp/x_*_$$.txt
done
echo "### B) one shared 8192x8192x12288 problem on 126 cores (3 x 42), all layers"
S="numactl --interleave=0,1,2 -C 0-41,42-83,85-126 ./sfc_ca_gemm 8192 8192 12288 32 32 32"
r() { printf "%-58s %6s\n" "$1" "$(env OMP_NUM_THREADS=126 $2 $S $3 -1 3 0 BF16 1 1 2>&1 | fpc)"; }
r "KL=1 kbf=24 (A/B shared across dies)"                          ""                                                  "24 1"
r "KL=3 kbf=8 (one K-layer per die), A/B interleaved"             ""                                                  "8 3"
r "KL=3 kbf=8, A/B slice + C bound to its die"                    "SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1" "8 3"
r "KL=3 kbf=8, A/B slice + C bound, no reduction"                 "SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1 SFC_CA_GEMM_SKIP_REDUCTION=1" "8 3"
r "KL=3 kbf=8, interleaved, no reduction"                         "SFC_CA_GEMM_SKIP_REDUCTION=1"                     "8 3"
