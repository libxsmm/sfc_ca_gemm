#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). One SNC alone vs three independent SNC-local problems at once vs one shared full-socket problem.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 SFC_CA_GEMM_PF_C=1
CPUS=("0-41" "42-83" "85-126")
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
one() {  # one NODE KL KBF ITERS -> F/c
  env OMP_NUM_THREADS=42 numactl --membind=$1 -C ${CPUS[$1]} ./sfc_ca_gemm 8192 8192 8192 32 32 32 $3 $2 -1 $4 0 BF16 1 1 2>&1 | fpc
}
for cfg in "1 16" "2 8"; do read -r kl kbf <<< "$cfg"
  echo "### 8192^3 KL=$kl kbf=$kbf, all layers (F/c of 1024)"
  echo "SNC0 alone (others idle):            $(one 0 $kl $kbf 3)"
  for n in 0 1 2; do ( one $n $kl $kbf 3 > /tmp/three_${n}_$$.txt ) & done; wait
  echo "3 independent SNC problems at once:   SNC0 $(cat /tmp/three_0_$$.txt)  SNC1 $(cat /tmp/three_1_$$.txt)  SNC2 $(cat /tmp/three_2_$$.txt)"
  rm -f /tmp/three_*_$$.txt
  echo "1 shared problem, 128 cores:          $(env OMP_NUM_THREADS=128 numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 8192 8192 8192 32 32 32 $kbf $kl -1 5 0 BF16 1 1 2>&1 | fpc)"
done
