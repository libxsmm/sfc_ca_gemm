#!/bin/bash
# Per-thread C chunking (SFC_CA_GEMM_THREAD_CHUNK): correctness, then 8k^3 sweep; run from the worktree.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
NUMA="numactl --interleave=0,1,2 -C 0-127"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
echo "### correctness 2048^3 (Check-norm should match chunk=0)"
for cfg in "4 1" "2 2"; do read -r kbf kl <<< "$cfg"; for g in 0 16; do
  echo -n "kbf=$kbf KL=$kl chunk=$g: "; SFC_CA_GEMM_THREAD_CHUNK=$g ${NUMA} ./sfc_ca_gemm 2048 2048 2048 32 32 32 $kbf $kl 1 1 1 BF16 1 1 2>&1 | grep "Check-norm"
done; done
echo "### 8k^3 F/c/core (of 1024): chunk G tiles"
for kl in 2 1; do for g in 0 64 128 256 512 1024; do
  one=$(SFC_CA_GEMM_THREAD_CHUNK=$g ${NUMA} ./sfc_ca_gemm 8192 8192 8192 32 32 32 8 $kl 1 200 0 BF16 1 1 2>&1 | fpc)
  all=$(SFC_CA_GEMM_THREAD_CHUNK=$g ${NUMA} ./sfc_ca_gemm 8192 8192 8192 32 32 32 8 $kl -1 20 0 BF16 1 1 2>&1 | grep -E "MEASURE|FLOPs/cycle" | sed -n 's/^MEASURE \([0-9.]*\).*/\1/p;s/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tr '\n' ' ')
  printf "KL=%s chunk=%-5s 1layer %6s   14layers GFLOPS F/c: %s\n" $kl $g "$one" "$all"
done; done
