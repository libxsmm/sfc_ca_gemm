#!/bin/bash
# L2-traffic reduction tests: larger blocks per BRGEMM call (L1 reuse of the shared panel), smaller brcount; run from the worktree.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
NUMA="numactl --interleave=0,1,2 -C 0-127"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
# v TAG bm bn KL kbf SA SB
v() {
  local one all
  one=$(env LIBXSMM_X86_AMX_GEMM_STREAMING_A=$6 LIBXSMM_X86_AMX_GEMM_STREAMING_B=$7 ${NUMA} ./sfc_ca_gemm 8192 8192 8192 $2 $3 32 $5 $4 1 200 0 BF16 1 1 2>&1 | fpc)
  all=$(env LIBXSMM_X86_AMX_GEMM_STREAMING_A=$6 LIBXSMM_X86_AMX_GEMM_STREAMING_B=$7 ${NUMA} ./sfc_ca_gemm 8192 8192 8192 $2 $3 32 $5 $4 -1 20 0 BF16 1 1 2>&1 | fpc)
  printf "%-16s bm=%-3s bn=%-3s KL=%s kbf=%-2s strA=%s strB=%s  1layer %6s  14layers %6s\n" "$1" $2 $3 $4 $5 $6 $7 "${one}" "${all}"
}
echo "### L2-resident ref, brcount 8/16/32"
for br in 8 16 32; do echo -n "brcount=$br: "; LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1 ${NUMA} ./brgemm_l2 4096 $br 40000 4000 1024 2>&1 | grep "FLOPs/cycle" | cut -c1-60; done
echo "### F/c/core (of 1024)"
v base      32 32 2 8  1 1
v br8       32 32 2 16 1 1
v br32      32 32 2 4  1 1
v m64       64 32 2 8  1 1
v m64_BinL1 64 32 2 8  1 0
v n64       32 64 2 8  1 1
v n64_AinL1 32 64 2 8  0 1
v m64n64    64 64 2 8  1 1
v m64_kl1   64 32 1 8  1 0
v n64_kl1   32 64 1 8  0 1
