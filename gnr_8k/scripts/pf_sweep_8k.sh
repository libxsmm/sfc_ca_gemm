#!/bin/bash
# Prefetch experiments and SNC locality test, 8192^3 best config on GNR socket 0; run from the worktree.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
NUMA="numactl --interleave=0,1,2 -C 0-127"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
# v TAG "ENV..." : single layer (LLC-resident, 200 iters) and 14 layers (20 iters)
v() {
  local one all
  one=$(env $2 ${NUMA} ./sfc_ca_gemm 8192 8192 8192 32 32 32 8 2 1 200 0 BF16 1 1 2>&1 | fpc)
  all=$(env $2 ${NUMA} ./sfc_ca_gemm 8192 8192 8192 32 32 32 8 2 -1 20 0 BF16 1 1 2>&1 | fpc)
  printf "%-28s 1layer %6s  14layers %6s   [%s]\n" "$1" "${one}" "${all}" "$2"
}
echo "### F/c/core (of 1024), KL=2 kbf=8; L2-resident ref = 632"
v base ""
v lx_pfL2_1 "LIBXSMM_X86_AMX_GEMM_PRIMARY_PF_INPUTS_DIST=1"
v lx_pfL2_4 "LIBXSMM_X86_AMX_GEMM_PRIMARY_PF_INPUTS_DIST=4"
v lx_pfL1_1 "LIBXSMM_X86_AMX_GEMM_SECONDARY_PF_INPUTS_DIST=1"
v pfab1_T1 "SFC_CA_GEMM_PF_AB=1"
v pfab2_T1 "SFC_CA_GEMM_PF_AB=2"
v pfab1_T0 "SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_AB_HINT=0"
v pfab1_T2 "SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_AB_HINT=2"
v pfab1_T1_all "SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_AB_ALL=1"
v pfab1_noPFC "SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_C=0"
v base_rep ""

echo "### SNC locality: 42 cores of SNC0, 4096^3 KL=1 kbf=8, 1 layer (LLC-resident), 200 iters"
for mem in "--membind=0" "--interleave=0,1,2"; do
  r=$(env OMP_NUM_THREADS=42 numactl ${mem} -C 0-41 ./sfc_ca_gemm 4096 4096 4096 32 32 32 8 1 1 200 0 BF16 1 1 2>&1 | fpc)
  printf "%-22s %6s\n" "${mem}" "${r}"
done
echo "### L2-resident ref on 42 cores"
OMP_NUM_THREADS=42 numactl --membind=0 -C 0-41 ./brgemm_l2 4096 16 40000 4000 1024 2>&1 | grep "FLOPs/cycle"
