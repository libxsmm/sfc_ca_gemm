#!/bin/bash
# Isolation: which data stream costs the gap between the L2-resident BRGEMM (632 F/c) and the real GEMM?
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 SFC_CA_GEMM_SKIP_REDUCTION=1
NUMA="numactl --interleave=0,1,2 -C 0-127"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
v() {
  local one all
  one=$(env $2 ${NUMA} ./sfc_ca_gemm 8192 8192 8192 32 32 32 8 $3 1 200 0 BF16 1 1 2>&1 | fpc)
  all=$(env $2 ${NUMA} ./sfc_ca_gemm 8192 8192 8192 32 32 32 8 $3 -1 20 0 BF16 1 1 2>&1 | fpc)
  printf "%-22s KL=%s  1layer %6s  14layers %6s   [%s]\n" "$1" $3 "${one}" "${all}" "$2"
}
for kl in 2 1; do
  v real          "SFC_CA_GEMM_PF_C=1" $kl
  v real_noPFC    "SFC_CA_GEMM_PF_C=0" $kl
  v beta0_noPFC   "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_FORCE_BETA0=1" $kl
  v c_sink        "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1" $kl
  v ab_sink       "SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_EXP_AB_SINK=1" $kl
  v c_and_ab_sink "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_EXP_AB_SINK=1" $kl
done
echo -n "L2-resident ref: "; ${NUMA} ./brgemm_l2 4096 16 30000 3000 1024 2>&1 | grep "FLOPs/cycle" | cut -c24-34
