#!/bin/bash
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export OMP_NUM_THREADS=42 SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
GEMM="numactl --membind=0 -C 0-41 ./sfc_ca_gemm 4096 4096 4096 32 32 32 8 1 1 400 0 BF16 1 1"
for v in "real|SFC_CA_GEMM_PF_C=1" "real_beta0_noPFC|SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_FORCE_BETA0=1" "csink_beta0|SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1" "csink|SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1" "absink|SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_EXP_AB_SINK=1" "both_sinks_beta0|SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1"; do
  tag=${v%%|*}; envs=${v#*|}; printf "%-18s" $tag
  for r in 1 2 3 4; do printf " %6s" "$(env $envs $GEMM 2>&1 | sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1)"; done; echo
done
