#!/bin/bash
# Correctness of SFC_CA_GEMM_A_MPANEL (2k^3) and JIT dump of the 8k BRGEMM; run from the worktree.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
NUMA="numactl --interleave=0,1,2 -C 0-127"
for cfg in "4 1 0 default" "4 1 256 default" "2 2 0 default" "2 2 0 locks" "1 1 0 default"; do
  read -r kbf kl cg red <<< "${cfg}"
  for ap in 0 1; do
    echo "-- kbf=${kbf} KL=${kl} C_GROUP=${cg} red=${red} A_MPANEL=${ap}"
    env SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_C_GROUP=${cg} SFC_CA_GEMM_A_MPANEL=${ap} \
      $( [[ ${red} == locks ]] && echo SFC_CA_GEMM_REDUCTION=locks ) \
      ${NUMA} ./sfc_ca_gemm 2048 2048 2048 32 32 32 ${kbf} ${kl} 1 1 1 BF16 1 1 2>&1 | grep -E "Check-norm|M panels|rror|disabled"
  done
done
mkdir -p jitdump && cd jitdump && rm -f *
for ap in 0 1; do
  mkdir -p ap${ap} && (cd ap${ap} && env LIBXSMM_DUMP_FILES=1 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_A_MPANEL=${ap} OMP_NUM_THREADS=4 \
    numactl --interleave=0,1,2 -C 0-3 ../../sfc_ca_gemm 512 512 512 32 32 32 1 1 1 1 0 BF16 1 1 > /dev/null 2>&1; ls)
done
