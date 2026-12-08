#!/bin/bash
# Correctness of the paired C load (LIBXSMM_X86_AMX_GEMM_PAIRED_C_LOAD) with A_MPANEL, 2k^3, plus JIT dump; run from the worktree.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
NUMA="numactl --interleave=0,1,2 -C 0-127"
for cfg in "4 1 0 default" "4 1 256 default" "2 2 0 default" "2 2 0 locks" "1 1 0 default"; do
  read -r kbf kl cg red <<< "${cfg}"
  for pc in 0 1; do
    echo "-- kbf=${kbf} KL=${kl} C_GROUP=${cg} red=${red} PAIRED_C_LOAD=${pc}"
    env LIBXSMM_X86_AMX_GEMM_PAIRED_C_LOAD=${pc} SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_C_GROUP=${cg} SFC_CA_GEMM_A_MPANEL=1 \
      $( [[ ${red} == locks ]] && echo SFC_CA_GEMM_REDUCTION=locks ) \
      ${NUMA} ./sfc_ca_gemm 2048 2048 2048 32 32 32 ${kbf} ${kl} 1 1 1 BF16 1 1 2>&1 | grep -E "Check-norm|Linf abs|rror|disabled"
  done
done
export LD_LIBRARY_PATH=$PWD/libxsmm/lib:$LD_LIBRARY_PATH
for pc in 0 1; do
  mkdir -p jitdump/pc${pc} && (cd jitdump/pc${pc} && rm -f *.mxm && env LIBXSMM_VERBOSE=-1 LIBXSMM_X86_AMX_GEMM_PAIRED_C_LOAD=${pc} \
    SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_A_MPANEL=1 OMP_NUM_THREADS=4 numactl -C 0-3 ../../sfc_ca_gemm 512 512 512 32 32 32 2 1 1 1 0 BF16 1 1 > /dev/null 2>&1)
done
