#!/bin/bash
# Correctness of the balanced uneven K split (per-round brcount kernels), incl. round-major, A_MPANEL, fused C, locks, C groups.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=126 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
NUMA="numactl --interleave=0,1,2 -C 0-41,42-83,85-126"
BASE="SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8"
c() {  # c TAG "env" M N K kbf KL ms
  printf "%-44s " "$1"
  env $2 ${NUMA} ./sfc_ca_gemm $3 $4 $5 32 32 32 $6 $7 1 1 1 BF16 $8 1 2>&1 | \
    awk '/Uneven K split/{u=$0} /disabled/{d=d" ["$0"]"} /^Check-norm/{n=$3} END{printf "Check-norm %s  %s%s\n", n, u, d}'
}
for f in 0 1; do
  E="$BASE LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$f"
  echo "### FUSED_C_CVT=$f"
  c "even  3072 KL3 kbf4"              "$E" 1536 2048 3072 4 3 1
  c "uneven 3072 KL5 kbf3"             "$E" 1536 2048 3072 3 5 1
  c "uneven 3072 KL1 kbf5"             "$E" 1536 2048 3072 5 1 1
  c "uneven 3072 KL2 kbf7"             "$E" 1536 2048 3072 7 2 2
  c "uneven 8192 KL3 kbf8"             "$E" 2048 2048 8192 8 3 2
  c "uneven 8192 KL3 kbf5"             "$E" 2048 2048 8192 5 3 2
  c "uneven 8192 KL3 kbf5 no round-major" "$E SFC_CA_GEMM_ROUND_MAJOR=0" 2048 2048 8192 5 3 2
  c "uneven 8192 KL3 kbf5 bind"        "$E SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1" 2048 2048 8192 5 3 2
  c "uneven 8192 KL3 kbf5 locks"       "$E SFC_CA_GEMM_REDUCTION=locks" 2048 2048 8192 5 3 1
  c "uneven 8192 KL3 kbf5 C_GROUP 256" "$E SFC_CA_GEMM_C_GROUP=256" 2048 2048 8192 5 3 1
done
