#!/bin/bash
# Correctness of the deployed build on GNR: every feature of the best configurations vs the naive reference GEMM.
#   srun -p <partition> -N1 -n1 -c512 --cpu-bind=none --exclusive deploy/gnr/validate.sh
# PASS = Check-norm below 0.01 (BF16 output; typical values 0.003-0.005).
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
# shellcheck disable=SC1090
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0
BASE="LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 SFC_CA_GEMM_PF_C=0"
FUSED="LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8"
K3="OMP_NUM_THREADS=126 numactl --interleave=0,1,2 -C 0-41,42-83,85-126"
fails=0
t() {  # t TAG "env" "launcher" M N K kbf KL ms
  local tag=$1 envs=$2 launch=$3; shift 3
  local cn; cn=$(env $BASE $envs $launch ./sfc_ca_gemm $1 $2 $3 32 32 32 $4 $5 1 1 1 BF16 $6 1 2>&1 | sed -n 's/^Check-norm *: *//p')
  local ok; ok=$(awk -v c="${cn:-1}" 'BEGIN{print (c < 0.01) ? "PASS" : "FAIL"}')
  [[ $ok == PASS ]] || fails=$((fails + 1))
  printf "%-4s %-58s Check-norm %s\n" "$ok" "$tag" "${cn:-<none>}"
}
t "KL1 kbf4 SNC0, fused"                    "$FUSED OMP_NUM_THREADS=42"      "numactl --membind=0 -C 0-41" 1536 2048 3072 4 1 2
t "KL1 kbf4 SNC0, not fused"                "OMP_NUM_THREADS=42"             "numactl --membind=0 -C 0-41" 1536 2048 3072 4 1 2
t "KL1 kbf5 uneven rounds, fused, FIRST_BETA0" "$FUSED SFC_CA_GEMM_FIRST_BETA0=1 OMP_NUM_THREADS=42" "numactl --membind=0 -C 0-41" 1536 2048 3072 5 1 2
t "KL3 kbf5 uneven K (86/85/85), default red" "$FUSED" "$K3" 2048 2048 8192 5 3 2
t "KL3 kbf5 best (bind, owner128, FIRST_BETA0)" "$FUSED SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1 SFC_CA_GEMM_REDUCTION=owner SFC_CA_GEMM_RED_GRAIN=128 SFC_CA_GEMM_FIRST_BETA0=1" "$K3" 2048 2048 8192 5 3 2
for red in vec fine tree locks; do
  t "KL3 kbf5 reduction=$red"              "$FUSED SFC_CA_GEMM_REDUCTION=$red" "$K3" 2048 2048 8192 5 3 2
done
t "KL2 kbf8 128 cores, owner"               "$FUSED SFC_CA_GEMM_REDUCTION=owner OMP_NUM_THREADS=128" "numactl --interleave=0,1,2 -C 0-127" 2048 2048 8192 8 2 1
t "KL5 kbf3 uneven K, owner"                "$FUSED SFC_CA_GEMM_REDUCTION=owner OMP_NUM_THREADS=125" "numactl --interleave=0,1,2 -C 0-124" 1536 2048 3072 3 5 1
echo "failures: $fails"
exit $fails
