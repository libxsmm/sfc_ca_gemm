#!/bin/bash
# Run with turbo and deep C-states disabled so all configs see the same core frequency.
# Real GEMM with consecutive tiles sharing the B panel (m_step) and B tile loads allocating in L1 (STREAMING_B=0).
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 SFC_CA_GEMM_PF_C=1
REPS=${REPS:-3}
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null)"
g() {  # g TAG "env" cmd... -> F/c@GHz per rep
  local tag=$1 envs=$2; shift 2
  printf "%-44s" "$tag"
  for r in $(seq ${REPS}); do
    local out; out=$(env $envs "$@" 2>&1)
    printf " %6s@%s" "$(echo "$out" | sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p;s/.*F\/c=\([0-9.]*\).*/\1/p' | tail -1)" \
      "$(echo "$out" | sed -n 's/.*Measured freq \([0-9.]*\) GHz.*/\1/p;s/.*GHz=\([0-9.]*\).*/\1/p' | tail -1)"
  done
  echo
}
echo "### microbench, 42 cores SNC0 (hot C, beta=0): F/c@GHz"
MB="numactl --membind=0 -C 0-41 ./brgemm_stream"
g "A+B from L2 (64 KB/call), streaming"   "OMP_NUM_THREADS=42 STREAM_NO_C_READ=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1" $MB 16 1 4 1 0 300000 30000
g "A+B in L1 (40 KB/call, brcount 10)"    "OMP_NUM_THREADS=42 STREAM_NO_C_READ=1 LIBXSMM_X86_AMX_GEMM_STREAMING_A=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0" $MB 10 1 1 1 0 480000 48000
g "B in L1, A from L2 (brcount 16)"       "OMP_NUM_THREADS=42 STREAM_NO_C_READ=1 STREAM_B_FIXED=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0" $MB 16 1 16 1 0 300000 30000
echo "### SNC0 GEMM 4096^3 KL=1 kbf=8 (brcount 16), 1 layer, 400 iters: F/c@GHz"
for ms in 1 2 4; do for sb in 1 0; do
  g "m_step=$ms streamB=$sb" "OMP_NUM_THREADS=42 LIBXSMM_X86_AMX_GEMM_STREAMING_B=$sb" \
    numactl --membind=0 -C 0-41 ./sfc_ca_gemm 4096 4096 4096 32 32 32 8 1 1 400 0 BF16 $ms 1
done; done
echo "### full socket 8192^3 KL=2 kbf=8, 128 thr, interleave 0,1,2, all layers, 20 iters: F/c@GHz"
for cfg in "1 1" "1 0" "2 1" "2 0"; do read -r ms sb <<< "$cfg"
  g "m_step=$ms streamB=$sb" "OMP_NUM_THREADS=128 LIBXSMM_X86_AMX_GEMM_STREAMING_B=$sb" \
    numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 8192 8192 8192 32 32 32 8 2 -1 20 0 BF16 $ms 1
done
