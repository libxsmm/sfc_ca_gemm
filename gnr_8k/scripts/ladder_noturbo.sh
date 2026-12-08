#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). SNC0 4096^3 KL=1 kbf=8 (brcount 16): GEMM ladder vs matching microbench, F/c@GHz x3.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1 OMP_NUM_THREADS=42
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
g() { local tag=$1 envs=$2; shift 2; printf "%-58s" "$tag"
  for r in 1 2 3; do local out; out=$(env $envs "$@" 2>&1)
    printf " %6s@%s" "$(echo "$out" | sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p;s/.*F\/c=\([0-9.]*\).*/\1/p' | tail -1)" \
      "$(echo "$out" | sed -n 's/.*Measured freq \([0-9.]*\) GHz.*/\1/p;s/.*GHz=\([0-9.]*\).*/\1/p' | tail -1)"; done; echo; }
MB="numactl --membind=0 -C 0-41 ./brgemm_stream"
GM="numactl --membind=0 -C 0-41 ./sfc_ca_gemm 4096 4096 4096 32 32 32 8 1 1 400 0 BF16 1 1"
echo "### microbench (operands in L2 by construction)"
g "mb: A/B in L2, C hot, beta=0"                         "STREAM_NO_C_READ=1" $MB 16 1 4 1 0 300000 30000
g "mb: A/B in L2, C hot, 8 rounds zero+beta=1"           "" $MB 16 8 4 1 0 300000 30000
g "mb: A/B in L2, C 1 MB/thread round-trip, beta=1"      "" $MB 16 8 4 512 0 300000 30000
g "mb: A/B 64 fills/call from LLC (shared), C hot, beta0" "STREAM_NO_C_READ=1 STREAM_COLD_PAIRS=1536 STREAM_COLD_EVERY=16" $MB 16 1 4 1 1 300000 30000
echo "### GEMM ladder"
g "gemm: A/B in L2 (AB sink), C hot (C sink), beta=0"     "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1" $GM
g "gemm: A/B in L2 (AB sink), C hot (C sink), beta=1"     "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_EXP_C_SINK=1" $GM
g "gemm: A/B in L2 (AB sink), real C"                     "SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_EXP_AB_SINK=1" $GM
g "gemm: real A/B, C hot (C sink), beta=0"                "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1" $GM
g "gemm: real A/B, C hot (C sink), beta=1"                "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1" $GM
g "gemm: real (A/B real, C real)"                         "SFC_CA_GEMM_PF_C=1" $GM
g "gemm: real, streamB=0"                                 "SFC_CA_GEMM_PF_C=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0" $GM
