#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=0/1: old BF16 C converted to FP32 (gemm scratch) spread over
# the first brcount-1 BR iterations, accumulators start from TILEZERO, old C added in the paired tilestore.
# SNC0 (cores 0-41, memory node 0), 8192^3 KL=1 kbf=16 (brcount 16, 16 K rounds/tile). cyc/call: 1024 = peak.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=42
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
FPC='s/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p;s/.*F\/c=\([0-9.]*\).*/\1/p'
GHZ='s/.*Measured freq \([0-9.]*\) GHz.*/\1/p;s/.*GHz=\([0-9.]*\).*/\1/p'
run3() {  # run3 TAG "env" cmd...
  local tag=$1 envs=$2; shift 2; local s="" g=""
  for r in 1 2 3; do local o; o=$(env $envs "$@" 2>&1); s="$s $(echo "$o" | sed -n "$FPC" | tail -1)"; g=$(echo "$o" | sed -n "$GHZ" | tail -1); done
  read -r f1 f2 f3 <<< "$s"
  awk -v t="$tag" -v f1="$f1" -v f2="$f2" -v f3="$f3" -v g="$g" 'BEGIN{f=(f1+f2+f3)/3; printf "%-58s F/c %6.1f %6.1f %6.1f @%s  avg %6.1f  cyc/call %6.0f\n", t, f1, f2, f3, g, f, 1048576/f}'
}
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
MB="numactl --membind=0 -C 0-41 ./brgemm_stream"
GEMM8K() { echo "numactl --membind=0 -C 0-41 ./sfc_ca_gemm 8192 8192 8192 32 32 32 16 1 -1 3 0 BF16 $1 1"; }
echo "##### Microbenchmark (42 thr, brcount 16)"
for fc in 0 1; do
  run3 "MB A/B L2, C hot, beta=0 only            FUSED=$fc" "LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$fc STREAM_NO_C_READ=1" $MB 16 1 4 1 0 300000 30000
  run3 "MB A/B L2, C hot, 16 rounds beta=1       FUSED=$fc" "LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$fc" $MB 16 16 4 1 0 300000 30000
  run3 "MB A/B L2, C 1536 tiles round trip       FUSED=$fc" "LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$fc" $MB 16 16 4 1536 0 300000 30000
  run3 "MB A/B L1 (1 pair), C hot, 16 rds beta=1 FUSED=$fc" "LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$fc STREAMING_DUMMY=0" $MB 16 16 1 1 0 300000 30000
done
echo "##### GEMM SNC0 8k KL1 kbf16"
for fc in 0 1; do
  run3 "G1 A/B sink, C sink, beta=1                FUSED=$fc" "LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$fc SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_EXP_C_SINK=1" $(GEMM8K 1)
  run3 "G2 A/B sink, real C                        FUSED=$fc" "LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$fc SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_EXP_AB_SINK=1" $(GEMM8K 1)
  run3 "G5 real (PF_C)                             FUSED=$fc" "LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$fc SFC_CA_GEMM_PF_C=1" $(GEMM8K 1)
  run3 "G6 real, no PF_C                           FUSED=$fc" "LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$fc SFC_CA_GEMM_PF_C=0" $(GEMM8K 1)
  run3 "best: sB0 PF_C=0 m2                        FUSED=$fc" "LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$fc SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0" $(GEMM8K 2)
  run3 "sB0 PF_C=1 m2                              FUSED=$fc" "LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$fc SFC_CA_GEMM_PF_C=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0" $(GEMM8K 2)
done
echo "##### Full socket 8k KL2 kbf8 (128 thr, interleave 0,1,2), sB0"
for fc in 0 1; do
  run3 "full KL2 kbf8 sB0 PF_C=1                   FUSED=$fc" "OMP_NUM_THREADS=128 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=$fc SFC_CA_GEMM_PF_C=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0" \
    numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 8192 8192 8192 32 32 32 8 2 -1 3 0 BF16 1 1
done
