#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). Sweep where the fused old-C conversion is placed in the BR loop (START/SPAN), SNC0 8k KL1 kbf16 + full socket.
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
  awk -v t="$tag" -v f1="$f1" -v f2="$f2" -v f3="$f3" -v g="$g" 'BEGIN{f=(f1+f2+f3)/3; printf "%-50s F/c %6.1f %6.1f %6.1f @%s  avg %6.1f  cyc/call %6.0f\n", t, f1, f2, f3, g, f, 1048576/f}'
}
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
SNC="numactl --membind=0 -C 0-41 ./sfc_ca_gemm 8192 8192 8192 32 32 32 16 1 -1 3 0 BF16"
FULL="numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 8192 8192 8192 32 32 32 8 2 -1 3 0 BF16 1 1"
PLACES=("off|LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=0" "default 0..14|LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1"
  "start0 span1|LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=1"
  "start0 span4|LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=4"
  "start0 span8|LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8"
  "start4 span8|LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_START=4 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8"
  "start8 span7|LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_START=8"
  "start12 span3|LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_START=12")
for cfg in "SNC0 best sB0 PF_C=0 m2|SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0|$SNC 2 1" \
           "SNC0 sB0 PF_C=1 m2|SFC_CA_GEMM_PF_C=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0|$SNC 2 1" \
           "SNC0 G5 sB1 PF_C=1 m1|SFC_CA_GEMM_PF_C=1|$SNC 1 1" \
           "FULL KL2 kbf8 sB0 PF_C=0|OMP_NUM_THREADS=128 SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0|$FULL" \
           "FULL KL2 kbf8 sB0 PF_C=1|OMP_NUM_THREADS=128 SFC_CA_GEMM_PF_C=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0|$FULL"; do
  IFS='|' read -r name envs cmd <<< "$cfg"
  echo "##### $name"
  for p in "${PLACES[@]}"; do run3 "  ${p%%|*}" "$envs ${p#*|}" $cmd; done
done
