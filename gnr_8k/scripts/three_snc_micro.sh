#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). 3-SNC experiment revisited with the micro-optimizations:
# streaming B off, PF_C off, m_step 2, fused/spread C conversion (LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1, SPAN=8).
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
CPUS=("0-41" "42-83" "85-126")
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
one() {  # one NODE KL KBF MS -> F/c
  env OMP_NUM_THREADS=42 numactl --membind=$1 -C ${CPUS[$1]} ./sfc_ca_gemm 8192 8192 8192 32 32 32 $3 $2 -1 3 0 BF16 $4 1 2>&1 | fpc
}
VARIANTS=("old: PF_C=1 m1|SFC_CA_GEMM_PF_C=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=0|1"
          "PF_C=0 m2|SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=0|2"
          "PF_C=0 m1 fused span8|SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8|1"
          "PF_C=0 m2 fused span8|SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8|2")
for cfg in "1 16" "2 8"; do read -r kl kbf <<< "$cfg"
  echo "### 8192^3 KL=$kl kbf=$kbf, all layers (F/c of 1024)"
  printf "%-24s %8s %26s %8s %8s %8s\n" variant SNC0alone "3 indep SNC0/SNC1/SNC2" avg3 shared shared
  printf "%-24s %8s %26s %8s %8s %8s\n" "" "" "" "" "ms=var" "ms=1"
  for v in "${VARIANTS[@]}"; do
    IFS='|' read -r name envs ms <<< "$v"
    export $envs
    a=$(one 0 $kl $kbf $ms)
    for n in 0 1 2; do ( one $n $kl $kbf $ms > /tmp/three_${n}_$$.txt ) & done; wait
    t0=$(cat /tmp/three_0_$$.txt); t1=$(cat /tmp/three_1_$$.txt); t2=$(cat /tmp/three_2_$$.txt); rm -f /tmp/three_*_$$.txt
    sh=$(env OMP_NUM_THREADS=128 numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 8192 8192 8192 32 32 32 $kbf $kl -1 3 0 BF16 $ms 1 2>&1 | fpc)
    sh1=$(env OMP_NUM_THREADS=128 numactl --interleave=0,1,2 -C 0-127 ./sfc_ca_gemm 8192 8192 8192 32 32 32 $kbf $kl -1 3 0 BF16 1 1 2>&1 | fpc)
    printf "%-24s %8s %8s %8s %8s %8.1f %8s %8s\n" "$name" "$a" "$t0" "$t1" "$t2" "$(echo "($t0+$t1+$t2)/3" | bc -l)" "$sh" "$sh1"
    unset SFC_CA_GEMM_PF_C LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN
  done
done
