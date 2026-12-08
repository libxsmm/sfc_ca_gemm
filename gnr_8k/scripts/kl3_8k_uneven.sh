#!/bin/bash
# 8192^3 KL=3 (one K-layer per SNC, 42 cores each) with the balanced uneven K split (86/85/85 K blocks).
# Run once with turbo and deep C-states disabled and once with turbo.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
OLD="SFC_CA_GEMM_PF_C=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=0"
NOFUSE="SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=0"
NEW="SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8"
BIND="SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1"
v() {  # v TAG THREADS CPUS "M N K kbf KL ms" "env"
  local s=""
  for r in 1 2; do
    s="$s|$(env OMP_NUM_THREADS=$2 $5 numactl --interleave=0,1,2 -C $3 ./sfc_ca_gemm $(echo $4 | awk '{print $1, $2, $3, 32, 32, 32, $4, $5, -1, 5, 0, "BF16", $6, 1}') 2>&1 | \
      awk '/^Time is/{g=$5; gsub(/\(/,"",g)} /^Measured freq/{f=$3; fc=$7} END{printf "%6.1f TF %5.1f F/c %4.1f%% @%s", g/1000, fc, fc/10.24, f}')"
  done
  printf "%-44s %s\n" "$1" "$s"
}
K3="0-41,42-83,85-126"
for kbf in 4 5 6 8; do
  echo "### 8192^3 KL=3 kbf=$kbf, 126 threads"
  v "old (PF_C=1, no fuse) m1"       126 $K3 "8192 8192 8192 $kbf 3 1" "$OLD"
  v "PF_C=0 no fuse m2 + bind"       126 $K3 "8192 8192 8192 $kbf 3 2" "$NOFUSE $BIND"
  v "new (fused span8) m2"           126 $K3 "8192 8192 8192 $kbf 3 2" "$NEW"
  v "new m2 + bind"                  126 $K3 "8192 8192 8192 $kbf 3 2" "$NEW $BIND"
done
echo "### references"
v "8192^3 KL2 kbf8 128 thr, new m1"  128 0-127 "8192 8192 8192 8 2 1" "$NEW"
v "8192^3 KL1 kbf16 128 thr, new m1" 128 0-127 "8192 8192 8192 16 1 1" "$NEW"
v "8192x8192x12288 KL3 kbf8, new m2 + bind" 126 $K3 "8192 8192 12288 8 3 2" "$NEW $BIND"
