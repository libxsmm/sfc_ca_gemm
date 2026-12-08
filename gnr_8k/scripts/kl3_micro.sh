#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). One shared problem, KL=3 = one K-layer per SNC (42 cores each), with the micro-optimizations.
# 8192x8192x12288 (K split 3 x 4096; 8192 does not split into 3 equal block counts). F/c of 1024.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=126
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
CPUS="0-41,42-83,85-126"
OLD="SFC_CA_GEMM_PF_C=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=0"
NEW="SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8"
NOFUSE="SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=0"
BIND="SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1"
v() {  # v TAG KBF MS "env"
  local s=""
  for r in 1 2; do
    s="$s $(env $4 numactl --interleave=0,1,2 -C ${CPUS} ./sfc_ca_gemm 8192 8192 12288 32 32 32 $2 3 -1 3 0 BF16 $3 1 2>&1 | sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1)"
  done
  printf "%-44s %s\n" "$1" "$s"
}
for kbf in 8 4; do
  echo "### KL=3 kbf=$kbf (brcount $((128 / kbf)))"
  v "old (PF_C=1, no fuse) m1"            $kbf 1 "$OLD"
  v "old m1 + bind K-layers/C"            $kbf 1 "$OLD $BIND"
  v "PF_C=0 no fuse m1 + bind"            $kbf 1 "$NOFUSE $BIND"
  v "new (PF_C=0, fused span8) m1"        $kbf 1 "$NEW"
  v "new m1 + bind"                       $kbf 1 "$NEW $BIND"
  v "new m2"                              $kbf 2 "$NEW"
  v "new m2 + bind"                       $kbf 2 "$NEW $BIND"
  v "PF_C=0 no fuse m2 + bind"            $kbf 2 "$NOFUSE $BIND"
done
echo "### reference: 3 independent 8192x8192x4096 SNC problems at once (same per-die work, no reduction), new m2"
fpc() { sed -n 's/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p' | tail -1; }
C3=("0-41" "42-83" "85-126")
for n in 0 1 2; do ( env $NEW OMP_NUM_THREADS=42 numactl --membind=$n -C ${C3[$n]} ./sfc_ca_gemm 8192 8192 4096 32 32 32 8 1 -1 3 0 BF16 2 1 2>&1 | fpc > /tmp/k3_${n}_$$.txt ) & done; wait
echo "SNC0/1/2: $(cat /tmp/k3_0_$$.txt) $(cat /tmp/k3_1_$$.txt) $(cat /tmp/k3_2_$$.txt)"; rm -f /tmp/k3_*_$$.txt
echo "### correctness 1536x2048x3072 KL=3 new + bind"
env $NEW $BIND numactl --interleave=0,1,2 -C ${CPUS} ./sfc_ca_gemm 1536 2048 3072 32 32 32 4 3 1 1 1 BF16 2 1 2>&1 | grep -E "Check-norm|rror"
