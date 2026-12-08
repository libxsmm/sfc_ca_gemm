#!/bin/bash
# Turbo ON (no -C constraint). KL=3 one K-layer per SNC, 8192x8192x12288: old vs best config; + JIT dump of the fused kernel.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=126
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
CPUS="0-41,42-83,85-126"
OLD="SFC_CA_GEMM_PF_C=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=0"
BEST="SFC_CA_GEMM_PF_C=0 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8 SFC_CA_GEMM_EXP_BIND_KLAYERS=1 SFC_CA_GEMM_EXP_BIND_C=1"
v() {  # v TAG MS "env"
  for r in 1 2 3; do
    env $3 numactl --interleave=0,1,2 -C ${CPUS} ./sfc_ca_gemm 8192 8192 12288 32 32 32 8 3 -1 5 0 BF16 $2 1 2>&1 | \
      awk -v t="$1" '/^Time is/{g=$5; gsub(/\(/,"",g)} /^Peak is/{p=$0; sub(/.*-> /,"",p); sub(/ of peak/,"",p)} /^Measured freq/{f=$3; fc=$7; pm=$10}
        END{printf "%-34s %8.1f TFLOPS  @%s GHz  %6.1f F/c  %s of peak at measured freq  (%s of peak at nominal)\n", t, g/1000, f, fc, pm, p}'
  done
}
v "old (PF_C=1, no fuse, m1)"          1 "$OLD"
v "best (PF_C=0, fused, m2, bind)"     2 "$BEST"
echo "### JIT dump: same BRGEMM (32x32x32, brcount 16, beta=1), FUSED_C_CVT=1 SPAN=8"
export LD_LIBRARY_PATH=$PWD/libxsmm/lib:$LD_LIBRARY_PATH
d=jitdump/fused_span8; mkdir -p $d && (cd $d && rm -f *.mxm *.dis && env LIBXSMM_VERBOSE=-1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT_SPAN=8 \
  OMP_NUM_THREADS=4 numactl -C 0-3 ../../sfc_ca_gemm 512 512 1024 32 32 32 2 1 1 1 0 BF16 1 1 > run.log 2>&1)
for f in $d/*br3*b1*.mxm; do objdump -D -b binary -mi386:x86-64 $f > $f.dis; echo "$f"; done
