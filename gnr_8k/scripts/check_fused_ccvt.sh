#!/bin/bash
# Correctness of LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT (old BF16 C converted during the BR loop, added in the store) + JIT dump.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
NUMA="numactl --interleave=0,1,2 -C 0-127"
for cfg in "4 1" "2 2" "16 1" "1 1" "3 1" "8 2"; do
  read -r kbf kl <<< "${cfg}"
  for fc in 0 1; do
    echo "-- kbf=${kbf} KL=${kl} FUSED_C_CVT=${fc}"
    env LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=${fc} SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 \
      ${NUMA} ./sfc_ca_gemm 1536 2048 3072 32 32 32 ${kbf} ${kl} 1 1 1 BF16 1 1 2>&1 | grep -E "Check-norm|Linf abs|rror|disabled"
  done
done
for fc in 0 1; do
  mkdir -p jitdump/fc${fc} && (cd jitdump/fc${fc} && rm -f *.mxm && env LIBXSMM_VERBOSE=-1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=${fc} \
    SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_A_MPANEL=1 OMP_NUM_THREADS=4 numactl -C 0-3 ../../sfc_ca_gemm 512 512 512 32 32 32 16 1 1 1 0 BF16 1 1 > /dev/null 2>&1)
  for f in jitdump/fc${fc}/*.mxm; do
    echo "== $f $(stat -c %s $f) B: tdpbf16ps $(objdump -D -b binary -mi386:x86-64 $f | grep -c tdpbf16ps) tilezero $(objdump -D -b binary -mi386:x86-64 $f | grep -c tilezero) tileload $(objdump -D -b binary -mi386:x86-64 $f | grep -c tileload) vaddps $(objdump -D -b binary -mi386:x86-64 $f | grep -c vaddps) vpmovzxwd $(objdump -D -b binary -mi386:x86-64 $f | grep -c vpmovzxwd)"
  done
done
