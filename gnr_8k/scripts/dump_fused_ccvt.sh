#!/bin/bash
# JIT dump of the BRGEMM with/without LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export LD_LIBRARY_PATH=$PWD/libxsmm/lib:$LD_LIBRARY_PATH KMP_AFFINITY=granularity=fine,compact,1,0
for kbf in 16 1; do
for fc in 0 1; do
  d=jitdump/fc${fc}_k${kbf}; mkdir -p $d && (cd $d && rm -f *.mxm && env LIBXSMM_VERBOSE=-1 LIBXSMM_X86_AMX_GEMM_FUSED_C_CVT=${fc} \
    SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_A_MPANEL=1 OMP_NUM_THREADS=4 numactl -C 0-3 ../../sfc_ca_gemm 512 512 512 32 32 32 ${kbf} 1 1 1 0 BF16 1 1 > run.log 2>&1)
  for f in $d/*br3*.mxm; do
    o=$(objdump -D -b binary -mi386:x86-64 $f)
    echo "== $f $(stat -c %s $f) B: tdpbf16ps $(grep -c tdpbf16ps <<< "$o") tilezero $(grep -c tilezero <<< "$o") tileload $(grep -c tileload <<< "$o") tilestore $(grep -c tilestore <<< "$o") vaddps $(grep -c vaddps <<< "$o") vpmovzxwd $(grep -c vpmovzxwd <<< "$o") vcvtne2ps2bf16 $(grep -c vcvtne2ps2bf16 <<< "$o")"
    echo "$o" > $f.dis
  done
done
done
