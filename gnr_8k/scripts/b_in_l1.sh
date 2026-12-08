#!/bin/bash
# A streamed from a 1 MB L2 pool (new A panel every call), B panel reused every call (L1-resident), hot C, beta=0.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 STREAM_NO_C_READ=1 OMP_NUM_THREADS=42
for br in 4 8 10 12 16; do
  pairs=$((1048576 / (4096 * br)))
  for sa in 1 0; do
    r=$(env STREAM_B_FIXED=1 LIBXSMM_X86_AMX_GEMM_STREAMING_A=$sa LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 numactl --membind=0 -C 0-41 \
        ./brgemm_stream $br 1 $pairs 1 0 $((4800000 / br)) $((480000 / br)) 2>&1 | grep RESULT | sed -n 's/.*F\/c=\([0-9.]*\).*/\1/p')
    printf "brcount=%-3s B panel %3s KB in L1, A from L2 (streamA=%s): F/c %6s (%4.1f%%)\n" $br $((2 * br)) $sa "$r" $(echo "$r / 10.24" | bc -l)
  done
done
