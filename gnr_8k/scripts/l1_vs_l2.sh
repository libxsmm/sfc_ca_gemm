#!/bin/bash
# Same A/B pair every call (ab_pairs=1), hot C, beta=0: A+B = 4 KB x brcount. L1 = 48 KB, L2 = 2 MB.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 STREAM_NO_C_READ=1
for thr in 1 42; do
  cpus=$([[ $thr == 1 ]] && echo 0 || echo 0-41)
  for br in 2 4 8 10 16 32 128; do
    for s in 1 0; do
      r=$(env OMP_NUM_THREADS=$thr LIBXSMM_X86_AMX_GEMM_STREAMING_A=$s LIBXSMM_X86_AMX_GEMM_STREAMING_B=$s numactl --membind=0 -C $cpus \
          ./brgemm_stream $br 1 1 1 0 $((4800000 / br)) $((480000 / br)) 2>&1 | grep RESULT)
      fpc=$(echo "$r" | sed -n 's/.*F\/c=\([0-9.]*\).*/\1/p'); cyc=$(echo "$r" | sed -n 's/.*cyc\/call=\([0-9]*\).*/\1/p')
      printf "T=%-2s brcount=%-3s A+B=%4s KB streaming=%s  F/c %6s (%5.1f%%)  A/B bytes/cycle %5.1f\n" $thr $br $((4 * br)) $s "$fpc" \
        $(echo "$fpc / 10.24" | bc -l) $(echo "4096 * $br / $cyc" | bc -l)
    done
  done
done
