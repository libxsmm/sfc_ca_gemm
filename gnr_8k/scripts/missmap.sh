#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). (1) C load/convert cost with A/B in L1. (2) PEBS map of which A/B lines L2-miss in the real GEMM.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=42
OUT=gnr_8k/missmap; mkdir -p $OUT
FPC='s/.*F\/c=\([0-9.]*\).*/\1/p'
echo "##### (1) BRGEMM with A+B in L1 (same pair every call, no streaming hints), C hot: cycles/call"
for br in 4 8 10; do
  for mode in "beta0|STREAM_NO_C_READ=1|1" "beta1, zero every 16th call|_X=0|16" "beta1, zero every call|_X=0|1"; do
    IFS='|' read -r tag envs rounds <<< "$mode"
    s=""
    for r in 1 2 3; do s="$s $(env $envs LIBXSMM_X86_AMX_GEMM_STREAMING_A=0 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0 numactl --membind=0 -C 0-41 ./brgemm_stream $br $rounds 1 1 0 $((4800000 / br)) $((480000 / br)) 2>&1 | sed -n "$FPC")"; done
    awk -v b=$br -v t="$tag" -v s="$s" 'BEGIN{n=split(s,a," "); f=0; for(i=1;i<=n;i++) f+=a[i]; f/=n; printf "brcount %-2s %-30s F/c %s  -> %6.0f cyc/call (ideal %d)\n", b, t, s, 65536*b/f, 64*b}'
  done
done

echo "##### (2) PEBS L2-miss load addresses, real GEMM SNC0 8192^3 KL=1 kbf=16, all layers"
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1 SFC_CA_GEMM_PRINT_BUFS=1
GEMM="numactl --membind=0 -C 0-41 ./sfc_ca_gemm 8192 8192 8192 32 32 32 16 1 -1 2 0 BF16 1 1"
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
for v in "real|SFC_CA_GEMM_PF_C=1" "csink|SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1"; do
  tag=${v%%|*}; envs=${v#*|}
  for ev in "mem_load_retired.l2_miss:P|-c 2003" "cpu/mem-loads,ldlat=64/P|-c 2003"; do
    e=${ev%%|*}; per=${ev#*|}; etag=$(echo $e | tr -c 'a-z0-9_\n' '_' | cut -c1-24)
    perf record -o $OUT/$tag.$etag.data -C 0-41 --control fifo:$CTL,$ACK -D -1 -d -W $per -e "$e" -- \
      env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $GEMM > $OUT/$tag.$etag.out 2>&1
    perf script -i $OUT/$tag.$etag.data -F event,addr,weight 2>/dev/null > $OUT/$tag.$etag.script
    echo "=== $tag  event $e  ($(wc -l < $OUT/$tag.$etag.script) samples)"
    python3 miss_map.py $OUT/$tag.$etag.out $OUT/$tag.$etag.script
  done
done
rm -f $CTL $ACK
