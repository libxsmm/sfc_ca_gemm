#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). Locate the A/B demand L2 misses by elimination: targeted SW prefetch of the next task's new panel.
# SNC0, 8192^3 KL=1 kbf=16, all layers; C sink (isolates A/B) and real C.
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=42
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
ITERS=2
GEMM="numactl --membind=0 -C 0-41 ./sfc_ca_gemm 8192 8192 8192 32 32 32 16 1 -1 ${ITERS} 0 BF16 1 1"
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
EV="-e cycles,l2_rqsts.demand_data_rd_miss,l2_rqsts.hwpf_miss,l2_rqsts.swpf_miss,l2_rqsts.references,offcore_requests_outstanding.cycles_with_demand_data_rd"
FPC='s/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p'
t() {  # t TAG "env"
  local tag=$1 envs=$2 s=""
  for r in 1 2; do s="$s $(env $envs $GEMM 2>&1 | sed -n "$FPC" | tail -1)"; done
  local nl; nl=$(env $envs $GEMM 2>&1 | sed -n 's/Autocalculated \([0-9]*\) layers.*/\1/p')
  local calls=$(( 256 * 256 * 16 * nl * ITERS ))
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EV} -x, -o /tmp/a_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $GEMM > /dev/null 2>&1
  awk -F, -v t="$tag" -v n="$calls" -v s="$s" '$1=="S0"{v[$5]=$3} END{k=split(s,a," "); f=0; for(i=1;i<=k;i++) f+=a[i]; f/=k;
    printf "%-40s F/c%s -> %5.0f cyc/call | demand miss %5.2f  HWPF miss %5.1f  SWPF miss %5.1f  L2 refs %6.0f  demand-stall cyc %5.0f\n",
      t, s, 1048576/f, v["l2_rqsts.demand_data_rd_miss"]/n, v["l2_rqsts.hwpf_miss"]/n, v["l2_rqsts.swpf_miss"]/n, v["l2_rqsts.references"]/n,
      v["offcore_requests_outstanding.cycles_with_demand_data_rd"]/n}' /tmp/a_$$.csv
  rm -f /tmp/a_$$.csv
}
for base in "csink|SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1" "real|SFC_CA_GEMM_PF_C=1"; do
  b=${base%%|*}; be=${base#*|}
  echo "##### $b"
  t "$b no AB prefetch"                         "$be"
  t "$b head 2 lines (T1)"                      "$be SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_AB_MODE=head SFC_CA_GEMM_PF_AB_N=2"
  t "$b head 32 lines = 1st K-block (T1)"       "$be SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_AB_MODE=head SFC_CA_GEMM_PF_AB_N=32"
  t "$b 1st line of each 4KB page (T1)"         "$be SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_AB_MODE=page SFC_CA_GEMM_PF_AB_N=1"
  t "$b 2 lines of each 4KB page (T1)"          "$be SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_AB_MODE=page SFC_CA_GEMM_PF_AB_N=2"
  t "$b 4 lines of each 4KB page (T1)"          "$be SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_AB_MODE=page SFC_CA_GEMM_PF_AB_N=4"
  t "$b every 16th line (T1)"                   "$be SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_AB_MODE=stride SFC_CA_GEMM_PF_AB_N=16"
  t "$b every 8th line (T1)"                    "$be SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_AB_MODE=stride SFC_CA_GEMM_PF_AB_N=8"
  t "$b every 4th line (T1)"                    "$be SFC_CA_GEMM_PF_AB=1 SFC_CA_GEMM_PF_AB_MODE=stride SFC_CA_GEMM_PF_AB_N=4"
  t "$b whole new panel (T1)"                   "$be SFC_CA_GEMM_PF_AB=1"
  t "$b 2 lines/page, 2 tasks ahead (T1)"       "$be SFC_CA_GEMM_PF_AB=2 SFC_CA_GEMM_PF_AB_MODE=page SFC_CA_GEMM_PF_AB_N=2"
done
rm -f $CTL $ACK
