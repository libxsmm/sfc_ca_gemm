#!/bin/bash
# Run with turbo and deep C-states disabled (fixed core clock). Validated single-die loss analysis: SNC0 (cores 0-41, memory node 0),
# 8192^3 KL=1 kbf=16 (brcount 16, 16 K rounds/tile), all layers. Both streaming hints on (matches the 68% reference).
cd "$(dirname "$0")/../.."
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1
export KMP_AFFINITY=granularity=fine,compact,1,0 OMP_NUM_THREADS=42
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
ITERS=3
GEMM="numactl --membind=0 -C 0-41 ./sfc_ca_gemm 8192 8192 8192 32 32 32 16 1 -1 ${ITERS} 0 BF16 1 1"
MB="numactl --membind=0 -C 0-41 ./brgemm_stream"
CTL=/tmp/pc$$; ACK=/tmp/pa$$; rm -f $CTL $ACK; mkfifo $CTL $ACK
EVA="-e cycles,instructions,exe.amx_busy,l2_lines_in.all,l2_lines_out.non_silent -e unc_m_cas_count_sch0.rd,unc_m_cas_count_sch1.rd,unc_m_cas_count_sch0.wr,unc_m_cas_count_sch1.wr"
EVB="-e cycles,l2_rqsts.references,ocr.reads_to_core.l3_hit,ocr.reads_to_core.l3_miss,offcore_requests_outstanding.cycles_with_data_rd -e unc_cha_llc_victims.all"
FPC='s/.*-> \([0-9.]*\) FLOPs\/cycle\/core.*/\1/p;s/.*F\/c=\([0-9.]*\).*/\1/p'
GHZ='s/.*Measured freq \([0-9.]*\) GHz.*/\1/p;s/.*GHz=\([0-9.]*\).*/\1/p'
reps() {  # reps "env" cmd... -> "f1 f2 f3 ghz"
  local envs=$1; shift; local s="" g=""
  for r in 1 2 3; do local o; o=$(env $envs "$@" 2>&1); s="$s $(echo "$o" | sed -n "$FPC" | tail -1)"; g=$(echo "$o" | sed -n "$GHZ" | tail -1); done
  echo "$s $g"
}
# gem TAG "env": 3 reps without perf + 2 perf passes (timed loop only), per-call counters
gem() {
  local tag=$1 envs=$2
  read -r f1 f2 f3 g <<< "$(reps "$envs" $GEMM)"
  local nl; nl=$(env $envs $GEMM 2>&1 | sed -n 's/Autocalculated \([0-9]*\) layers.*/\1/p')
  local calls=$(( 256 * 256 * 16 * nl * ITERS ))
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EVA} -x, -o /tmp/a_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $GEMM > /tmp/oa_$$.txt 2>&1
  perf stat -a --per-socket --control fifo:$CTL,$ACK -D -1 ${EVB} -x, -o /tmp/b_$$.csv -- env PERF_CTL_FIFO=$CTL PERF_ACK_FIFO=$ACK $envs $GEMM > /tmp/ob_$$.txt 2>&1
  local fa; fa=$(sed -n "$FPC" /tmp/oa_$$.txt | tail -1); local ms; ms=$(sed -n 's/^Time is \([0-9.]*\) ms.*/\1/p' /tmp/oa_$$.txt)
  cat /tmp/a_$$.csv /tmp/b_$$.csv | awk -F, -v t="$tag" -v n="$calls" -v f1="$f1" -v f2="$f2" -v f3="$f3" -v g="$g" -v fa="$fa" -v sec="$(echo "$ms * $ITERS / 1000" | bc -l)" '
    $1=="S0"{v[$5]=$3} END{
      f=(f1+f2+f3)/3; cyc=1048576/f;
      rd=(v["unc_m_cas_count_sch0.rd"]+v["unc_m_cas_count_sch1.rd"])*64/sec/1e9; wr=(v["unc_m_cas_count_sch0.wr"]+v["unc_m_cas_count_sch1.wr"])*64/sec/1e9;
      printf "GEMM %-40s F/c %6.1f %6.1f %6.1f @%s (perf run %6.1f) cyc/call %6.0f | instr/call %6.0f  AMXbusy %4.1f%%  L2refs %6.0f  L2in %5.1f (LLC %5.1f DRAM %5.1f)  dirty-out %5.1f  offcore-busy %4.1f%%  LLCvict %5.1f  DRAM rd %5.1f wr %5.1f GB/s\n",
        t, f1, f2, f3, g, fa, cyc, v["instructions"]/n, 100*v["exe.amx_busy"]/v["cycles"], v["l2_rqsts.references"]/n, v["l2_lines_in.all"]/n,
        v["ocr.reads_to_core.l3_hit"]/n, v["ocr.reads_to_core.l3_miss"]/n, v["l2_lines_out.non_silent"]/n,
        100*v["offcore_requests_outstanding.cycles_with_data_rd"]/v["cycles"], v["unc_cha_llc_victims.all"]/n, rd, wr}'
  rm -f /tmp/a_$$.csv /tmp/b_$$.csv /tmp/oa_$$.txt /tmp/ob_$$.txt
}
mb() {  # mb TAG "env" args...
  local tag=$1 envs=$2; shift 2
  read -r f1 f2 f3 g <<< "$(reps "OMP_NUM_THREADS=42 $envs" $MB "$@")"
  awk -v t="$tag" -v f1="$f1" -v f2="$f2" -v f3="$f3" -v g="$g" 'BEGIN{f=(f1+f2+f3)/3; printf "MB   %-40s F/c %6.1f %6.1f %6.1f @%s cyc/call %6.0f\n", t, f1, f2, f3, g, 1048576/f}'
}
echo "no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo)"
echo "##### Microbenchmark replicas (same BRGEMM, brcount 16; 1 call = 1,048,576 FLOP = 1024 cycles at peak)"
mb "M0 A/B in L2, C hot, beta=0"                      "STREAM_NO_C_READ=1"                                   16 1 4 1 0 300000 30000
mb "M1 + 16 K rounds zero+beta=1 (C hot)"             ""                                                     16 16 4 1 0 300000 30000
mb "M2 + C round trip, 1536 tiles (3 MB)/thread"      ""                                                     16 16 4 1536 0 300000 30000
mb "M3 A/B 43 fills/call (LLC, shared), C hot, beta=0" "STREAM_NO_C_READ=1 STREAM_COLD_PAIRS=1536 STREAM_COLD_EVERY=24" 16 1 4 1 1 300000 30000
echo "##### GEMM ablation ladder (C sink = thread-private hot C tile; A/B sink = panel 0 of each K round)"
gem "G0 A/B sink, C sink, beta=0"            "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1"
gem "G1 A/B sink, C sink, beta=1"            "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_EXP_C_SINK=1"
gem "G2 A/B sink, real C"                    "SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_EXP_AB_SINK=1"
gem "G3 real A/B, C sink, beta=1"            "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1"
gem "G4 real A/B, C sink, beta=0"            "SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1"
gem "G5 real (A/B real, C real, PF_C)"       "SFC_CA_GEMM_PF_C=1"
gem "G6 real, no PF_C"                       "SFC_CA_GEMM_PF_C=0"
gem "G7 real, streamB=0"                     "SFC_CA_GEMM_PF_C=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=0"
rm -f $CTL $ACK
echo "##### Per-thread layer timing (imbalance)"
for v in "G0|SFC_CA_GEMM_PF_C=0 SFC_CA_GEMM_EXP_AB_SINK=1 SFC_CA_GEMM_EXP_C_SINK=1 SFC_CA_GEMM_FORCE_BETA0=1" "G5|SFC_CA_GEMM_PF_C=1"; do
  echo -n "${v%%|*}: "; env ${v#*|} SFC_CA_GEMM_LAYER_TIMES=1 $GEMM 2>&1 | grep "^Avg layer"
done
