#!/bin/bash
#SBATCH --job-name=sfc_perf_8k
#SBATCH --partition=<partition>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --time=01:30:00
#SBATCH --output=gnr_8k/perf_8k_%j.txt
#SBATCH --error=gnr_8k/perf_8k_%j.err
# Core + uncore (CHA/IMC/B2CMI) counters for 8192^3 BF16 on GNR socket 0, timed loop only, vs. the L2-resident BRGEMM.

# Submit from the repository root: sbatch gnr_8k/scripts/sbatch_perf_8k.sh
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1

export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_ROUND_MAJOR=1 SFC_CA_GEMM_PF_C=1 SFC_CA_GEMM_C_SFC=1 SFC_CA_GEMM_A_MPANEL=1
NUMA="numactl --interleave=0,1,2 -C 0-127"
OUT=gnr_8k/perf_${SLURM_JOB_ID}
mkdir -p ${OUT}
CTL=/tmp/perf_ctl_$$; ACK=/tmp/perf_ack_$$
rm -f ${CTL} ${ACK}; mkfifo ${CTL} ${ACK}
N_ITERS=${N_ITERS:-50}

echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date)"; git log --oneline -1

TMA="tma_retiring,tma_frontend_bound,tma_bad_speculation,tma_backend_bound,tma_core_bound,tma_memory_bound,tma_l1_bound,tma_l2_bound,tma_l3_bound,tma_dram_bound,tma_store_bound,tma_amx_busy,tma_serializing_operation,tma_mem_bandwidth,tma_mem_latency,tma_sq_full,tma_contested_accesses,tma_data_sharing,tma_l3_hit_latency,tma_info_system_uncore_frequency,memory_bandwidth_read,memory_bandwidth_write"
declare -A SETS
SETS[p1_tma_imc]="-M ${TMA} -e unc_m_cas_count_sch0.rd,unc_m_cas_count_sch0.wr,unc_m_cas_count_sch1.rd,unc_m_cas_count_sch1.wr,unc_b2cmi_directory_lookup.any,unc_b2cmi_directory_update.any,unc_b2cmi_direct2core_taken,unc_b2cmi_directory_hit.dirty"
SETS[p2_stalls_cha]="-e cycles,instructions,exe.amx_busy,cycle_activity.stalls_total,cycle_activity.stalls_l1d_miss,cycle_activity.stalls_l2_miss,cycle_activity.stalls_l3_miss,offcore_requests_outstanding.cycles_with_data_rd -e unc_cha_clockticks,unc_cha_tor_occupancy.ia_miss_drd,unc_cha_tor_inserts.ia_miss_drd,unc_cha_tor_inserts.ia_hit"
SETS[p3_l2_cha]="-e cycles,l2_rqsts.references,l2_rqsts.miss,l2_rqsts.all_hwpf,l2_rqsts.hwpf_miss,l2_lines_in.all,l2_lines_out.non_silent,l2_lines_out.useless_hwpf -e unc_cha_tor_inserts.ia_miss_drd_local,unc_cha_tor_inserts.ia_miss_drd_remote,unc_cha_tor_inserts.ia_miss_drd_pref_local,unc_cha_tor_inserts.ia_miss_drd_pref_remote"
SETS[p4_snoop]="-e cycles,ocr.reads_to_core.l3_hit,ocr.reads_to_core.l3_miss,ocr.reads_to_core.l3_miss_local,ocr.reads_to_core.l3_hit.snoop_hitm,ocr.reads_to_core.snc_cache.hitm,ocr.reads_to_core.snc_cache.hit_with_fwd,ocr.reads_to_core.remote_cache.snoop_hitm,ocr.reads_to_core.remote_cache.snoop_hit_with_fwd,ocr.modified_write.any_response,ocr.streaming_wr.any_response -e unc_cha_dir_lookup.snp,unc_cha_dir_lookup.no_snp,unc_cha_tor_inserts.rem_snps,unc_cha_llc_lookup.remote_snp"
SETS[p5_xsnp_req]="-e cycles,mem_load_l3_hit_retired.xsnp_fwd,mem_load_l3_hit_retired.xsnp_no_fwd,mem_load_l3_hit_retired.xsnp_miss,mem_load_l3_hit_retired.xsnp_none,mem_load_retired.l2_miss,mem_load_retired.l3_miss -e unc_cha_requests.reads_local,unc_cha_requests.reads_remote,unc_cha_requests.writes_local,unc_cha_requests.writes_remote"
SETS[p6_wb_power]="-e cycles,power/energy-pkg/,power/energy-ram/,cstate_core/c6-residency/,cstate_pkg/c6-residency/ -e unc_cha_tor_inserts.ia_wbmtoi,unc_cha_tor_inserts.ia_itom,unc_cha_tor_inserts.ia_rfo,unc_cha_tor_inserts.ia_llcprefdata"

# gemm TAG KL KBF
gemm() {
  local tag=$1 kl=$2 kbf=$3
  for s in ${RUN_SETS:-$(echo "${!SETS[@]}" | tr ' ' '\n' | sort)}; do
    echo "=== ${tag} ${s}"
    perf stat -a --per-socket --control fifo:${CTL},${ACK} -D -1 ${SETS[$s]} -o ${OUT}/${tag}_${s}.txt -- \
      env PERF_CTL_FIFO=${CTL} PERF_ACK_FIFO=${ACK} ${NUMA} ./sfc_ca_gemm 8192 8192 8192 32 32 32 ${kbf} ${kl} -1 ${N_ITERS} 0 BF16 1 1 2>&1 \
      | grep -E "^MEASURE|Measured freq|Time is|layers|rror"
  done
}
# l2ref: same 32x32x32 BRGEMM, brcount=16, 8 K rounds (K=4096), L2-resident per thread
l2ref() {
  for s in ${RUN_SETS:-$(echo "${!SETS[@]}" | tr ' ' '\n' | sort)}; do
    echo "=== l2ref ${s}"
    perf stat -a --per-socket ${SETS[$s]} -o ${OUT}/l2ref_${s}.txt -- \
      numactl --interleave=0,1,2 -C 0-127 ./brgemm_l2 4096 16 60000 5000 1024 2>&1 | grep -E "Throughput|FLOPs/cycle|freq"
  done
}

gemm best_kl2_kbf8 2 8
gemm kl1_kbf8 1 8
l2ref
rm -f ${CTL} ${ACK}
echo "Done at $(date)"
