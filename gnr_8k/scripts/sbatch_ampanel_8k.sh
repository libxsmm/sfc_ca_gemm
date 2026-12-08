#!/bin/bash
#SBATCH --job-name=sfc_ampanel_8k
#SBATCH --partition=<partition>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --exclusive
#SBATCH --time=01:00:00
#SBATCH --output=gnr_8k/ampanel_8k_%j.txt
#SBATCH --error=gnr_8k/ampanel_8k_%j.err
# 8192^3 BF16 on GNR socket 0: contiguous AMX A tiles (SFC_CA_GEMM_A_MPANEL) off/on, branch sfc_contig_amx_tiles.

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
source "${ONEAPI_VARS:-/opt/intel/oneapi/setvars.sh}" --force > /dev/null 2>&1

export OMP_NUM_THREADS=128 KMP_AFFINITY=granularity=fine,compact,1,0
export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1 LIBXSMM_X86_AMX_GEMM_STREAMING_B=1
export SFC_CA_GEMM_FLOPS_PER_CYCLE=1024 SFC_CA_GEMM_C_SFC=1
NUMA="numactl --interleave=0,1,2 -C 0-127"
M=8192; N=8192; K=8192
N_ITERS=${N_ITERS:-20}
CSV=../sfc_ca_gemm/gnr_8k/ampanel_8k_${SLURM_JOB_ID}.csv

echo "Job ${SLURM_JOB_ID} on $(hostname) at $(date)"
git log --oneline -1
echo "tag,KL,kbf,rm,pf_c,a_mpanel,gflops,ghz,pct_meas" > ${CSV}

# run TAG KL KBF RM PFC AMPANEL
run() {
  local tag=$1 kl=$2 kbf=$3 rm=$4 pfc=$5 ap=$6
  echo "=== ${tag} KL=${kl} kbf=${kbf} RM=${rm} PF_C=${pfc} A_MPANEL=${ap}"
  local out
  out=$(env SFC_CA_GEMM_ROUND_MAJOR=${rm} SFC_CA_GEMM_PF_C=${pfc} SFC_CA_GEMM_A_MPANEL=${ap} \
        ${NUMA} ./sfc_ca_gemm ${M} ${N} ${K} 32 32 32 ${kbf} ${kl} -1 ${N_ITERS} 0 BF16 1 1 2>&1)
  echo "${out}" | grep -E "MEASURE|Measured freq|M panels|disabled|rror|Abort"
  local gf ghz pct
  gf=$(echo "${out}" | awk '/^MEASURE/{print $2}' | head -1)
  ghz=$(echo "${out}" | sed -n 's/.*Measured freq \([0-9.]*\) GHz.*/\1/p' | tail -1)
  pct=$(echo "${out}" | sed -n 's/.*-> \([0-9.]*\)% of peak at measured.*/\1/p' | tail -1)
  echo "${tag},${kl},${kbf},${rm},${pfc},${ap},${gf:-NA},${ghz:-NA},${pct:-NA}" >> ${CSV}
}

for cfg in "kl2 2 8 1 1" "paper 4 1 0 0" "kl4 4 4 1 1" "kl2 2 4 1 1" "kl1 1 8 1 1" "kl2_rep 2 8 1 1"; do
  read -r tag kl kbf rm pfc <<< "${cfg}"
  for ap in 0 1; do run ${tag} ${kl} ${kbf} ${rm} ${pfc} ${ap}; done
done
column -t -s, ${CSV}
echo "Done at $(date)"
