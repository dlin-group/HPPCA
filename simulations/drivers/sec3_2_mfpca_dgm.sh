#!/usr/bin/env bash
# Portable driver (revision 2026): no machine-specific paths. Results go under $HPPCA_PROJECT_DIR (default: the
# current directory)/sim_results. Set PYTHON, HPPCA_RSCRIPT and HPPCA_R_LIBRARY as needed (LFM needs R + mfaces).
# Small-scale mode: HPPCA_SMALL=1 (n=200, p=20, at most 300 EM iterations, 2 replicates).
# Run one task with SLURM_ARRAY_TASK_ID=<k> bash <this script>, or submit as a Slurm array; --list-grid prints the tasks.
if [[ "${HPPCA_SMALL:-0}" == 1 ]]; then : "${HPPCA_N:=200}" "${HPPCA_P:=20}" "${HPPCA_ITER:=300}" "${HPPCA_NREP:=2}"; fi

# Section 3.2 misspecification: general multivariate KL model with true R=4.
# 3 p values x 2 irregular panels x 3 missing rates x 100 seeds = 1800 tasks.
# Four scalar scores; average integrated SNR=5; common noise variance=0.25.
# Jointly orthonormal vector eigenfunctions; no separate individual process/FICC.
# Each task fits the five methods; HPPCA uses (d1,d2)=(2,2) only (no (1,3)).
# Both mFPCA methods use R=4; other rank conventions are deferred.
# Input NPZ/time CSV exist only in node-local temp ($TMPDIR) and are removed at
# task end; only metric rows, run JSON and small parameter estimates are saved.
# 64G is provisional; full n=1000/p=50 resource requirements need runtime logs.
# This script never invokes sbatch itself. Inspect without fitting:
#   bash code/0_7_submit_mfpca_eigenfunctions.sh --list-grid
#   bash code/0_7_submit_mfpca_eigenfunctions.sh --dry-run 1501
# HPPCA_PACKAGE_DIR may point to a frozen source snapshot at submission time.
set -euo pipefail

PROJECT_DIR="${HPPCA_PROJECT_DIR:-$PWD}"
PACKAGE_DIR="${HPPCA_PACKAGE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON:-python}"
RSCRIPT_BIN="${HPPCA_RSCRIPT:-Rscript}"
R_LIBRARY="${HPPCA_R_LIBRARY:-}"
RESULTS_ROOT="${HPPCA_MFPCA_DGM_RESULTS_ROOT:-$PROJECT_DIR/sim_results/mfpca_eigenfunction_20260930_section3_2}"
LOG_ROOT="${HPPCA_MFPCA_DGM_LOG_ROOT:-$PROJECT_DIR/sim_log/log_mfpca_eigenfunction_20260930_section3_2}"

P_LIST=(10 30 50)
J_LIST=(5 10)
RATES=(0.1 0.3 0.5)
N_REPLICATES=${HPPCA_NREP:-100}
N_PARTICIPANTS=${HPPCA_N:-1000}
R_TRUE=4
LFM_L=4
SNR=5
SIGMA2=0.25
BASIS_SEED=20260930
WINDOW_HALF_WIDTH=4
METHODS=(HPPCA PPCA_iid mFPCA_covariance mFPCA_inner-product LFM_mFACEs)
HPPCA_RANKS=(2,2)  # (1,3) rank-split sensitivity dropped 2026-11-16 (not discussed in paper)
PPCA_RANK=4
MFPCA_RANK=4
MFPCA_UNIVARIATE_RANK=10
MFPCA_EXTRA_RANKS=()
LFM_BASIS_SIZE=15
LFM_PVE=0.95
LFM_SEARCH_LENGTH=14
LFM_MAX_ITER=300
LFM_TOLERANCE=1e-6
ITERS=${HPPCA_ITER:-50000}
TOLERANCE=1e-4
N_CPUS=3
TOTAL_TASKS=$((${#P_LIST[@]} * ${#J_LIST[@]} * ${#RATES[@]} * N_REPLICATES))

# Order: p, panel, seed, missing rate (fastest). Each setting has seeds 1--100.
select_task() {
    local selected_id="$1" index rate_index panel_index p_index
    if [[ ! "$selected_id" =~ ^[1-9][0-9]*$ ]] || (( selected_id > TOTAL_TASKS )); then
        echo "Task ID must be between 1 and $TOTAL_TASKS" >&2
        return 2
    fi
    index=$((selected_id-1))
    rate_index=$((index % ${#RATES[@]}))
    index=$((index / ${#RATES[@]}))
    SEED=$((index % N_REPLICATES+1))
    index=$((index / N_REPLICATES))
    panel_index=$((index % ${#J_LIST[@]}))
    p_index=$((index / ${#J_LIST[@]}))
    RATE="${RATES[$rate_index]}"
    J_SURVEYS="${J_LIST[$panel_index]}"
    N_FEATURES="${P_LIST[$p_index]}"
    CASE_NAME="mfpca_R${R_TRUE}_p${N_FEATURES}_J${J_SURVEYS}_r${RATE}_snr${SNR}_sd${SEED}"
}

if [[ "${1:-}" == --list-grid && $# -eq 1 ]]; then
    printf 'task_id\tp\tJ\tmissing_rate\tseed\tn\tR_true\tlfm_L\tbasis_seed\tsnr\tsigma2\twindow_half_width\thppca_ranks\tppca_rank\tmfpca_rank\tncomp_uni\tlfm_basis_size\tlfm_pve\tcase_name\n'
    for ((grid_id=1; grid_id<=TOTAL_TASKS; grid_id++)); do
        select_task "$grid_id"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$grid_id" "$N_FEATURES" "$J_SURVEYS" "$RATE" "$SEED" "$N_PARTICIPANTS" "$R_TRUE" "$LFM_L" \
            "$BASIS_SEED" "$SNR" "$SIGMA2" "$WINDOW_HALF_WIDTH" "${HPPCA_RANKS[*]}" "$PPCA_RANK" \
            "$MFPCA_RANK" "$MFPCA_UNIVARIATE_RANK" "$LFM_BASIS_SIZE" "$LFM_PVE" "$CASE_NAME"
    done
    exit 0
fi

DRY_RUN=0
if [[ "${1:-}" == --dry-run && $# -eq 2 ]]; then
    TASK_ID="$2"
    DRY_RUN=1
elif (( $# == 0 )); then
    TASK_ID="${SLURM_ARRAY_TASK_ID:?Use --list-grid or --dry-run TASK_ID outside a Slurm array}"
else
    echo "Usage: $0 [--list-grid | --dry-run TASK_ID]" >&2
    exit 2
fi
select_task "$TASK_ID"
DRIVER="$PACKAGE_DIR/simulations/section_3_2_mfpca_eigenfunctions/simulate_and_fit_mfpca_dgm.py"
CASE_LOG_DIR="$LOG_ROOT/$CASE_NAME"
ATTEMPT_ID="${SLURM_JOB_ID:-manual}_${SLURM_RESTART_COUNT:-0}"
TASK_LOG="$CASE_LOG_DIR/task_${ATTEMPT_ID}.log"
SIMULATION_CMD=(
    "$PYTHON_BIN" "$DRIVER"
    --n "$N_PARTICIPANTS" --J "$J_SURVEYS" --p "$N_FEATURES" --R "$R_TRUE"
    --rate "$RATE" --snr "$SNR" --sigma2 "$SIGMA2"
    --seed "$SEED" --fit_seed "$SEED" --basis_seed "$BASIS_SEED" --jitter_half_width "$WINDOW_HALF_WIDTH"
    --methods "${METHODS[@]}" --hppca_ranks "${HPPCA_RANKS[@]}" --ppca_rank "$PPCA_RANK"
    --mfpca_rank "$MFPCA_RANK" --ncomp_uni "$MFPCA_UNIVARIATE_RANK" --mfpca_extra_ranks "${MFPCA_EXTRA_RANKS[@]}"
    --lfm_rank "$LFM_L" --lfm_basis_size "$LFM_BASIS_SIZE" --lfm_pve "$LFM_PVE"
    --lfm_search_length "$LFM_SEARCH_LENGTH" --lfm_max_iter "$LFM_MAX_ITER" --lfm_tolerance "$LFM_TOLERANCE"
    --lfm_rscript "$RSCRIPT_BIN" --lfm_r_library "$R_LIBRARY"
    --iter "$ITERS" --tolerance "$TOLERANCE" --n_cpus "$N_CPUS" --diagnostic_every 100
    --discard-data-after-success --savepath "$RESULTS_ROOT"
)
if (( DRY_RUN )); then
    printf 'Task %s/%s: %s\n' "$TASK_ID" "$TOTAL_TASKS" "$CASE_NAME"
    printf 'Methods: %s; HPPCA rank splits: %s\n' "${METHODS[*]}" "${HPPCA_RANKS[*]}"
    printf 'True KL rank=%s; average integrated SNR=%s; sigma2=%s; fitted mFPCA rank=%s; ncomp_uni=%s\n' \
        "$R_TRUE" "$SNR" "$SIGMA2" "$MFPCA_RANK" "$MFPCA_UNIVARIATE_RANK"
    printf 'Fixed L=%s; spline q=%s; PVE=%s; irregular windows h=%s; CPUs=%s\n' \
        "$LFM_L" "$LFM_BASIS_SIZE" "$LFM_PVE" "$WINDOW_HALF_WIDTH" "$N_CPUS"
    printf 'Command: '
    printf '%q ' "${SIMULATION_CMD[@]}"
    printf '\nOutputs: %s/<case>/\nDetailed logs: %s\n' "$RESULTS_ROOT" "$CASE_LOG_DIR"
    exit 0
fi

mkdir -p "$CASE_LOG_DIR"
printf 'Detailed task log: %s\n' "$TASK_LOG"
exec >> "$TASK_LOG" 2>&1
# Node-local per-task temporary directory for generated inputs and the
# Python<->R exchange files. Removed at task end, including on error/TERM.
TASK_TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/hppca-task-${SLURM_JOB_ID:-manual}-${TASK_ID}.XXXXXX")"
export TMPDIR="$TASK_TMPDIR"
log_exit() {
    local status=$?
    trap - EXIT
    if [[ -n "${TASK_TMPDIR:-}" && -d "$TASK_TMPDIR" ]]; then rm -rf -- "$TASK_TMPDIR"; fi
    printf 'Finished: %s; exit_status=%s\n' "$(date -Is)" "$status"
    exit "$status"
}
trap log_exit EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
printf 'Started: %s; host=%s; job=%s; array_task=%s\n' \
    "$(date -Is)" "$(hostname)" "${SLURM_JOB_ID:-manual}" "$TASK_ID"
cp -- "${BASH_SOURCE[0]}" "$CASE_LOG_DIR/driver_${ATTEMPT_ID}.sh"
if [[ "${SLURM_CPUS_PER_TASK:-$N_CPUS}" != "$N_CPUS" ]]; then
    echo "CPU allocation must match N_CPUS=$N_CPUS for comparable timing." >&2
    exit 2
fi
if [[ ! -x "$PYTHON_BIN" || ! -x "$RSCRIPT_BIN" || ! -f "$DRIVER" || ! -d "$R_LIBRARY" ]]; then
    echo "Missing Python/R executable, simulation driver, or private R library." >&2
    exit 2
fi
export PYTHONPATH="$PACKAGE_DIR/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/hppca-mfpca-dgm-mpl-${SLURM_JOB_ID:-manual}-${TASK_ID}"
mkdir -p "$MPLCONFIGDIR"
printf 'Task %s/%s: %s\nCommand: ' "$TASK_ID" "$TOTAL_TASKS" "$CASE_NAME"
printf '%q ' "${SIMULATION_CMD[@]}"
printf '\nDriver stdout/stderr: %s\n' "$CASE_LOG_DIR/mfpca_dgm_${ATTEMPT_ID}.log"
/usr/bin/time -v -a -o "$CASE_LOG_DIR/process_time_${ATTEMPT_ID}.log" \
    "${SIMULATION_CMD[@]}" >> "$CASE_LOG_DIR/mfpca_dgm_${ATTEMPT_ID}.log" 2>&1
printf 'Completed %s; results under %s.\n' "$CASE_NAME" "$RESULTS_ROOT"
