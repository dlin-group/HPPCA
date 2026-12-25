#!/usr/bin/env bash
# Portable driver (revision 2026): no machine-specific paths. Results go under $HPPCA_PROJECT_DIR (default: the
# current directory)/sim_results. Set PYTHON, HPPCA_RSCRIPT and HPPCA_R_LIBRARY as needed (LFM needs R + mfaces).
# Small-scale mode: HPPCA_SMALL=1 (n=200, p=20, at most 300 EM iterations, 2 replicates).
# Run one task with SLURM_ARRAY_TASK_ID=<k> bash <this script>, or submit as a Slurm array; --list-grid prints the tasks.
# Paper (revised version): Section 3.1, Figure 1 and Web Figure 3 (entry-wise MCAR), Web Table 5 (regular visits); fits reused in Web Appendices E.12-E.13.
if [[ "${HPPCA_SMALL:-0}" == 1 ]]; then : "${HPPCA_N:=200}" "${HPPCA_P:=20}" "${HPPCA_ITER:=300}" "${HPPCA_NREP:=2}"; fi

# 3 kernels x 6 missing rates x 2 paired panels x 100 replicates = 3600 cases.
# Each case runs HPPCA, PPCA and both mFPCA methods on one saved dataset.
# Inspect without fitting: bash simulations/drivers/hppca_regular.sh --list-grid
# Inspect one case:        bash simulations/drivers/hppca_regular.sh --dry-run 1801
set -euo pipefail
PROJECT_DIR="${HPPCA_PROJECT_DIR:-$PWD}"
PACKAGE_DIR="${HPPCA_PACKAGE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
PYTHON_BIN="${PYTHON:-python}"
RESULTS_ROOT="${HPPCA_RESULTS_ROOT:-$PROJECT_DIR/sim_results/metrics_20260928_full_grid}"
LOG_ROOT="${HPPCA_LOG_ROOT:-$PROJECT_DIR/sim_log/log_metrics_20260928_full_grid}"

# Match the settings of the first-submission scripts, extending both GP kernels to BOTH panels.
KERNELS=(gp_iid gp_rbf_single_ell gp_matern52_single_ell)
RATES=(0 0.1 0.3 0.5 0.7 0.9)
J_LIST=(5 10)
D_LIST=(2 4)
N_REPLICATES=${HPPCA_NREP:-100}
N_PARTICIPANTS=${HPPCA_N:-1000}
N_FEATURES=${HPPCA_P:-50}
SIGMA2_TRUE=0.25
INIT_METHOD=algo1
ITERS=${HPPCA_ITER:-50000}
TOL=1e-4
N_CPUS=3
TOTAL_TASKS=$((${#KERNELS[@]} * ${#RATES[@]} * ${#J_LIST[@]} * N_REPLICATES))

# Ordering: panel, seed, missing rate, kernel (the fastest-changing index).
# The pair (J,d1,d2) is selected together, never crossed into invalid combinations.
select_task() {
    local selected_id="$1" index kernel_index rate_index panel_index
    if [[ ! "$selected_id" =~ ^[1-9][0-9]*$ ]] || (( selected_id > TOTAL_TASKS )); then
        echo "Task ID must be between 1 and $TOTAL_TASKS" >&2
        return 2
    fi
    index=$((selected_id - 1))
    kernel_index=$((index % ${#KERNELS[@]}))
    index=$((index / ${#KERNELS[@]}))
    rate_index=$((index % ${#RATES[@]}))
    index=$((index / ${#RATES[@]}))
    SEED=$((index % N_REPLICATES + 1))
    panel_index=$((index / N_REPLICATES))
    KERNEL_METHOD="${KERNELS[$kernel_index]}"
    RATE="${RATES[$rate_index]}"
    J_SURVEYS="${J_LIST[$panel_index]}"
    LATENT_D="${D_LIST[$panel_index]}"
    ELL_ARGS=()
    ELL_DESC=none
    if [[ "$KERNEL_METHOD" != gp_iid ]]; then
        ELL_ARGS=(--ell_true 10)
        ELL_DESC=10
    fi
    CASE_NAME="${KERNEL_METHOD}_J${J_SURVEYS}_d${LATENT_D}_r${RATE}_sd${SEED}"
}

if [[ "${1:-}" == --list-grid && $# -eq 1 ]]; then
    printf 'task_id\tkernel\tJ\td1\td2\tmissing_rate\tseed\tn\tp\tsigma2\tell\tinit\tcase_name\n'
    for ((grid_id=1; grid_id<=TOTAL_TASKS; grid_id++)); do
        select_task "$grid_id"
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$grid_id" "$KERNEL_METHOD" "$J_SURVEYS" "$LATENT_D" "$LATENT_D" \
            "$RATE" "$SEED" "$N_PARTICIPANTS" "$N_FEATURES" "$SIGMA2_TRUE" \
            "$ELL_DESC" "$INIT_METHOD" "$CASE_NAME"
    done
    exit 0
fi

DRY_RUN=0
if [[ "${1:-}" == --dry-run && $# -eq 2 ]]; then
    TASK_ID="$2"
    DRY_RUN=1
elif (( $# == 0 )); then
    TASK_ID="${SLURM_ARRAY_TASK_ID:?Submit as an array job, or use --list-grid / --dry-run TASK_ID}"
else
    echo "Usage: $0 [--list-grid | --dry-run TASK_ID]" >&2
    exit 2
fi
select_task "$TASK_ID"
ATTEMPT_ID="${SLURM_JOB_ID:-dry_run}_${SLURM_RESTART_COUNT:-0}"
HPPCA_OUT="$RESULTS_ROOT/hppca/$CASE_NAME"
COMPARISON_OUT="$RESULTS_ROOT/comparison/$CASE_NAME"
CASE_LOG_DIR="$LOG_ROOT/$CASE_NAME"
TASK_LOG="$CASE_LOG_DIR/task_${ATTEMPT_ID}.log"

HPPCA_CMD=(
    "$PYTHON_BIN" "$PACKAGE_DIR/simulations/hppca_regular/simulate_and_fit_hppca.py"
    --n "$N_PARTICIPANTS" --J "$J_SURVEYS" --p "$N_FEATURES"
    --d1 "$LATENT_D" --d2 "$LATENT_D" --rate "$RATE" --truesigma2 "$SIGMA2_TRUE"
    --kernel_method "$KERNEL_METHOD" --init_method "$INIT_METHOD"
    --iter "$ITERS" --tolerance "$TOL" --seed "$SEED" --n_cpus "$N_CPUS"
    --diagnostic_every 100 --resume --savepath "$HPPCA_OUT" "${ELL_ARGS[@]}"
)
if (( DRY_RUN )); then
    printf 'Task %s/%s: %s; ell=%s; ncomp_uni=%s\n' "$TASK_ID" "$TOTAL_TASKS" "$CASE_NAME" "$ELL_DESC" "$J_SURVEYS"
    printf 'CPU allocation: %s; HPPCA E-step workers: %s (one math thread each); comparison math thread limit: %s.\n' "$N_CPUS" "$N_CPUS" "$N_CPUS"
    printf 'HPPCA command: '
    printf '%q ' "${HPPCA_CMD[@]}"
    printf '\nThen run PPCA_iid, mFPCA_covariance and mFPCA_inner-product on the saved dataset, with --ncomp_uni %s --fit_seed %s.\n' "$J_SURVEYS" "$SEED"
    printf 'Comparison outputs: %s\n' "$COMPARISON_OUT"
    printf 'Detailed logs: %s (task, HPPCA, comparison, and process timings)\n' "$CASE_LOG_DIR"
    exit 0
fi

mkdir -p "$HPPCA_OUT" "$COMPARISON_OUT" "$CASE_LOG_DIR"
# Keep the Slurm output as a pointer; save full logs in sim_log as in the first submission.
# Job ID/restart count distinguish attempts; append also preserves any same-ID retry.
printf 'Detailed task log: %s\n' "$TASK_LOG"
exec >> "$TASK_LOG" 2>&1
log_exit() {
    local status=$?
    trap - EXIT
    printf 'Finished: %s; exit_status=%s\n' "$(date -Is)" "$status"
    exit "$status"
}
trap log_exit EXIT
printf 'Started: %s; host=%s; job=%s; array_task=%s\n' \
    "$(date -Is)" "$(hostname)" "${SLURM_JOB_ID:-manual}" "$TASK_ID"
export PYTHONPATH="$PACKAGE_DIR/src"
# HPPCA parallelizes over subjects; keep each worker single-threaded.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/hppca-metrics-mpl-${SLURM_JOB_ID:-manual}-${TASK_ID}"
mkdir -p "$MPLCONFIGDIR"

echo "Task $TASK_ID/$TOTAL_TASKS: $CASE_NAME; allocated $N_CPUS CPUs; HPPCA uses $N_CPUS E-step workers with one math thread each"
printf 'HPPCA command: '
printf '%q ' "${HPPCA_CMD[@]}"
printf '\nHPPCA stdout/stderr: %s\n' "$CASE_LOG_DIR/hppca_${ATTEMPT_ID}.log"
/usr/bin/time -v -a -o "$CASE_LOG_DIR/hppca_process_time_${ATTEMPT_ID}.log" \
    "${HPPCA_CMD[@]}" >> "$CASE_LOG_DIR/hppca_${ATTEMPT_ID}.log" 2>&1

mapfile -t DATASET_FILES < <(find "$HPPCA_OUT" -maxdepth 1 -name '*_dataset.npz' -type f)
if (( ${#DATASET_FILES[@]} != 1 )); then
    echo "Expected exactly one HPPCA dataset in $HPPCA_OUT" >&2
    exit 2
fi
COMPARISON_CMD=(
    "$PYTHON_BIN" "$PACKAGE_DIR/simulations/method_comparison/simulate_and_fit_comparison_models.py" \
    --dataset_npz "${DATASET_FILES[0]}" --ncomp_uni "$J_SURVEYS" --fit_seed "$SEED" \
    --savepath "$COMPARISON_OUT"
)
# Comparators run sequentially in one process; allow the same three-CPU budget
# through their numerical libraries, without multiplying HPPCA worker threads.
export OPENBLAS_NUM_THREADS="$N_CPUS" OMP_NUM_THREADS="$N_CPUS" MKL_NUM_THREADS="$N_CPUS" NUMEXPR_NUM_THREADS="$N_CPUS"
echo "Comparison methods run sequentially; BLAS/OpenMP/NumExpr thread limit: $N_CPUS"
printf 'Comparison command: '
printf '%q ' "${COMPARISON_CMD[@]}"
printf '\nComparison stdout/stderr: %s\n' "$CASE_LOG_DIR/comparison_${ATTEMPT_ID}.log"
/usr/bin/time -v -a -o "$CASE_LOG_DIR/comparison_process_time_${ATTEMPT_ID}.log" \
    "${COMPARISON_CMD[@]}" >> "$CASE_LOG_DIR/comparison_${ATTEMPT_ID}.log" 2>&1

echo "Completed $CASE_NAME; per-method times, models and metrics are saved in $RESULTS_ROOT"
