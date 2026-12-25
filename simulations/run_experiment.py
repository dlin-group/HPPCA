#!/usr/bin/env python
"""One entry point per simulation figure/table of the revised paper: list, run one task, or run all tasks.

    python simulations/run_experiment.py --list-experiments
    python simulations/run_experiment.py s7 --list
    python simulations/run_experiment.py s7 --task 1              # one task (e.g. SLURM_ARRAY_TASK_ID)
    python simulations/run_experiment.py s7 --all --small         # small-scale end-to-end check

Every task is one replicate (seed) of one cell, so a batch system can run tasks in parallel: pass the task index
with --task, or leave it out and the index is read from SLURM_ARRAY_TASK_ID. The seeds are those of the paper
(seeds.csv lists them per experiment). --small sets HPPCA_SMALL=1 (n=200, p=20, at most 300 EM iterations),
keeps the first two seeds and the first cell of each experiment; it checks that the pipeline runs, and its numbers
are not those of the paper. Results go to <out>/<experiment>/ (default sim_results/).

LFM (s5, s6c, and the comparison experiments) needs R with the pinned mfaces library; pass --rscript and --r_library
(see simulations/method_comparison/LFM_mFACEs.md).

s4 and s4info evaluate the archived Section 3.1 fits and need HPPCA_REFERENCE_DIR (see README.md). Before the
first task, s2 and cov2 run s2_missingness_calibrate.py, cov2 writes the fixed truth (coverage_step2_case.py
--make-truth) and matern runs matern_fig1_calibrate.py, unless their output exists. With a batch system, run one
task first (or the calibration commands in README.md) so that the array does not start them in parallel.
Summaries that only read saved results (coverage_step2_summarize.py, s3b_diag_table.py, s4_stopping_rules.py, ...)
are listed in README.md.
"""
import argparse, itertools, os, shlex, subprocess, sys
from pathlib import Path

SIM = Path(__file__).resolve().parent
DRIVER = SIM/"hppca_regular"/"simulate_and_fit_hppca.py"
IRREG = SIM/"irregular_times"/"simulate_and_fit_irregular.py"


def grid(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


def seeds(k):
    return list(range(1, k+1))


def s2(t, a):
    return [str(SIM/"missingness"/"s2_missingness_case.py"), "--mech", t["mech"], "--J", t["J"], "--rate", t["rate"], "--seed", t["seed"],
            "--calibration", str(a.out/"s2_calibration"/"calibration.json"), "--savepath", str(a.out/"s2"), "--n_cpus", a.n_cpus]


def s3(t, a):
    return [str(SIM/"ordinal_and_noise"/"s3_ordinal_hetero_case.py"), "--scen", t["scen"], "--J", t["J"], "--rate", t["rate"], "--seed", t["seed"],
            "--savepath", str(a.out/"s3"), "--n_cpus", a.n_cpus]


def s4(t, a):
    start = ["--start", "algo2_cs"] if t["start"] == 0 else ["--start", "random", "--fit_seed", t["start"]]
    return [str(SIM/"starting_values_and_stopping"/"s4_multistart_case.py"), "--cell", t["cell"], "--seed", t["seed"], *start, "--savepath", str(a.out/"s4"), "--n_cpus", a.n_cpus]


def lfm_args(a):
    return (["--lfm_rscript", a.rscript] if a.rscript else []) + (["--lfm_r_library", a.r_library] if a.r_library else [])


S5_METHODS = ["HPPCA", "PPCA_iid", "mFPCA_covariance", "mFPCA_inner-product", "LFM_mFACEs"]


def s5(t, a, methods=S5_METHODS, folder="s5"):
    return [str(IRREG), "--n", t["n"], "--J", "5", "--p", "50", "--d1", "2", "--d2", "2", "--rate", "0.3", "--truesigma2", "0.25",
            "--ell_true", "10", "--jitter-half-width", "4", "--seed", t["seed"], "--fit_seed", t["seed"],
            "--methods", *methods, *(["--discard-data-after-success"] if len(methods) == len(S5_METHODS) else []),   # all five methods only
            "--init_method", "algo1", "--irregular_init", "visit_windows", "--iter", "50000", "--tolerance", "1e-4", "--n_cpus", a.n_cpus,
            "--diagnostic_every", "100", "--lfm_rank", "4", "--lfm_pve", "0.95", "--lfm_basis_size", "5", "--lfm_search_length", "14",
            "--lfm_max_iter", "300", "--lfm_tolerance", "1e-6", *lfm_args(a), "--savepath", str(a.out/folder/f"n{t['n']}")]


def s5_hppca(t, a):
    """HPPCA only, seeds 11-100 (with s5 seeds 1-10: 100 replicates at n = 250, 500, 2000 in Web Figure 4)."""
    return s5(t, a, methods=["HPPCA"], folder="s5_hppca")


def s6a(t, a):
    """Dataset once with dimension-specific ell, then fitted with multi- and single-ell kernels; summary per case."""
    J, d, ell = (5, 2, ["5", "20"]) if t["panel"] == "J5" else (10, 4, ["5", "10", "20", "30"])
    case = f"ell{'_'.join(ell)}_J{J}_d{d}_r{t['rate']}_sd{t['seed']}"
    out = a.out/"s6a"/case
    py = shlex.quote(sys.executable)
    npz = '"$TMP/dataset.npz"'
    lines = ['set -euo pipefail', 'TMP=$(mktemp -d); trap \'rm -rf -- "$TMP"\' EXIT',
             f"{py} {shlex.quote(str(DRIVER))} --n {os.environ.get('_N', '1000')} --J {J} --p {os.environ.get('_P', '50')} --d1 {d} --d2 {d} "
             f"--rate {t['rate']} --truesigma2 0.25 --kernel_method gp_rbf_multi_ell --ell_true {' '.join(ell)} --seed {t['seed']} "
             f"--savepath \"$TMP\" --write_dataset_only {npz}"]
    for fit in ("gp_rbf_multi_ell", "gp_rbf_single_ell"):
        lines.append(f"{py} {shlex.quote(str(DRIVER))} --dataset_npz {npz} --fit_kernel {fit} --init_method algo1 "
                     f"--iter {os.environ.get('_ITER', '50000')} --tolerance 1e-4 --fit_seed {t['seed']} --n_cpus {a.n_cpus} "
                     f"--diagnostic_every 100 --run_tag S6a --resume --savepath {shlex.quote(str(out/fit))}")
    lines.append(f"{py} {shlex.quote(str(SIM/'ordinal_and_noise'/'s6a_multiell_post.py'))} {npz} {shlex.quote(str(out))}")
    return ["bash", "-c", "\n".join(lines)]


def s6c(t, a):
    extra = ["--rho", t["rho"]] if t["kind"] == "ar1" else []
    return [str(SIM/"ar_dynamics"/"s6c_ar_lfm_case.py"), "--kind", t["kind"], "--J", t["J"], "--rate", t["rate"], "--seed", t["seed"], *extra,
            "--out", str(a.out/"s6c"/t["kind"]), "--rscript", a.rscript or "Rscript", "--r_library", a.r_library or ""]


def s7(t, a):
    return [str(SIM/"dimension_selection"/"s7_dimselect_case.py"), "--seed", t["seed"], "--d1", t["d1"], "--d2", t["d2"], "--rate", "0.3",
            "--holdout", "0.1", "--out", str(a.out/"s7"), "--n_cpus", a.n_cpus]


def cov2(t, a):
    return [str(SIM/"interval_coverage"/"coverage_step2_case.py"), "--rep", t["rep"], "--scenario", t["scenario"], "--out", str(a.out/"coverage"/"step2"),
            "--calibration", str(a.out/"s2_calibration"/"calibration.json"), "--n_cpus", "1"]


def s3bdiag(t, a):
    return [str(SIM/"ordinal_and_noise"/"s3b_diag_case.py"), "--J", t["J"], "--rate", t["rate"], "--seed", t["seed"], "--savepath", str(a.out/"s3b_diag"),
            "--n_cpus", a.n_cpus]


def matern(t, a):
    return [str(SIM/"missingness"/"matern_fig1_case.py"), "--mech", t["mech"], "--J", t["J"], "--rate", t["rate"], "--seed", t["seed"],
            "--calibration", str(a.out/"matern_fig1_calibration"/"calibration.json"), "--savepath", str(a.out/"matern_fig1"),
            "--n_cpus", a.n_cpus]


def s4info(t, a):
    return [str(SIM/"starting_values_and_stopping"/"s4_information_matrix.py"), "--seed", t["seed"], "--out", str(a.out/"s4_information")]


S7_CANDIDATES = [(d1, d2) for d1 in (1, 2, 3) for d2 in (1, 2, 3)] + [(0, 4)]
EXPERIMENTS = {
    # name: (paper item, task list, command builder)
    "s2": ("Figure 1, Web Appendix E.1, Web Figures 1-2 (missingness mechanisms); calibration runs first if needed",
           grid(mech=["C2", "M1", "M2", "M3"], rate=[0.3, 0.5], J=[5, 10], seed=seeds(100)), s2),
    "matern": ("Web Appendix E.1, Web Figure 3 (Figure 1 with the Matern-5/2 kernel; C2 and M1 masks)",
               grid(mech=["C2", "M1"], rate=[0.3, 0.5], J=[5, 10], seed=seeds(100)), matern),
    "s3": ("Web Appendix E.4, Web Table 2 (ordinal outcomes and item-specific residual variances)",
           grid(scen=["S3a_sym", "S3a_asym", "S3b"], rate=[0.1, 0.3, 0.5], J=[5, 10], seed=seeds(100)), s3),
    "s3bdiag": ("Web Appendices C.4 and E.5, Web Table 3 panel B (S3b data, isotropic and diagonal noise)",
                grid(rate=[0.1, 0.3, 0.5], J=[5, 10], seed=seeds(100)), s3bdiag),
    "cov2": ("Table 1, Web Appendix E.3, Web Table 1 (coverage, step 2: fixed loadings, 500 replicates per scenario)",
             grid(scenario=["gauss", "mix", "mar", "mnar_lat", "mnar_self"], rep=seeds(500)), cov2),
    "s4": ("Web Appendix E.12 (multiple starts; the Initializer-1 start is the Section 3.1 fit)",
           grid(cell=["reg_J5", "reg_J10", "irr_J5"], seed=seeds(20), start=list(range(0, 11))), s4),
    "s4info": ("Web Appendix E.12 (observed information at the archived Section 3.1 fits)", grid(seed=seeds(5)), s4info),
    "s5": ("Web Appendices E.2 and F.3, Web Figure 4, Web Table 13 (sample size; run time and memory against n)",
           grid(n=[250, 500, 1000, 2000, 4000], seed=seeds(10)), s5),
    "s5_hppca": ("Web Appendix E.2, Web Figure 4 (HPPCA seeds 11-100; n = 1000 is the Section 3.2 irregular p = 50 cell)",
                 grid(n=[250, 500, 2000], seed=list(range(11, 101))), s5_hppca),
    "s6a": ("Web Appendix E.5, Web Table 3 panel A (dimension-specific length-scales)",
            grid(panel=["J5", "J10"], rate=[0.1, 0.3, 0.5], seed=seeds(100)), s6a),
    "s6c": ("Figure 2, Web Appendix E.8 (LFM on the AR(1)/AR(2) data)",
            grid(kind=["ar1"], J=[5, 10], rho=[0.3, 0.6, 0.95], rate=[0.1, 0.3, 0.5], seed=seeds(100)) +
            grid(kind=["ar2"], J=[5, 10], rho=["NA"], rate=[0.1, 0.3, 0.5], seed=seeds(100)), s6c),
    "s7": ("Section 2.2, Web Appendix E.14, Web Table 11 (choice of d1 and d2)",
           [dict(seed=s, d1=d1, d2=d2) for s in seeds(20) for d1, d2 in S7_CANDIDATES], s7),
}


def small_tasks(tasks):
    """First two seeds of the first cell (all candidates for s7, all starts for s4)."""
    first = {k: v for k, v in tasks[0].items() if k not in ("seed", "rep", "d1", "d2", "start")}
    s0 = tasks[0].get("seed", tasks[0].get("rep"))
    keep = [t for t in tasks if all(t[k] == v for k, v in first.items()) and t.get("seed", t.get("rep")) in (s0, s0+1)]
    return keep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", nargs="?", choices=sorted(EXPERIMENTS))
    ap.add_argument("--list-experiments", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the task table of the experiment")
    ap.add_argument("--task", type=int, help="1-based task index (default: SLURM_ARRAY_TASK_ID)")
    ap.add_argument("--all", action="store_true", help="run every task sequentially")
    ap.add_argument("--small", action="store_true", help="small-scale mode (see above)")
    ap.add_argument("--dry-run", action="store_true", help="print the command instead of running it")
    ap.add_argument("--out", type=Path, default=Path("sim_results"))
    ap.add_argument("--n_cpus", default=os.environ.get("SLURM_CPUS_PER_TASK", "3"))
    ap.add_argument("--rscript", default=None)
    ap.add_argument("--r_library", default=None)
    a = ap.parse_args()
    if a.list_experiments or not a.experiment:
        for k, (desc, tasks, _) in EXPERIMENTS.items():
            print(f"{k:9s} {len(tasks):5d} tasks  {desc}")
        return
    desc, tasks, build = EXPERIMENTS[a.experiment]
    if a.small:
        os.environ.update(HPPCA_SMALL="1", _N="200", _P="20", _ITER="300")
        tasks = small_tasks(tasks)
    if a.list:
        print("task\t" + "\t".join(tasks[0]))
        for i, t in enumerate(tasks, 1):
            print(f"{i}\t" + "\t".join(str(v) for v in t.values()))
        return
    if a.all:
        todo = range(1, len(tasks)+1)
    else:
        k = a.task or int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
        if not 1 <= k <= len(tasks):
            sys.exit(f"task must be in 1..{len(tasks)} (got {k}); use --list")
        todo = [k]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(SIM.parent/"src"), os.environ.get("PYTHONPATH")])))
    if a.experiment in ("s2", "cov2") and not (a.out/"s2_calibration"/"calibration.json").exists() and not a.dry_run:
        subprocess.run([sys.executable, str(SIM/"missingness"/"s2_missingness_calibrate.py"), str(a.out/"s2_calibration")], check=True, env=env)
    if a.experiment == "matern" and not (a.out/"matern_fig1_calibration"/"calibration.json").exists() and not a.dry_run:
        subprocess.run([sys.executable, str(SIM/"missingness"/"matern_fig1_calibrate.py"), str(a.out/"matern_fig1_calibration")], check=True, env=env)
    if a.experiment == "cov2" and not (a.out/"coverage"/"step2"/"truth.npz").exists() and not a.dry_run:
        subprocess.run([sys.executable, str(SIM/"interval_coverage"/"coverage_step2_case.py"), "--make-truth", "--out", str(a.out/"coverage"/"step2")],
                       check=True, env=env)
    for k in todo:
        cmd = [str(c) for c in build(tasks[k-1], a)]
        if cmd[0] != "bash":
            cmd = [sys.executable, *cmd]
        if a.small and a.experiment in ("s5", "s5_hppca"):
            cmd[cmd.index("--n")+1] = "200"; cmd[cmd.index("--p")+1] = "20"; cmd[cmd.index("--iter")+1] = "300"
        print(f"[{a.experiment} task {k}/{len(tasks)}] {tasks[k-1]}", flush=True)
        if a.dry_run:
            print(" ".join(shlex.quote(c) for c in cmd)); continue
        subprocess.run(cmd, check=True, env=env)


if __name__ == "__main__":
    main()
