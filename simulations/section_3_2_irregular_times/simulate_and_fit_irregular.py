"""Visit-window simulation: one shared dataset, then the five existing methods.

No Slurm submission is performed. Use --describe-design or --generate-only
to inspect the design before fitting. See README.md for the statistical scope.
"""
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
SIMULATIONS = HERE.parent
PACKAGE = SIMULATIONS.parent
sys.path[:0] = [str(SIMULATIONS), str(PACKAGE/"src")]
from section_3_2_irregular_times.time_design import (
    file_digest, generate_dataset, load_dataset, visit_windows,
)
from simulation_utils import environment_record, json_value, write_json, dataset_digest

METHODS = ("HPPCA", "PPCA_iid", "mFPCA_covariance", "mFPCA_inner-product", "LFM_mFACEs")


@contextmanager
def math_threads(count):
    """One math thread per HPPCA worker, or count threads for a comparator."""
    from threadpoolctl import threadpool_limits
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    previous = {name:os.environ.get(name) for name in names}
    for name in names:
        os.environ[name] = str(count)
    try:
        with threadpool_limits(limits=count):
            yield
    finally:
        for name,value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def data_settings(args):
    return dict(n=args.n, J=args.J, p=args.p, d1=args.d1, d2=args.d2, rate=args.rate,
                sigma2=args.truesigma2, ell=args.ell_true, seed=args.seed,
                jitter_half_width=args.jitter_half_width)


def settings_from_bundle(data):
    return dict(n=int(data["n"]), J=int(data["J"]), p=int(data["p"]),
                d1=int(data["d1"]), d2=int(data["d2"]), rate=float(data["rate"]),
                sigma2=float(data["sigma2_true"]), ell=float(data["ell_true_vec"][0]),
                seed=int(data["seed"]), jitter_half_width=float(data["jitter_half_width"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--J", type=int, default=5)
    ap.add_argument("--p", type=int, default=50)
    ap.add_argument("--d1", type=int, default=2)
    ap.add_argument("--d2", type=int, default=2)
    ap.add_argument("--rate", type=float, default=.1)
    ap.add_argument("--truesigma2", type=float, default=.25)
    ap.add_argument("--ell_true", type=float, default=10.)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--jitter-half-width", "--jitter_half_width", dest="jitter_half_width", type=float, default=4.,
                    help="Uniform visit-window half width in the original time units; 0 gives regular times; require <5.")
    ap.add_argument("--savepath", type=Path, default=Path("sim_results/irregular_times"))
    ap.add_argument("--dataset_npz", type=Path, help="Use an existing visit-window bundle; its metadata determines the data settings.")
    ap.add_argument("--describe-design", action="store_true", help="Print window bounds and settings; no files or fits.")
    ap.add_argument("--generate-only", action="store_true", help="Save/validate data and times, then stop before fitting.")
    ap.add_argument("--discard-data-after-success", action="store_true",
                    help="Delete this run's generated dataset.npz and visit_times.csv after all five methods complete; keep inputs on failure and keep results/provenance.")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--iter", type=int, default=50000)
    ap.add_argument("--tolerance", type=float, default=1e-4)
    ap.add_argument("--init_method", choices=("algo1", "algo2_cs", "random"), default="algo1")
    ap.add_argument("--irregular_init", choices=("visit_windows", "actual_times"), default="visit_windows",
                    help="Use nominal windows only for initialization, or the expensive native union-time initializer.")
    ap.add_argument("--diagnostic_every", type=int, default=100)
    ap.add_argument("--n_cpus", type=int, default=3)
    ap.add_argument("--fit_seed", type=int)
    ap.add_argument("--overwrite", action="store_true", help="Explicitly refit requested methods; saved generating data remain unchanged.")
    ap.add_argument("--lfm_rank", type=int, help="Fixed L; defaults to the prespecified d1+d2, with no CV.")
    ap.add_argument("--lfm_basis_size", type=int, help="Defaults to J (5/10) to keep the same basis dimension as 0_4.")
    ap.add_argument("--lfm_pve", type=float, default=.95)
    ap.add_argument("--lfm_search_length", type=int, default=14)
    ap.add_argument("--lfm_max_iter", type=int, default=300)
    ap.add_argument("--lfm_tolerance", type=float, default=1e-6)
    ap.add_argument("--lfm_rscript", default=os.environ.get("HPPCA_RSCRIPT", "Rscript"))
    ap.add_argument("--lfm_r_library", default=os.environ.get("HPPCA_R_LIBRARY", ""))
    args = ap.parse_args(argv)
    if args.discard_data_after_success:
        if args.dataset_npz is not None or args.generate_only:
            ap.error("--discard-data-after-success requires locally generated data and fitting; supplied input files are never deleted")
        if set(args.methods) != set(METHODS):
            ap.error("--discard-data-after-success requires all five methods; omit it for a partial-method run")
    supplied = load_dataset(args.dataset_npz) if args.dataset_npz else None
    settings = settings_from_bundle(supplied) if supplied is not None else data_settings(args)
    nominal, lower, upper = visit_windows(settings["J"], settings["jitter_half_width"])
    if args.describe_design:
        print(json.dumps(dict(settings=settings, planned_visit_count="fixed_J",
            nominal_times=nominal.tolist(), window_lower=lower.tolist(), window_upper=upper.tolist(),
            time_sampling="independent uniform by subject and visit; independent of severity and missingness",
            missing_mechanism="entry-wise MCAR, separately generated"), indent=2))
        return
    if args.n_cpus < 1 or args.iter < 1 or args.tolerance <= 0 or args.diagnostic_every < 0:
        ap.error("Invalid CPU count, HPPCA iterations/tolerance or diagnostic interval")
    rank = settings["d1"]+settings["d2"] if args.lfm_rank is None else args.lfm_rank
    basis_size = settings["J"] if args.lfm_basis_size is None else args.lfm_basis_size
    fit_seed = settings["seed"] if args.fit_seed is None else args.fit_seed
    if not args.generate_only:
        if "PPCA_iid" in args.methods and settings["p"] <= settings["d1"]+settings["d2"]:
            ap.error("PPCA comparison requires p>d1+d2")
        if "LFM_mFACEs" in args.methods:
            if not 0 <= rank <= (settings["p"]-1)//2 or basis_size < 4:
                ap.error("LFM requires 0<=L<=floor((p-1)/2) and spline basis size>=4")
            if not 0 < args.lfm_pve <= 1 or args.lfm_max_iter < 1 or args.lfm_tolerance <= 0 or args.lfm_search_length < 2:
                ap.error("Invalid LFM fitting settings")
    identity = hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:12]
    case = (f"window_rbf_n{settings['n']}_J{settings['J']}_p{settings['p']}_"
            f"d{settings['d1']}x{settings['d2']}_r{settings['rate']:g}_"
            f"h{settings['jitter_half_width']:g}_sd{settings['seed']}_{identity}")
    output = args.savepath.resolve()/case
    output.mkdir(parents=True, exist_ok=True)
    # A case has one writer. Fits can be added later with --methods without
    # regenerating its data or rerunning matching completed requested methods.
    # Generated inputs (dataset.npz, visit_times.csv) live only in node-local
    # temporary storage ($TMPDIR or /tmp), shared by the stages of this task and
    # removed when the task ends, including on error. Never written to results.
    with (output/".case.lock").open("a") as lock, tempfile.TemporaryDirectory(prefix="hppca_inputs_") as scratch:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scratch = Path(scratch)
        dataset_path = args.dataset_npz.resolve() if args.dataset_npz else scratch/"dataset.npz"
        meta_path = output/"dataset_manifest.json"
        generator_hash = file_digest(HERE/"time_design.py")
        previous_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        # Inputs are regenerated from the seed each attempt. Require the original
        # generator/settings before recreating it for cached fits.
        if supplied is None and previous_meta:
            if previous_meta["settings"] != settings or previous_meta["generator_sha256"] != generator_hash:
                raise FileExistsError("Existing data have different settings/generator; explicitly reuse with --dataset_npz or use another output root")
        started = time.perf_counter()
        retained = output/"dataset.npz"
        if supplied is not None:
            data = supplied
            generation_seconds = 0.
        elif previous_meta and retained.is_file() and not retained.is_symlink():
            # An unfinished case kept its input from an earlier attempt. Read it
            # (never modified or deleted) so partial fits stay on identical data.
            data = load_dataset(retained)
            if dataset_digest(data["Y_obs"], data["survey_times"]) != previous_meta["dataset_hash"]:
                raise ValueError("Retained dataset.npz does not match the recorded dataset_hash")
            generation_seconds = previous_meta["data_generation_seconds"]
            dataset_path = retained
        else:
            data = generate_dataset(**settings)
            generation_seconds = time.perf_counter()-started
            # Compare CONTENT (dataset_hash), not npz file bytes, which embed write times.
            if previous_meta and dataset_digest(data["Y_obs"], data["survey_times"]) != previous_meta["dataset_hash"]:
                raise ValueError("Regenerated input differs from the original dataset_hash; existing fits will not be reused")
            np.savez_compressed(dataset_path, **data)
        dataset_hash = dataset_digest(data["Y_obs"], data["survey_times"])
        generation_source = generator_hash if supplied is None else previous_meta.get("generator_sha256")
        meta = dict(settings=settings, generator_sha256=generation_source,
                    validation_source_sha256=generator_hash,
                    dataset_path=str(dataset_path), dataset_sha256=file_digest(dataset_path),
                    dataset_hash=dataset_hash, data_generation_seconds=generation_seconds,
                    supplied_dataset=args.dataset_npz is not None,
                    time_design=str(data["time_design"]), missing_mechanism=str(data["missing_mechanism"]),
                    rng_scheme=str(data.get("rng_scheme", "unspecified_external")),
                    data_retention=("supplied_by_caller" if supplied is not None else
                                    "not_saved_node_local_temp_regenerate_from_seed"),
                    dataset_state=("supplied" if supplied is not None else
                                   "retained_from_earlier_attempt" if dataset_path == retained else
                                   "node_local_temporary"),
                    code_revision="storage_fix_20261116",
                    planned_visit_count="fixed_J", realized_missing_rate=float((~data["observed_mask"]).mean()))
        if meta_path.exists() and json.loads(meta_path.read_text())["dataset_hash"] != meta["dataset_hash"]:
            raise FileExistsError("This output case already belongs to a different dataset")
        write_json(meta_path, meta)
        with (scratch/"visit_times.csv").open("w",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["subject_id", "planned_visits", "observed_visits", *[f"time_{j+1}" for j in range(settings["J"])]])
            for i,times in enumerate(data["survey_times"]):
                writer.writerow([i, settings["J"], int(data["observed_mask"][i].any(axis=1).sum()), *times])
        print(f"Dataset: {dataset_path}\nTimes: {scratch/'visit_times.csv'} (temporary)", flush=True)
        if args.generate_only:
            return
        attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        logs = output/"logs"
        logs.mkdir(exist_ok=True)
        manifest_path = output/f"run_{attempt}.json"
        record = dict(status="started", settings=json_value(vars(args)), data=meta, fixed_L=rank,
                      lfm_basis_size=basis_size, fit_seed=fit_seed, methods=args.methods,
                      resource_budget=dict(cpus=args.n_cpus, hppca_math_threads_per_worker=1,
                                           comparator_math_threads=args.n_cpus),
                      environment=environment_record([Path(__file__), HERE/"time_design.py"]), stages=[])
        write_json(manifest_path, record)
        if "LFM_mFACEs" in args.methods:
            sys.path.insert(0, str(SIMULATIONS/"section_3_2_method_comparison"))
            from lfm_mfaces import check_lfm_environment
            try:
                record["r_environment"] = check_lfm_environment(args.lfm_rscript, args.lfm_r_library)
            except Exception:
                record.update(status="failed_preflight", traceback=traceback.format_exc())
                write_json(manifest_path, record)
                raise
        failures = []

        def run_stage(name, command_args, count, callback):
            log = logs/f"{name}_{attempt}.log"
            stage = dict(name=name, arguments=command_args, log=str(log), status="running")
            record["stages"].append(stage)
            write_json(manifest_path, record)
            print(f"Running {name}; log={log}", flush=True)
            try:
                with log.open("a",buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream), math_threads(count):
                    print(f"Started {datetime.now(timezone.utc).isoformat()}; arguments={command_args}")
                    callback(command_args)
                    print(f"Finished {datetime.now(timezone.utc).isoformat()}; exit_status=0")
                stage["status"] = "completed"
            except Exception:
                stage.update(status="failed", traceback=traceback.format_exc())
                with log.open("a") as stream:
                    stream.write(stage["traceback"]+"\nexit_status=1\n")
                failures.append(name)
            write_json(manifest_path, record)

        run_tag = f"irregular_h{settings['jitter_half_width']:g}".replace(".","p")
        if "HPPCA" in args.methods:
            from section_3_1_3_4_hppca.simulate_and_fit_hppca import main as hppca_main
            hargs = ["--dataset_npz",str(dataset_path),"--savepath",str(output/"hppca"),
                "--iter",str(args.iter),"--tolerance",str(args.tolerance),"--init_method",args.init_method,
                "--irregular_init",args.irregular_init,
                "--n_cpus",str(args.n_cpus),"--fit_seed",str(fit_seed),"--run_tag",run_tag,
                "--diagnostic_every",str(args.diagnostic_every),"--overwrite" if args.overwrite else "--resume"]
            run_stage("hppca", hargs, 1, hppca_main)
        comparators = [method for method in args.methods if method != "HPPCA"]
        if comparators:
            from section_3_2_method_comparison.simulate_and_fit_comparison_models import main as comparison_main
            cargs = ["--dataset_npz",str(dataset_path),"--savepath",str(output/"comparison"),
                "--methods",*comparators,"--fit_seed",str(fit_seed),"--ncomp_uni",str(settings["J"]),
                "--run_tag",run_tag,"--lfm_rank",str(rank),"--lfm_basis_size",str(basis_size),
                "--lfm_pve",str(args.lfm_pve),"--lfm_max_iter",str(args.lfm_max_iter),
                "--lfm_tolerance",str(args.lfm_tolerance),"--lfm_search_length",str(args.lfm_search_length),
                "--lfm_rscript",args.lfm_rscript,"--lfm_r_library",args.lfm_r_library]
            if args.overwrite:
                cargs.append("--overwrite")
            run_stage("comparison", cargs, args.n_cpus, comparison_main)
        record.update(status="failed" if failures else "completed", failed_stages=failures,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(manifest_path, record)
        if failures:
            raise RuntimeError(f"Failed stages recorded with logs: {', '.join(failures)}")
        if args.discard_data_after_success:
            # Generated inputs were never written to the results directory; the
            # temporary directory is removed when this block exits. Nothing in
            # the results directory is deleted here.
            meta.update(dataset_state="temporary_inputs_removed_at_task_end")
            write_json(meta_path, meta)
            write_json(manifest_path, record)
            print("All five methods completed; temporary inputs are removed at exit. Results and provenance retained.", flush=True)
        print(f"Run record: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
