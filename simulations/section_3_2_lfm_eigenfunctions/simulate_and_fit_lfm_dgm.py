"""One LFM-generated dataset, all comparators, diagnostics, and saved logs.

The main comparison uses HPPCA(2,2), PPCA(4), two mFPCAs with R=4, and LFM(4).
HPPCA(1,3) is a separate sensitivity. Other mFPCA ranks are opt-in only.
This program never submits Slurm jobs.
"""
import argparse
from contextlib import redirect_stdout, redirect_stderr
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
import pandas as pd

HERE = Path(__file__).resolve().parent
SIMULATIONS = HERE.parent
PACKAGE = SIMULATIONS.parent
sys.path[:0] = [str(SIMULATIONS), str(PACKAGE/"src")]
from section_3_2_lfm_eigenfunctions.lfm_design import (
    generate_dataset, load_dataset, metadata, oracle_predict,
)
from section_3_2_irregular_times.time_design import file_digest, visit_windows
from section_3_2_irregular_times.simulate_and_fit_irregular import math_threads
from simulation_utils import environment_record, json_value, write_json, dataset_digest, prediction_metrics

METHODS = ("HPPCA", "PPCA_iid", "mFPCA_covariance", "mFPCA_inner-product", "LFM_mFACEs")


def rank_pair(text):
    try:
        pair = tuple(int(x) for x in text.split(","))
        if len(pair) != 2 or min(pair) < 1:
            raise ValueError
        return pair
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use positive d1,d2, e.g. 2,2") from exc


def source_files():
    paths = [Path(__file__), HERE/"lfm_design.py", SIMULATIONS/"simulation_utils.py",
        SIMULATIONS/"section_3_2_irregular_times/time_design.py",
        SIMULATIONS/"section_3_2_irregular_times/simulate_and_fit_irregular.py",
        SIMULATIONS/"section_3_1_3_4_hppca/simulate_and_fit_hppca.py"]
    comparison = SIMULATIONS/"section_3_2_method_comparison"
    paths += [comparison/name for name in ("simulate_and_fit_comparison_models.py",
                                          "lfm_mfaces.py", "mfaces_covariance.R", "fdapy_positive_spectrum.py")]
    paths += sorted((PACKAGE/"src/hppca").glob("*.py"))
    paths += sorted((PACKAGE/"src/hppca").glob("*.so"))
    return paths


def summarize_case(output, data, hppca_ranks, methods):
    rows = []
    if "HPPCA" in methods:
        for index, (d1, d2) in enumerate(hppca_ranks):
            for path in sorted((output/f"hppca_d{d1}x{d2}").glob("*_results.csv")):
                row = pd.read_csv(path).iloc[0].to_dict()
                row.update(method=f"HPPCA_d{d1}x{d2}", method_family="HPPCA",
                           role="primary" if index == 0 else "rank_split_sensitivity",
                           mse_missing=row["mse_missing_hppca"], mae_missing=row["mae_missing_hppca"],
                           num_missing=row["num_missing_entries"], source_file=str(path))
                rows.append(row)
    for path in sorted((output/"comparison").glob("compare_metrics_partial_*.csv")):
        for row in pd.read_csv(path).to_dict("records"):
            if row["method"] in methods:
                row.update(method_family=row["method"], role="primary", source_file=str(path))
                rows.append(row)
    for path in sorted((output/"comparison").glob("*_rank_sensitivity.csv")):
        for row in pd.read_csv(path).to_dict("records"):
            if row["method"] in methods:
                row.update(method_family=row["method"],
                           method=f"{row['method']}_rank{int(row['rank_requested'])}",
                           role="postfit_rank_sensitivity", status="completed",
                           fit_predict_seconds=np.nan, source_file=str(path))
                rows.append(row)
    oracle_path = output/"oracle_metrics.csv"
    if oracle_path.exists():
        rows += pd.read_csv(oracle_path).to_dict("records")
    for row in rows:
        row.update(metadata(data), seed=int(data["seed"]), n=int(data["n"]), J=int(data["J"]),
                   p=int(data["p"]), missing_rate=float(data["rate"]))
    pd.DataFrame(rows).to_csv(output/"metrics.csv", index=False)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name, default in (("n",1000), ("J",5), ("p",50), ("seed",1), ("L",4), ("loading_seed",20260929)):
        ap.add_argument("--"+name, type=int, default=default)
    for name, default in (("rate",.1), ("ficc",2/3), ("snr",5.), ("sigma2",.25), ("jitter_half_width",4.)):
        ap.add_argument("--"+name, type=float, default=default)
    ap.add_argument("--savepath", type=Path, default=Path("sim_results/lfm_eigenfunctions"))
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--hppca_ranks", nargs="+", type=rank_pair, default=[(2,2),(1,3)])
    ap.add_argument("--ppca_rank", type=int, default=4)
    ap.add_argument("--mfpca_rank", type=int, default=4,
                    help="Fixed whole-trajectory rank; default 4 follows the nominal latent-dimension comparison.")
    ap.add_argument("--ncomp_uni", type=int, default=10, help="The ten distinct scalar time functions in this L=4 DGM.")
    ap.add_argument("--mfpca_extra_ranks", type=int, nargs="*", default=[])
    ap.add_argument("--lfm_rank", type=int, default=4)
    ap.add_argument("--lfm_basis_size", type=int, default=15)
    ap.add_argument("--lfm_pve", type=float, default=.95)
    ap.add_argument("--lfm_search_length", type=int, default=14)
    ap.add_argument("--lfm_max_iter", type=int, default=300)
    ap.add_argument("--lfm_tolerance", type=float, default=1e-6)
    ap.add_argument("--lfm_rscript", default=os.environ.get("HPPCA_RSCRIPT", "Rscript"))
    ap.add_argument("--lfm_r_library", default=os.environ.get("HPPCA_R_LIBRARY", ""))
    ap.add_argument("--iter", type=int, default=50000)
    ap.add_argument("--tolerance", type=float, default=1e-4)
    ap.add_argument("--n_cpus", type=int, default=3)
    ap.add_argument("--fit_seed", type=int)
    ap.add_argument("--diagnostic_every", type=int, default=100)
    ap.add_argument("--generate-only", action="store_true")
    ap.add_argument("--describe-design", action="store_true")
    ap.add_argument("--discard-data-after-success", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="Explicitly refit the requested methods; never replaces generating data.")
    ap.add_argument("--allow_regenerated_hash_mismatch", action="store_true",
                    help="Opt-in (2026-11-25, approved for 0_6 tasks 1696/1698/1700/1701/1702): accept regenerated data whose "
                         "dataset_hash differs from the record (cross-CPU last-bit differences); hashes are logged. Default off.")
    args = ap.parse_args(argv)
    settings = {key:getattr(args,key) for key in ("n","J","p","rate","seed","L","ficc","snr",
                                                 "sigma2","jitter_half_width","loading_seed")}
    args.hppca_ranks = list(dict.fromkeys(args.hppca_ranks))
    if args.fit_seed is None:
        args.fit_seed = args.seed
    if args.L != 4 or args.p < 9 or args.n < 2 or args.seed < 0 or not 0 <= args.rate < 1:
        ap.error("Require L=4, p>=9, n>=2, seed>=0, 0<=rate<1")
    if (not 0 < args.ficc < 1 or min(args.snr,args.sigma2,args.tolerance,args.lfm_tolerance) <= 0
            or not np.isfinite([args.ficc,args.snr,args.sigma2,args.tolerance,args.lfm_tolerance]).all()):
        ap.error("Invalid variance/optimizer settings")
    if (min(args.iter,args.n_cpus,args.ncomp_uni,args.mfpca_rank,args.lfm_max_iter) < 1
            or args.diagnostic_every < 0 or not 1 <= args.ppca_rank < args.p
            or max(max(pair) for pair in args.hppca_ranks) > args.p
            or not 0 <= args.lfm_rank <= (args.p-1)//2 or args.lfm_basis_size < 4
            or not 0 < args.lfm_pve <= 1 or args.lfm_search_length < 2
            or any(r < 1 or r > args.mfpca_rank for r in args.mfpca_extra_ranks)):
        ap.error("Invalid fit dimensions or computational settings")
    if args.discard_data_after_success and (args.generate_only or set(args.methods) != set(METHODS)):
        ap.error("Input cleanup requires all five methods and cannot be combined with --generate-only")
    nominal, lower, upper = visit_windows(args.J, args.jitter_half_width)
    if args.describe_design:
        print(json.dumps(dict(data=settings, fitting=json_value(vars(args)), nominal=nominal.tolist(),
            windows=np.column_stack([lower,upper]).tolist(),
            capacity_note="L=4 aligns shared outcome directions; it does not match total model capacity.",
            snr_note="SNR=5 is the mean integrated signal/noise ratio across outcomes; noise variance is common."),indent=2))
        return
    short_hash = hashlib.sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:12]
    case = (f"lfm_L4_n{args.n}_J{args.J}_p{args.p}_r{args.rate:g}_"
            f"ficc{args.ficc:.6g}_snr{args.snr:g}_h{args.jitter_half_width:g}_sd{args.seed}_{short_hash}")
    output = args.savepath.resolve()/case
    output.mkdir(parents=True, exist_ok=True)
    environment = environment_record(source_files())
    identity_settings = {k:v for k,v in json_value(vars(args)).items() if k not in
                         ("savepath","overwrite","generate_only","describe_design","discard_data_after_success",
                          "allow_regenerated_hash_mismatch")}
    identity = dict(settings=identity_settings,
                    environment={k:environment[k] for k in ("sources","python","packages")})
    if "LFM_mFACEs" in args.methods and not args.generate_only:
        sys.path.insert(0, str(SIMULATIONS/"section_3_2_method_comparison"))
        from lfm_mfaces import check_lfm_environment
        identity["r_environment"] = check_lfm_environment(args.lfm_rscript, args.lfm_r_library)
    # The generated dataset.npz/visit_times.csv live only in node-local temporary
    # storage ($TMPDIR or /tmp), shared by this task's stages and removed when
    # the task ends, including on error. They are never written to results.
    with (output/".case.lock").open("a") as lock, tempfile.TemporaryDirectory(prefix="hppca_inputs_") as scratch:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        scratch = Path(scratch)
        completion_path = output/"completion.json"
        completed = json.loads(completion_path.read_text()) if completion_path.exists() else None
        dataset_path = scratch/"dataset.npz"
        meta_path = output/"dataset_manifest.json"
        old_meta = json.loads(meta_path.read_text()) if meta_path.exists() else None

        def discard_inputs(meta):
            # Inputs exist only in the temporary directory, removed on exit.
            # Nothing in the results directory is deleted here.
            meta.update(dataset_state="temporary_inputs_removed_at_task_end",
                        finished_utc=datetime.now(timezone.utc).isoformat())
            write_json(meta_path, meta)

        # Check finished artifacts BEFORE regenerating deleted inputs. This also
        # avoids cross-node last-bit differences invalidating a completed run.
        if not args.generate_only and not args.overwrite and completed and completed["identity"] == identity:
            if not all((output/name).is_file() and (output/name).stat().st_size == size
                       for name,size in completed["artifacts"].items()):
                raise FileNotFoundError("Completed case has missing/changed artifacts; inspect before refitting")
            if args.discard_data_after_success and old_meta:
                discard_inputs(old_meta)
            print(f"Reusing completed case without regenerating data or refitting: {output}")
            return
        generator_hash = file_digest(HERE/"lfm_design.py")
        if old_meta and (old_meta["settings"] != settings or old_meta["generator_sha256"] != generator_hash):
            raise FileExistsError("Existing case has different generating settings/source; use a new results root")
        retained = output/"dataset.npz"
        if old_meta and retained.is_file() and not retained.is_symlink():
            # An unfinished case from an earlier attempt kept its input. Read it
            # (never modified or deleted) so partial fits stay on identical data.
            data = load_dataset(retained)
            if dataset_digest(data["Y_obs"],data["survey_times"]) != old_meta["dataset_hash"]:
                raise ValueError("Retained dataset.npz does not match the recorded dataset_hash")
            generation_seconds = old_meta["generation_seconds"]
            dataset_path = retained
        else:
            started = time.perf_counter()
            data = generate_dataset(**settings)
            generation_seconds = time.perf_counter()-started
            # Compare CONTENT (dataset_hash); npz file bytes embed write times.
            hash_mismatch = bool(old_meta and dataset_digest(data["Y_obs"],data["survey_times"]) != old_meta["dataset_hash"])
            if hash_mismatch and args.allow_regenerated_hash_mismatch:
                print(f"WARNING: regenerated dataset_hash {dataset_digest(data['Y_obs'],data['survey_times'])} differs from the "
                      f"recorded {old_meta['dataset_hash']}; accepted via --allow_regenerated_hash_mismatch", flush=True)
            elif hash_mismatch:
                raise ValueError("Regenerated input differs from the recorded dataset_hash. Finished cases can be reused with their exact original fit settings; extensions require identical regeneration.")
            np.savez_compressed(dataset_path, **data)
        data_hash = dataset_digest(data["Y_obs"],data["survey_times"])
        meta = dict(settings=settings, code_revision="storage_fix_20261116", **metadata(data), dataset_sha256=file_digest(dataset_path),
                    dataset_hash=data_hash, generator_sha256=generator_hash,
                    generation_seconds=generation_seconds,
                    dataset_state=("retained_from_earlier_attempt" if dataset_path == retained else "node_local_temporary_regenerate_from_seed"),
                    snr_by_outcome=data["snr_by_outcome"],
                    realized_missing_rate=float((~data["observed_mask"]).mean()))
        if old_meta and old_meta.get("dataset_hash") != data_hash:
            meta.update(previous_dataset_hash=old_meta["dataset_hash"], hash_mismatch_accepted=True,
                        previous_dataset_hashes=old_meta.get("previous_dataset_hashes", [])+[old_meta["dataset_hash"]])
        write_json(meta_path, meta)
        pd.DataFrame(data["survey_times"],columns=[f"time_{j+1}" for j in range(args.J)]).to_csv(
            scratch/"visit_times.csv",index_label="subject_id")
        if args.generate_only:
            print(f"Generated and validated {dataset_path} (temporary; removed at exit)")
            return
        attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        logs = output/"logs"
        logs.mkdir(exist_ok=True)
        record_path = output/f"run_{attempt}.json"
        record = dict(status="started", identity=identity, environment=environment,
                      data=meta, stages=[], timing_note="Wall-clock time, 3-CPU budget in 0_6; oracle and post-fit sensitivity work are reported separately.")
        write_json(record_path,record)
        failures = []

        def run_stage(name, command, threads, callback):
            log = logs/f"{name}_{attempt}.log"
            stage = dict(name=name, command=command, log=str(log), status="running")
            record["stages"].append(stage)
            write_json(record_path,record)
            print(f"Running {name}; log={log}",flush=True)
            try:
                with log.open("a",buffering=1) as stream, redirect_stdout(stream), redirect_stderr(stream), math_threads(threads):
                    print(f"Started {datetime.now(timezone.utc).isoformat()}; arguments={command}")
                    callback(command)
                    print("exit_status=0")
                stage["status"] = "completed"
            except Exception:
                stage.update(status="failed",traceback=traceback.format_exc())
                with log.open("a") as stream:
                    stream.write(stage["traceback"]+"\nexit_status=1\n")
                failures.append(name)
            write_json(record_path,record)

        if "HPPCA" in args.methods:
            from section_3_1_3_4_hppca.simulate_and_fit_hppca import main as hppca_main
            for d1,d2 in args.hppca_ranks:
                hargs = ["--dataset_npz",str(dataset_path),"--savepath",str(output/f"hppca_d{d1}x{d2}"),
                    "--d1",str(d1),"--d2",str(d2),"--kernel_method","gp_rbf_single_ell",
                    "--iter",str(args.iter),"--tolerance",str(args.tolerance),"--n_cpus",str(args.n_cpus),
                    "--fit_seed",str(args.fit_seed),"--init_method","algo1","--irregular_init","visit_windows",
                    "--diagnostic_every",str(args.diagnostic_every),"--run_tag","lfm_dgm_L4",
                    "--overwrite" if args.overwrite else "--resume"]
                run_stage(f"hppca_d{d1}x{d2}",hargs,1,hppca_main)
        comparators = [method for method in args.methods if method != "HPPCA"]
        if comparators:
            from section_3_2_method_comparison.simulate_and_fit_comparison_models import main as comparison_main
            cargs = ["--dataset_npz",str(dataset_path),"--savepath",str(output/"comparison"),
                "--methods",*comparators,"--fit_seed",str(args.fit_seed),"--ppca_rank",str(args.ppca_rank),
                "--mfpca_rank",str(args.mfpca_rank),"--ncomp_uni",str(args.ncomp_uni),
                "--mfpca_positive_rank_cap",
                "--mfpca_extra_ranks",*[str(r) for r in args.mfpca_extra_ranks],"--run_tag","lfm_dgm_L4",
                "--lfm_rank",str(args.lfm_rank),"--lfm_basis_size",str(args.lfm_basis_size),
                "--lfm_pve",str(args.lfm_pve),"--lfm_search_length",str(args.lfm_search_length),
                "--lfm_max_iter",str(args.lfm_max_iter),"--lfm_tolerance",str(args.lfm_tolerance),
                "--lfm_rscript",args.lfm_rscript,"--lfm_r_library",args.lfm_r_library]
            if args.overwrite:
                cargs.append("--overwrite")
            if args.allow_regenerated_hash_mismatch:
                cargs.append("--allow_regenerated_hash_mismatch")
            run_stage("comparison",cargs,args.n_cpus,comparison_main)

        def evaluate_oracle(unused):
            oracle_identity = dict(dataset_hash=data_hash, generator_sha256=generator_hash)
            oracle_record = output/"oracle_run.json"
            if oracle_record.exists() and not args.overwrite:
                saved = json.loads(oracle_record.read_text())
                if saved.get("identity") == oracle_identity and (output/"oracle_metrics.csv").exists():
                    print("Reusing evaluation-only oracle")
                    return
            started = time.perf_counter()
            prediction, conditional_variance = oracle_predict(data)
            seconds = time.perf_counter()-started
            missing = ~data["observed_mask"]
            row = dict(method="Oracle_LFM",method_family="Oracle",role="evaluation_reference",
                status="completed",dataset_hash=data_hash,evaluation_seconds=seconds,
                conditional_expected_noisy_mse=float(conditional_variance[missing].mean()) if missing.any() else np.nan,
                conditional_expected_signal_mse=float((conditional_variance[missing]-args.sigma2).mean()) if missing.any() else np.nan,
                **prediction_metrics(data["Y_full"],prediction,data["observed_mask"],data["Y_signal"]))
            # Oracle predictions are not saved; only the metric row is kept.
            pd.DataFrame([row]).to_csv(output/"oracle_metrics.csv",index=False)
            write_json(oracle_record,dict(identity=oracle_identity,result=row,
                note="Known-parameter conditional prediction; not fitted, not passed to methods, not a rank-constrained reconstruction bound."))
        run_stage("oracle_evaluation",[],args.n_cpus,evaluate_oracle)
        rows = summarize_case(output,data,args.hppca_ranks,args.methods)
        expected = len(comparators)+(len(args.hppca_ranks) if "HPPCA" in args.methods else 0)
        primary_fits = [row for row in rows if row.get("role") in ("primary","rank_split_sensitivity")]
        if len(primary_fits) != expected or any(row.get("status") != "completed" for row in primary_fits):
            failures.append("missing_or_failed_fit_results")
        record.update(status="failed" if failures else "completed",failed_stages=failures,
                      finished_utc=datetime.now(timezone.utc).isoformat())
        write_json(record_path,record)
        if failures:
            raise RuntimeError(f"Failed stages (inputs retained): {', '.join(failures)}")
        artifacts = {str(path.relative_to(output)):path.stat().st_size
                     for path in output.rglob("*") if path.is_file() and
                     path.suffix in (".csv", ".npz", ".pkl", ".rds", ".json") and
                     not any(part.startswith(".") for part in path.relative_to(output).parts) and
                     path.name not in (".case.lock","dataset.npz","visit_times.csv","dataset_manifest.json","completion.json")
                     and not path.name.startswith("run_") and "logs" not in path.relative_to(output).parts}
        write_json(completion_path,dict(identity=identity,artifacts=artifacts,
                                       completed_utc=datetime.now(timezone.utc).isoformat(),data_hash=data_hash))
        if args.discard_data_after_success:
            discard_inputs(meta)
        print(f"Completed: {output}; consolidated metrics: {output/'metrics.csv'}",flush=True)


if __name__ == "__main__":
    main()
