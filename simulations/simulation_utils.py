"""Metrics and run records shared by the existing simulation entry points."""
import hashlib
import importlib.metadata
import json
import os
import platform
import threading
import time
from pathlib import Path

import numpy as np


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(json_value(value), indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def environment_record(source_files):
    packages = {}
    for name in ["numpy", "scipy", "pandas", "FDApy", "pyppca", "matplotlib", "seaborn", "psutil"]:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    cpu_info = Path("/proc/cpuinfo")
    cpu_model = next((line.split(":", 1)[1].strip() for line in cpu_info.read_text().splitlines()
                      if line.startswith("model name")), None) if cpu_info.exists() else platform.processor()
    return dict(python=platform.python_version(), platform=platform.platform(), hostname=platform.node(),
                cpu_model=cpu_model, cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                packages=packages,
                threads={k: os.environ.get(k) for k in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]},
                slurm={k: os.environ.get(k) for k in ["SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_CPUS_PER_TASK"]},
                sources={str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in source_files})


class FitMonitor:
    """Elapsed time and sampled summed RSS of a process and its workers.

    RSS is sampled every 0.1 s and includes shared pages in each process's RSS;
    it is neither exact peak memory nor unique physical-memory consumption.
    """
    def __enter__(self):
        import psutil
        self.process = psutil.Process()
        self.peak = 0
        self.stop = threading.Event()
        self._sample()
        self.worker = threading.Thread(target=self._watch, daemon=True)
        self.worker.start()
        self.started = time.perf_counter()
        return self

    def _sample(self):
        import psutil
        rss = 0
        try:
            processes = [self.process, *self.process.children(recursive=True)]
        except psutil.Error:
            processes = [self.process]
        for process in processes:
            try:
                rss += process.memory_info().rss
            except psutil.Error:
                pass
        self.peak = max(self.peak, rss)

    def _watch(self):
        while not self.stop.wait(.1):
            self._sample()

    def __exit__(self, *args):
        self.seconds = time.perf_counter()-self.started
        self.stop.set()
        self.worker.join()
        self._sample()
        self.peak_rss_mib = self.peak/1024**2


def prediction_metrics(truth, prediction, observed, signal=None):
    missing = ~np.asarray(observed, dtype=bool)
    finite = np.isfinite(prediction)
    count = int(missing.sum())
    covered = int((missing & finite).sum())
    result = dict(num_missing=count, num_predicted_missing=covered,
                  prediction_coverage=covered/count if count else 1.)
    # Partial coverage must never be scored as if it were complete.
    for prefix, target in [("", truth), ("signal_", signal)]:
        if target is None:
            continue
        error = prediction[missing]-target[missing]
        result[f"{prefix}mse_missing"] = float(np.mean(error**2)) if count and covered == count else np.nan
        result[f"{prefix}mae_missing"] = float(np.mean(np.abs(error))) if count and covered == count else np.nan
    return result


def dataset_digest(y_obs, survey_times):
    digest = hashlib.sha256()
    for array in [y_obs, survey_times]:
        contiguous = np.ascontiguousarray(array, dtype=np.float64)
        digest.update(str(contiguous.shape).encode())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()
