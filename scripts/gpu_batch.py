"""Run independent IPT points or whole filling sweeps across visible CUDA devices."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
import sys
from threading import Event


SOLVER = Path(__file__).resolve().with_name("simulate_gpu.py")
COMMON_OPTIONS = {"--T", "--sample_len", "--seed", "--maxit", "--wmax", "--dw"}
OPTIONS = {
    "point": COMMON_OPTIONS | {"--mix"},
    "sweep": COMMON_OPTIONS | {
        "--start", "--stop", "--step", "--eta", "--amin", "--amax", "--eta_s",
        "--retries", "--maxit_try", "--seed-dir",
    },
}
STRING_ENV = {"IPT_TERMS", "IPT_PARAMS"}
NUMBER_ENV = {"IPT_U", "IPT_U2", "IPT_T0"}
JOB_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


@dataclass(frozen=True)
class Job:
    name: str
    kind: str
    nu: float | None
    args: tuple[str, ...]
    env: dict[str, str]


@dataclass(frozen=True)
class Rank:
    index: int
    size: int
    local: int


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def finite_float(value):
    try:
        result = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError("expected a finite number") from exc
    if not math.isfinite(result):
        raise ValueError("expected a finite number")
    return result


def job_options(value, kind):
    if not isinstance(value, list) or any(
        not isinstance(token, str) or "\0" in token for token in value
    ):
        raise ValueError("args must be a list of strings")
    tokens = iter(value)
    for token in tokens:
        if token in {"--mixed", "--hybrid", "--accelerated", "--guarded"} or (
                kind == "sweep" and token in {"--fill", "--parallel"}):
            continue
        option, inline, _ = token.partition("=")
        if option not in OPTIONS[kind]:
            raise ValueError(f"unsupported {kind} option {option!r}. The batch sets the output path.")
        if not inline:
            argument = next(tokens, None)
            if argument is None or argument.startswith("--"):
                raise ValueError(f"{option} requires a value")
    return tuple(value)


def job_environment(value):
    if not isinstance(value, dict):
        raise ValueError("env must be an object")
    result = {}
    for key, setting in value.items():
        if key in STRING_ENV:
            if not isinstance(setting, str) or "\0" in setting:
                raise ValueError(f"{key} must be a string")
        elif key in NUMBER_ENV:
            if type(setting) not in (str, int, float):
                raise ValueError(f"{key} must be a number")
            try:
                finite_float(setting)
            except ValueError as exc:
                raise ValueError(f"{key} must be a finite number") from exc
        else:
            raise ValueError(f"unsupported model setting {key!r}")
        result[key] = str(setting)
    return result


def load_jobs(path):
    values = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if not isinstance(values, list) or not values:
        raise ValueError("manifest must be a nonempty JSON list of jobs")
    jobs, seen = [], set()
    for index, value in enumerate(values, start=1):
        try:
            if not isinstance(value, dict):
                raise ValueError("expected a job object")
            if unknown := value.keys() - {"name", "kind", "nu", "args", "env"}:
                raise ValueError(f"unknown fields {', '.join(sorted(unknown))}")
            name, kind = value.get("name"), value.get("kind")
            if not isinstance(name, str) or JOB_NAME.fullmatch(name) is None:
                raise ValueError("name must start with a letter or digit and use only letters, digits, ._-")
            if name.casefold() in seen:
                raise ValueError(f"duplicate job name {name!r}")
            if not isinstance(kind, str) or kind not in OPTIONS:
                raise ValueError("kind must be point or sweep")
            nu = None
            if kind == "point":
                if type(value.get("nu")) not in (int, float):
                    raise ValueError("point nu must be a JSON number")
                nu = finite_float(value["nu"])
            elif "nu" in value:
                raise ValueError("sweep fillings belong in args")
            args = job_options(value.get("args", []), kind)
            env = job_environment(value.get("env", {}))
        except ValueError as exc:
            raise ValueError(f"manifest job {index}: {exc}") from exc
        jobs.append(Job(name, kind, nu, args, env))
        seen.add(name.casefold())
    return jobs


def rank_layout(rank, world_size, local_rank, env):
    if (rank is None) != (world_size is None):
        raise ValueError("--rank and --world-size must be supplied together")
    if "RANK" in env or "WORLD_SIZE" in env:
        rank_key, size_key, local_key = "RANK", "WORLD_SIZE", "LOCAL_RANK"
    elif "SLURM_PROCID" in env:
        rank_key, size_key, local_key = "SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID"
    else:
        rank_key = size_key = None
        local_key = "LOCAL_RANK"
    if rank is None and rank_key is not None:
        if rank_key not in env or size_key not in env:
            raise ValueError(f"{rank_key} and {size_key} must both be set")
        rank, world_size = int(env[rank_key]), int(env[size_key])
    if rank is None:
        if local_rank is not None:
            raise ValueError("--local-rank requires a distributed launch")
        return None
    if local_rank is None:
        local_rank = int(env.get(local_key, rank))
    if not 0 <= rank < world_size or local_rank < 0:
        raise ValueError("rank must be within world size and local rank must be nonnegative")
    return Rank(rank, world_size, local_rank)


def cuda_device_count():
    try:
        from cupy.cuda.runtime import getDeviceCount

        return getDeviceCount()
    except ImportError as exc:
        raise ValueError("CUDA device discovery requires the project's gpu extra") from exc
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot detect visible CUDA devices: {exc}") from exc


def select_devices(count, rank, devices, env):
    if count < 1:
        raise ValueError("no CUDA devices visible")
    if rank is not None:
        if devices is not None:
            raise ValueError("--devices is only for local runs. Use --local-rank for distributed runs.")
        mask = env.get("CUDA_VISIBLE_DEVICES", "")
        # A scheduler can give each task its own mask and leave the original local rank.
        ordinal = 0 if count == 1 and mask and "," not in mask else rank.local
        return valid_devices((ordinal,), count)
    if devices is None:
        return tuple(range(count))
    try:
        ordinals = tuple(int(device) for device in devices.split(","))
    except ValueError as exc:
        raise ValueError("--devices must be a comma-separated list of CUDA ordinals") from exc
    return valid_devices(ordinals, count)


def valid_devices(devices, count):
    if len(set(devices)) != len(devices) or any(not 0 <= device < count for device in devices):
        raise ValueError(f"CUDA device ordinals must be unique and between 0 and {count - 1}")
    return devices


def run_job(job, root, device):
    job_dir = root / job.name
    log_path = job_dir / "job.log"
    command = [sys.executable, str(SOLVER), "--device", str(device), job.kind]
    if job.kind == "point":
        # Argparse can mistake negative scientific notation for a flag.
        filling = format(Decimal(str(job.nu)), "f")
        command += [filling, "--out", str(job_dir / "point.npz")]
    else:
        command += ["--dir", str(job_dir / "sweep")]
    try:
        job_dir.mkdir()
        with log_path.open("xb") as log:
            print(f"Starting {job.name} on CUDA device {device}. Log at {log_path}", flush=True)
            result = subprocess.run(
                command + list(job.args),
                env={**os.environ, **job.env},
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
    except FileExistsError:
        print(f"{job.name}: output already exists at {job_dir}", file=sys.stderr, flush=True)
        return False
    except (OSError, UnicodeError) as exc:
        print(f"{job.name}: could not run solver: {exc}", file=sys.stderr, flush=True)
        return False
    if result.returncode:
        print(
            f"{job.name}: solver exited with status {result.returncode}. See {log_path}",
            file=sys.stderr,
            flush=True,
        )
        return False
    print(f"{job.name}: completed", flush=True)
    return True


def run_jobs(jobs, root, devices):
    pending = Queue()
    for job in jobs:
        pending.put(job)
    stop = Event()

    def worker(device):
        failures = 0
        while not stop.is_set():
            try:
                job = pending.get_nowait()
            except Empty:
                break
            failures += not run_job(job, root, device)
        return failures

    active_devices = devices[:len(jobs)]
    with ThreadPoolExecutor(max_workers=len(active_devices)) as pool:
        workers = [pool.submit(worker, device) for device in active_devices]
        try:
            return sum(future.result() for future in workers)
        except KeyboardInterrupt:
            stop.set()
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="With Slurm or torchrun, launch one rank per GPU. Each rank takes a slice of the same manifest.",
        allow_abbrev=False,
    )
    parser.add_argument("manifest", type=Path, help="JSON list of named point and sweep jobs")
    parser.add_argument("--output-root", type=Path, required=True, help="parent of new job directories")
    parser.add_argument("--devices", help="local run CUDA ordinals, e.g. 0,2 (default: all visible)")
    parser.add_argument("--rank", type=int, help="manual global rank, starting at zero")
    parser.add_argument("--world-size", type=int, help="manual total number of ranks")
    parser.add_argument("--local-rank", "--local_rank", type=int, help="manual CUDA ordinal for this rank")
    args = parser.parse_args(argv)
    try:
        jobs = load_jobs(args.manifest)
        rank = rank_layout(args.rank, args.world_size, args.local_rank, os.environ)
        if rank is not None:
            jobs = jobs[rank.index::rank.size]
            if not jobs:
                print(f"Rank {rank.index} has no assigned jobs.")
                return 0
        devices = select_devices(cuda_device_count(), rank, args.devices, os.environ)
        root = args.output_root.expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    try:
        failures = run_jobs(jobs, root, devices)
    except KeyboardInterrupt:
        return 130
    print(f"{len(jobs) - failures}/{len(jobs)} jobs completed.", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    sys.exit(main())
