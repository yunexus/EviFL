"""GPU job scheduler: pause at any time and change the set of GPUs at any time (e.g. 4 <-> 2); jobs resume from their checkpoints.

-- Usage (from the repository root) --
  python scripts/sched.py run  jobs/main_lgg.txt     run a job list (foreground; run it inside tmux / nohup)
  python scripts/sched.py status jobs/main_lgg.txt   show the state of every job
A job list has one job per line: job name<TAB>command (executed in the repository root); lines starting with # are comments.
A job name followed by " !" marks a job that cannot resume (it restarts from scratch after a stop; only for jobs of a few minutes).
The list is re-read in every cycle: jobs can be appended at the end while the scheduler is running.

-- Control files (can be changed at any time; read every 5 seconds) --
  work/control/gpus        GPUs that may be used, e.g. "0,1,2,3" or "1,2" (default 0,1,2,3)
  work/control/env_gpu<N>  extra environment variables for jobs started on GPU N (one KEY=VALUE per line)
  work/control/per_gpu     jobs per GPU (default 2); can also be set per GPU, e.g. "1:1,3:2" (unlisted GPUs use 2)
  work/control/pause       if present: every running job checkpoints and exits at the end of its current round, no new
                           jobs are started; delete it to continue
Removing a GPU from gpus: the jobs on that GPU likewise checkpoint and exit at the end of the round, return to the
queue and continue on the other GPUs.

-- How a job "checkpoints and exits" --
  The scheduler sets the environment variable PFL_STOP_FILE for each job and creates this file when the job must stop.
  The training scripts save a checkpoint at the end of every round, then check for the file and, if present, exit with
  code 75 (see src/fl/ckpt.py).
  If the job has not exited after GRACE seconds, SIGTERM is sent to its process group, and SIGKILL 30 seconds later
  (at most the unfinished round is lost).
  A restarted job resumes from its checkpoint; the result is bitwise identical to an uninterrupted run.

-- State --
  work/sched/<list name>/  done/<job> (exit code 0), failed/<job> (other exit codes, with the last 30 log lines),
                           logs/<job>.log
  Finished jobs are not rerun; delete done/<job> to rerun one. Failed jobs are not retried automatically; delete
  failed/<job> to queue it again.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
CONTROL = Path(os.environ.get("PFL_CONTROL", PROJECT / "work" / "control"))   # a control folder can be given, so that two lists can run at the same time
EXIT_RESUME = 75
GRACE = 900          # waiting time for checkpoint-and-exit (s): one federated round takes about 10-30 s, one centralized epoch about 1 min
POLL = 5


def read_jobs(path: Path):
    jobs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, cmd = line.split("\t", 1)
        restartable = not name.endswith(" !")
        jobs.append((name.removesuffix(" !").strip(), cmd.strip(), restartable))
    names = [j[0] for j in jobs]
    assert len(names) == len(set(names)), "duplicate job name"
    return jobs


def read_control():
    def txt(name, default):
        try:
            return (CONTROL / name).read_text().strip() or default
        except OSError:
            return default
    gpus = [int(g) for g in txt("gpus", "0,1,2,3").replace(" ", ",").split(",") if g != ""]
    raw = txt("per_gpu", "2").replace(" ", "")
    if ":" in raw:      # can be set per GPU
        per_gpu = tuple(sorted((int(g), max(1, int(n))) for g, n in (x.split(":") for x in raw.split(",") if x)))
    else:
        per_gpu = max(1, int(raw))
    return gpus, per_gpu, (CONTROL / "pause").exists()


def limit(per_gpu, gpu):
    return dict(per_gpu).get(gpu, 2) if isinstance(per_gpu, tuple) else per_gpu


class Running:
    def __init__(self, name, cmd, gpu, restartable, state: Path):
        self.name, self.gpu, self.restartable = name, gpu, restartable
        self.stop_file = state / "stop" / name
        self.stop_file.parent.mkdir(parents=True, exist_ok=True)
        self.stop_file.unlink(missing_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PFL_STOP_FILE=str(self.stop_file),
                   OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"), PYTHONUNBUFFERED="1",
                   PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""))   # the python of the jobs is the one of the scheduler
        extra = CONTROL / f"env_gpu{gpu}"      # extra environment variables per GPU (one KEY=VALUE per line)
        if extra.exists():
            env.update(dict(l.split("=", 1) for l in extra.read_text().split() if "=" in l))
        log = open(state / "logs" / f"{name}.log", "a")
        log.write(f"\n===== {time.strftime('%F %T')} started on GPU {gpu}: {cmd}\n")
        log.flush()
        self.proc = subprocess.Popen(cmd, shell=True, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.log = log
        self.stop_at = None

    def request_stop(self):
        if self.stop_at is None:
            self.stop_at = time.time()
            if self.restartable:
                self.stop_file.touch()
            else:
                self.signal(signal.SIGTERM)

    def signal(self, sig):
        try:
            os.killpg(self.proc.pid, sig)
        except ProcessLookupError:
            pass

    def enforce_deadline(self):
        if self.stop_at is None:
            return
        waited = time.time() - self.stop_at
        if waited > GRACE + 30:
            self.signal(signal.SIGKILL)
        elif waited > GRACE:
            self.signal(signal.SIGTERM)


def log(msg):
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def run(job_file: Path):
    jobs = read_jobs(job_file)
    state = PROJECT / "work" / "sched" / job_file.stem
    for d in ("done", "failed", "logs"):
        (state / d).mkdir(parents=True, exist_ok=True)
    CONTROL.mkdir(parents=True, exist_ok=True)
    running: dict[str, Running] = {}
    quitting = False

    def on_signal(signum, frame):
        nonlocal quitting
        quitting = True
        log("exit signal received: the scheduler ends after all jobs have checkpointed and exited")
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    last_ctrl = None
    while True:
        try:
            jobs = read_jobs(job_file)
        except (OSError, ValueError, AssertionError) as e:     # half a file read while the list is being edited: keep the previous list
            log(f"reading the job list failed ({e}), keeping the previous list")
        gpus, per_gpu, paused = read_control()
        if (gpus, per_gpu, paused) != last_ctrl:
            log(f"control: GPUs {gpus}, {per_gpu} jobs per GPU, {'paused' if paused else 'running'}")
            last_ctrl = (gpus, per_gpu, paused)

        # 1 collect finished jobs
        for name, r in list(running.items()):
            code = r.proc.poll()
            if code is None:
                continue
            r.log.write(f"===== {time.strftime('%F %T')} exit code {code}\n")
            r.log.close()
            del running[name]
            if code == 0:
                (state / "done" / name).write_text(time.strftime("%F %T"))
                log(f"done {name} (GPU {r.gpu})")
            elif r.stop_at is not None:
                log(f"checkpointed and exited {name} (GPU {r.gpu}, exit code {code}), back in the queue")
            else:
                tail = (state / "logs" / f"{name}.log").read_text(errors="replace").splitlines()[-30:]
                (state / "failed" / name).write_text(f"exit code {code}\n" + "\n".join(tail))
                log(f"failed {name} (GPU {r.gpu}, exit code {code}), see {state / 'failed' / name}")

        # 2 GPU no longer allowed / too many jobs on a GPU / pause / exit: request checkpoint and exit
        load = {}
        for r in sorted(running.values(), key=lambda r: r.proc.pid):
            load[r.gpu] = load.get(r.gpu, 0) + (r.stop_at is None)
            if quitting or paused or r.gpu not in gpus or load[r.gpu] > limit(per_gpu, r.gpu):
                if r.stop_at is None:
                    log(f"requesting checkpoint and exit {r.name} (GPU {r.gpu})")
                r.request_stop()
            r.enforce_deadline()

        if quitting:
            if not running:
                log("scheduler finished")
                return
            time.sleep(POLL)
            continue

        # 3 start jobs on free slots
        pending = [j for j in jobs if j[0] not in running and not (state / "done" / j[0]).exists()
                   and not (state / "failed" / j[0]).exists()]
        if not paused:
            for gpu in gpus:
                busy = sum(1 for r in running.values() if r.gpu == gpu)
                while busy < limit(per_gpu, gpu) and pending:
                    name, cmd, restartable = pending.pop(0)
                    running[name] = Running(name, cmd, gpu, restartable, state)
                    log(f"started {name} (GPU {gpu})")
                    busy += 1

        if not running and not pending:
            n_fail = len(list((state / "failed").iterdir()))
            log(f"job list {job_file.name} finished: {len(jobs) - n_fail} done, {n_fail} failed")
            return 1 if n_fail else 0
        time.sleep(POLL)


def status(job_file: Path):
    state = PROJECT / "work" / "sched" / job_file.stem
    counts = {}
    for name, cmd, _ in read_jobs(job_file):
        st = "done" if (state / "done" / name).exists() else "failed" if (state / "failed" / name).exists() else "pending"
        counts[st] = counts.get(st, 0) + 1
        print(f"{st:4s}  {name}")
    print(counts)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("run", "status"):
        sys.exit(__doc__)
    f = Path(sys.argv[2])
    sys.exit(run(f) if sys.argv[1] == "run" else status(f))
