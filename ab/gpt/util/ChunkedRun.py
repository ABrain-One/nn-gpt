import os
import shutil
import subprocess
import sys
from pathlib import Path

from ab.gpt.util.RunGuard import RESTART_EXIT_CODE

CHILD_FLAG = "NNGPT_CHUNK_CHILD"
CONTINUE_FLAG = "NNGPT_CHUNK_CONTINUE"
RESUMED_FLAG = "NNGPT_CHUNK_RESUMED"

MAX_BARREN_RESTARTS = 3


def _truthy(name):
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def resume_requested():
    return _truthy("NNGPT_CHUNK_RESUME") or _truthy(RESUMED_FLAG)


def done_epochs(state_dir, epoch_root=None):
    from ab.gpt.util.ResumeState import resolve_offset, stamped_epochs
    if epoch_root is None:
        return stamped_epochs(state_dir)
    return resolve_offset(epoch_root, state_dir)


def run_chunked(module, total, per_process, state_dir, epoch_root=None):
    if os.environ.get(CHILD_FLAG) or _truthy("NNGPT_CHUNK_DISABLE"):
        return False
    total = int(total)
    if total <= 0:
        return False
    per_process = int(per_process)
    if per_process <= 0:
        per_process = total
    per_process = min(per_process, total)

    state_dir = Path(state_dir)
    resume = _truthy("NNGPT_CHUNK_RESUME")

    if resume:
        state_dir.mkdir(parents=True, exist_ok=True)
        start = done_epochs(state_dir, epoch_root)
        if start >= total:
            print(f"[chunk] NNGPT_CHUNK_RESUME=1 and all {total} epoch(s) are "
                  f"already finished; nothing to do. Unset it to start a new "
                  f"run.", flush=True)
            return True
        print(f"[chunk] resuming: {start} of {total} epoch(s) already finished",
              flush=True)
    else:
        if state_dir.exists():
            shutil.rmtree(state_dir, ignore_errors=True)
        state_dir.mkdir(parents=True, exist_ok=True)
        start = 0

    barren = 0
    launched = 0
    while start < total:
        end = min(start + per_process, total)
        later = "1" if (resume or launched > 0 or start > 0) else "0"
        env = dict(os.environ, **{CHILD_FLAG: "1",
                                  "NNGPT_EPOCH_OFFSET": str(start),
                                  "NNGPT_EPOCH_END": str(end),
                                  "NNGPT_CHUNK_STATE_DIR": str(state_dir),
                                  CONTINUE_FLAG: later,
                                  RESUMED_FLAG: "1" if resume else "0",
                                  "NNGPT_CHUNK_LOG_APPEND": later})
        launched += 1
        print(f"[chunk] epochs {start}..{end - 1} of {total} in a new process",
              flush=True)
        rc = subprocess.run([sys.executable, "-m", module], env=env).returncode
        finished = done_epochs(state_dir)

        if rc == RESTART_EXIT_CODE:
            if finished <= start:
                barren += 1
                print(f"[chunk] child asked to be replaced having finished no "
                      f"epoch ({barren} of {MAX_BARREN_RESTARTS})", flush=True)
                if barren >= MAX_BARREN_RESTARTS:
                    raise SystemExit(
                        "[chunk] a fresh process cannot complete epoch "
                        f"{start}: it asked to be replaced "
                        f"{barren} times without finishing any cycle. The "
                        "memory it needs is held by something outside this "
                        "run, or a guard threshold "
                        "(NNGPT_GUARD_*) is set below what one cycle needs.")
            else:
                barren = 0
                print(f"[chunk] child stopped early at epoch {finished} to be "
                      f"replaced; continuing from there", flush=True)
            start = finished
            continue

        if rc != 0:
            raise SystemExit(
                f"[chunk] child for epochs {start}..{end - 1} exited with "
                f"{rc}. {finished} epoch(s) are finished; rerun with "
                f"NNGPT_CHUNK_RESUME=1 to continue from there.")

        if finished <= start:
            raise SystemExit(
                f"[chunk] child for epochs {start}..{end - 1} exited 0 but no "
                f"new epoch stamp was written ({finished} finished). Stopping "
                f"rather than restarting the same window.")
        barren = 0
        start = max(end, finished)
    return True
