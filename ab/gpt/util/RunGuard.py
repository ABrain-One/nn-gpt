import gc
import os

RESTART_EXIT_CODE = 75

class ChunkRestartRequested(RuntimeError):

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason

def _env_float(name, default):
    try:
        raw = os.environ.get(name, "").strip()
        return float(raw) if raw else float(default)
    except (TypeError, ValueError):
        return float(default)

def host_rss_gib():
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 2**20
    except Exception:
        pass
    return None

def host_available_gib():
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except Exception:
        pass
    return None

def gpu_free_gib():
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        gc.collect()
        torch.cuda.empty_cache()
        free, _total = torch.cuda.mem_get_info()
        return free / 2**30
    except Exception:
        return None

_clean_baseline_gib = None

def note_clean_baseline():
    global _clean_baseline_gib
    free = gpu_free_gib()
    if free is None:
        return None
    if _clean_baseline_gib is None:
        _clean_baseline_gib = free
        print(f"[guard] clean GPU baseline for this process: "
              f"{free:.2f} GiB free", flush=True)
    return free

_pending_reason = None

def request_restart(reason):
    global _pending_reason
    if _pending_reason is None:
        _pending_reason = reason
        print(f"[guard] restart requested: {reason}", flush=True)

def restart_pending():
    return _pending_reason

def check(epoch, *, label="", mid_cycle=False):
    if _pending_reason is not None:
        raise ChunkRestartRequested(_pending_reason)

    if mid_cycle:

        hard = _env_float("NNGPT_GUARD_RSS_HARD_GIB", 8.5)
        rss_now = host_rss_gib()
        avail_now = host_available_gib()
        floor = _env_float("NNGPT_GUARD_HOST_FLOOR_GIB", 6.0)
        if hard > 0 and rss_now is not None and rss_now > hard:
            raise ChunkRestartRequested(
                f"this process holds {rss_now:.2f} GiB going into an "
                f"evaluation (hard limit {hard:.2f} GiB); the eval worker "
                f"needs several GiB beside it and the kernel kills the "
                f"largest process, which is this one")
        if floor > 0 and avail_now is not None and avail_now < floor:
            raise ChunkRestartRequested(
                f"host MemAvailable {avail_now:.2f} GiB going into an "
                f"evaluation (floor {floor:.2f} GiB)")
        return

    rss_ceiling = _env_float("NNGPT_GUARD_RSS_CEILING_GIB", 7.0)
    host_floor = _env_float("NNGPT_GUARD_HOST_FLOOR_GIB", 6.0)
    gpu_drift = _env_float("NNGPT_GUARD_GPU_DRIFT_GIB", 1.5)

    rss = host_rss_gib()
    avail = host_available_gib()
    free = note_clean_baseline()
    where = f" ({label})" if label else ""
    print(f"[guard] epoch {epoch}{where}: rss "
          f"{'n/a' if rss is None else f'{rss:.2f}'} GiB, host available "
          f"{'n/a' if avail is None else f'{avail:.2f}'} GiB, gpu free "
          f"{'n/a' if free is None else f'{free:.2f}'} GiB "
          f"(baseline {'n/a' if _clean_baseline_gib is None else f'{_clean_baseline_gib:.2f}'})",
          flush=True)

    if rss_ceiling > 0 and rss is not None and rss > rss_ceiling:
        raise ChunkRestartRequested(
            f"this process holds {rss:.2f} GiB (ceiling {rss_ceiling:.2f} GiB)")
    if host_floor > 0 and avail is not None and avail < host_floor:
        raise ChunkRestartRequested(
            f"host MemAvailable {avail:.2f} GiB below floor {host_floor:.2f} GiB")
    if (gpu_drift > 0 and free is not None and _clean_baseline_gib is not None
            and _clean_baseline_gib - free > gpu_drift):
        raise ChunkRestartRequested(
            f"free GPU memory at a clean point fell from "
            f"{_clean_baseline_gib:.2f} to {free:.2f} GiB "
            f"(drift limit {gpu_drift:.2f} GiB)")

def exit_if_needed(epoch, *, label="", mid_cycle=False):
    epoch = "?" if epoch is None else epoch
    try:
        check(epoch, label=label, mid_cycle=mid_cycle)
    except ChunkRestartRequested as exc:
        if not os.environ.get("NNGPT_CHUNK_CHILD"):
            print(f"[guard] epoch {epoch}: {exc.reason}. No chunk supervisor "
                  f"is running, so the run continues in this process; start it "
                  f"through the pipeline's main() to have it replaced "
                  f"automatically.", flush=True)
            return
        print(f"[guard] epoch {epoch}: {exc.reason}. Exiting at a clean point "
              f"so the supervisor can replace this process.", flush=True)
        raise SystemExit(RESTART_EXIT_CODE)

def stamp_epoch(state_dir, epoch):
    try:
        from pathlib import Path
        d = Path(state_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / f"epoch_{epoch}.done").write_text("", encoding="ascii")
    except Exception as exc:
        print(f"[guard] could not stamp epoch {epoch}: {exc}", flush=True)
