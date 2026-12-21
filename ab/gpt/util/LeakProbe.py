import gc
import os
import sys
import warnings

_prev = None
_tracemalloc_on = False
_snapshots = []

def _mode():
    return os.environ.get("NNGPT_LEAK_PROBE", "").strip().lower()

def enabled():
    return _mode() not in ("", "0", "false", "no", "off")

def _full():
    return enabled() and _mode() not in ("cheap", "lite")

def _smaps():
    out = {}
    try:
        with open("/proc/self/smaps_rollup", encoding="ascii") as f:
            for line in f:
                key, _, value = line.partition(":")
                if key in ("Rss", "Anonymous", "Private_Dirty", "Private_Clean",
                           "Shared_Clean", "Shared_Dirty"):
                    out[key] = int(value.split()[0]) / 1024
    except Exception:
        return {}

    if "Rss" in out and "Anonymous" in out:
        out["FileBacked"] = out["Rss"] - out["Anonymous"]
    return out

def _file_maps():
    import re
    header = re.compile(r"^[0-9a-f]+-[0-9a-f]+ ")
    out = {}
    path, rss = None, 0
    try:
        with open("/proc/self/smaps", encoding="utf-8", errors="replace") as f:
            for line in f:
                if header.match(line):
                    if path is not None and rss:
                        out[path] = out.get(path, 0) + rss / 1024
                    fields = line.split(None, 5)
                    name = fields[5].strip() if len(fields) > 5 else ""
                    path = name if name.startswith("/") else None
                    rss = 0
                elif path is not None and line.startswith("Rss:"):
                    try:
                        rss += int(line.split()[1])
                    except Exception:
                        pass
        if path is not None and rss:
            out[path] = out.get(path, 0) + rss / 1024
    except Exception:
        return {}
    grouped = {}
    for name, mib in out.items():
        head, _, _tail = name.rpartition("/")
        key = head + "/*" if ("/.cache/" in name or name.startswith("/tmp/")
                              or "huggingface" in name) else name
        grouped[key] = grouped.get(key, 0) + mib
    return grouped


def _plain_int(value):
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    try:
        import torch
        if torch.sym_int is not None and hasattr(value, "node"):
            return None
    except Exception:
        pass
    try:
        out = int(value)
    except Exception:
        return None
    return out if isinstance(out, int) else None


def _torch_tensors():
    try:
        import torch
    except Exception:
        return {}, {}
    mib, count = {}, {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for obj in gc.get_objects():
            try:
                if not isinstance(obj, torch.Tensor):
                    continue
                if obj.device.type == "meta" or obj.is_nested:
                    continue
                if type(obj).__name__ in ("FakeTensor", "FunctionalTensor"):
                    continue
                nbytes = _plain_int(obj.untyped_storage().nbytes())
                if nbytes is None:
                    continue
                key = f"{obj.device.type}:{obj.dtype}".replace("torch.", "")
                mib[key] = mib.get(key, 0.0) + nbytes / 2**20
                count[key] = count.get(key, 0) + 1
            except Exception:
                continue
    return mib, count

def _gc_types(top=400):
    hist = {}
    for obj in gc.get_objects():
        try:
            name = type(obj).__name__
        except Exception:
            continue
        hist[name] = hist.get(name, 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: -kv[1])[:top])

def _pinned_mib():
    try:
        import torch
        stats = torch.cuda.host_memory_stats() if hasattr(
            torch.cuda, "host_memory_stats") else {}
        allocated = stats.get("allocated_bytes.all.current")
        return None if allocated is None else allocated / 2**20
    except Exception:
        return None

def _dump_tensor_class(key, sample=60):
    try:
        import torch
    except Exception:
        return
    want_dev, _, want_dtype = key.partition(":")
    found = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for obj in gc.get_objects():
            try:
                if not isinstance(obj, torch.Tensor):
                    continue
                if obj.device.type != want_dev:
                    continue
                if str(obj.dtype).replace("torch.", "") != want_dtype:
                    continue
                found.append(obj)
            except Exception:
                continue
    if not found:
        return
    shapes = {}
    for t in found:
        try:
            shapes[tuple(t.shape)] = shapes.get(tuple(t.shape), 0) + 1
        except Exception:
            continue
    print(f"    shapes of {key} ({len(found)} tensor(s)):", flush=True)
    for shape, n in sorted(shapes.items(), key=lambda kv: -kv[1])[:6]:
        print(f"      {n:7d} x {list(shape)}", flush=True)

    holders = {}
    for t in found[-sample:]:
        try:
            for ref in gc.get_referrers(t):
                name = type(ref).__name__
                if name in ("frame", "list") and ref is found:
                    continue
                holders[name] = holders.get(name, 0) + 1
        except Exception:
            continue
    if holders:
        print(f"    referrers of the newest {min(sample, len(found))}:", flush=True)
        for name, n in sorted(holders.items(), key=lambda kv: -kv[1])[:8]:
            print(f"      {n:7d} x {name}", flush=True)
    del found


def _delta_table(name, now, before, unit, limit=8, min_delta=1.0):
    rows = []
    for key in set(now) | set(before):
        d = now.get(key, 0) - before.get(key, 0)
        if abs(d) >= min_delta:
            rows.append((d, key, now.get(key, 0)))
    if not rows:
        return
    rows.sort(key=lambda r: -abs(r[0]))
    print(f"  {name}:", flush=True)
    for d, key, total in rows[:limit]:
        print(f"    {d:+12.1f} {unit}  (now {total:12.1f})  {key}", flush=True)

def _probe_inner(epoch, label=""):
    global _prev, _tracemalloc_on

    if not enabled():
        return
    if _full() and not _tracemalloc_on:
        import tracemalloc
        tracemalloc.start(25)
        _tracemalloc_on = True
        print("[probe] tracemalloc started; the first cycle is the baseline",
              flush=True)

    gc.collect()
    smaps = _smaps()
    fmaps = _file_maps()
    t_mib, t_count = _torch_tensors()
    types = _gc_types()
    pinned = _pinned_mib()

    where = f" ({label})" if label else ""
    print(f"[probe] epoch {epoch}{where}: rss {smaps.get('Rss', 0):.1f} MiB "
          f"= anon {smaps.get('Anonymous', 0):.1f} + file-backed "
          f"{smaps.get('FileBacked', 0):.1f}; live torch tensors "
          f"{sum(t_mib.values()):.1f} MiB in {sum(t_count.values())} object(s)"
          + (f"; pinned host {pinned:.1f} MiB" if pinned is not None else ""),
          flush=True)

    snapshot = None
    if _full():
        import tracemalloc
        snapshot = tracemalloc.take_snapshot()

    if _prev is not None:
        print(f"[probe] growth since epoch {_prev['epoch']}:", flush=True)
        _delta_table("resident memory by kind", smaps, _prev["smaps"], "MiB",
                     min_delta=1.0)
        if smaps.get("FileBacked", 0) - _prev["smaps"].get("FileBacked", 0) >= 8:
            _delta_table("resident file-backed maps", fmaps, _prev["fmaps"],
                         "MiB", min_delta=4.0)
        _delta_table("live torch tensors", t_mib, _prev["t_mib"], "MiB",
                     min_delta=1.0)
        worst, worst_d = None, 0.0
        for k in set(t_mib) | set(_prev["t_mib"]):
            d = t_mib.get(k, 0) - _prev["t_mib"].get(k, 0)
            if d > worst_d:
                worst, worst_d = k, d
        if worst is not None and worst_d >= 32:
            _dump_tensor_class(worst)
        _delta_table("live torch tensor count", t_count, _prev["t_count"], "obj",
                     min_delta=16)
        _delta_table("live objects by type", types, _prev["types"], "obj",
                     min_delta=1000)
        py_mib = 0.0
        if snapshot is not None and _prev.get("snapshot") is not None:
            stats = snapshot.compare_to(_prev["snapshot"], "traceback")
            py_mib = sum(s.size_diff for s in stats if s.size_diff > 0) / 2**20
            print("  Python allocations by source line:", flush=True)
            shown = 0
            for stat in stats:
                if stat.size_diff < 1 * 2**20:
                    break
                frame = stat.traceback[0]
                print(f"    {stat.size_diff / 2**20:+12.1f} MiB  "
                      f"({stat.count_diff:+d} blocks)  "
                      f"{frame.filename}:{frame.lineno}", flush=True)
                for line in stat.traceback.format()[1:4]:
                    print(f"        {line.strip()}", flush=True)
                shown += 1
                if shown >= 5:
                    break
            if not shown:
                print("    nothing above 1 MiB -- the growth is not in "
                      "Python-level allocations; read the torch tensor and "
                      "resident-memory rows above instead.", flush=True)

        anon = smaps.get("Anonymous", 0) - _prev["smaps"].get("Anonymous", 0)
        filed = smaps.get("FileBacked", 0) - _prev["smaps"].get("FileBacked", 0)
        torch_d = sum(t_mib.values()) - sum(_prev["t_mib"].values())
        verdict = []
        if filed > 32:
            verdict.append(f"{filed:.0f} MiB of it is file-backed: mappings "
                           f"are being retained (safetensors or Arrow)")
        if anon > 32:

            if torch_d > 0.5 * anon:
                verdict.append(f"{anon:.0f} MiB is anonymous and {torch_d:.0f} "
                               f"MiB of that is live torch tensors: something "
                               f"keeps a reference to them -- see the tensor "
                               f"rows above for device and dtype")
            elif py_mib > 0.5 * anon:
                verdict.append(f"{anon:.0f} MiB is anonymous and tracemalloc "
                               f"accounts for {py_mib:.0f} MiB of it: the "
                               f"source lines above are the leak")
            else:
                verdict.append(
                    f"{anon:.0f} MiB is anonymous, but live torch tensors "
                    f"explain only {torch_d:.0f} MiB"
                    + (f" and Python allocations {py_mib:.0f} MiB" if snapshot
                       is not None else " (run without NNGPT_LEAK_PROBE=cheap "
                       "to add Python-level attribution)")
                    + ": the rest is C/C++ allocation outside both -- pinned "
                      "host buffers, an allocator arena, or a library cache")
        print("  verdict: " + ("; ".join(verdict) if verdict
                               else "no growth above 32 MiB this cycle"),
              flush=True)

    _prev = {"epoch": epoch, "smaps": smaps, "fmaps": fmaps, "t_mib": t_mib,
             "t_count": t_count, "types": types, "snapshot": snapshot}


def probe(epoch, label=""):
    if not enabled():
        return
    try:
        _probe_inner(epoch, label=label)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        print(f"[probe] disabled for the rest of this process: {type(exc).__name__}: {exc}",
              flush=True)
        os.environ["NNGPT_LEAK_PROBE"] = "0"
