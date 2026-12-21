import gc
import os

_PAGED_ATTRS = ("state1", "state2", "qmap1", "qmap2", "absmax1", "absmax2",
                "exp_avg", "exp_avg_sq", "max_exp_avg_sq")


def _env_on(name, default=True):
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _storage_key(value):
    try:
        storage = value.untyped_storage()
        return int(storage.data_ptr()), int(storage.nbytes())
    except Exception:
        pass
    try:
        return int(value.data_ptr()), int(value.numel()) * int(value.element_size())
    except Exception:
        return None


def _is_tensor(value):
    return hasattr(value, "numel") and hasattr(value, "element_size")


def unpage_bnb_optimizers():
    if not _env_on("NNGPT_BNB_UNPAGE", True):
        return False
    try:
        import torch
        from bitsandbytes.optim.optimizer import Optimizer8bit
    except Exception:
        return False
    current = getattr(Optimizer8bit, "get_state_buffer", None)
    if current is None or getattr(current, "_nngpt_unpaged", False):
        return False

    def get_state_buffer(self, p, dtype=torch.float32):
        return torch.zeros_like(p, dtype=dtype, device=p.device)

    get_state_buffer._nngpt_unpaged = True
    try:
        Optimizer8bit.get_state_buffer = get_state_buffer
    except Exception:
        return False
    print("[release] bitsandbytes paged optimizer buffers disabled "
          "(device-owned 8-bit state instead)", flush=True)
    return True


def _paged_registry():
    try:
        from bitsandbytes.functional import GlobalPageManager
    except Exception:
        return None
    manager = getattr(GlobalPageManager, "_instance", None)
    if manager is None:
        return None
    holder = getattr(manager, "paged_tensors", None)
    if isinstance(holder, list):
        return holder
    return None


def _drain_paged_registry(seen):
    holder = _paged_registry()
    if not holder:
        return 0, 0
    freed, count = 0, 0
    for value in holder:
        if not _is_tensor(value):
            continue
        key = _storage_key(value)
        count += 1
        if key is not None and key not in seen:
            seen.add(key)
            freed += key[1]
    holder.clear()
    return freed, count


def _optimizers(trainer):
    seen, out = set(), []
    stack = [getattr(trainer, "optimizer", None),
             getattr(trainer, "lr_scheduler", None)]
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))
        if hasattr(obj, "state") or hasattr(obj, "param_groups"):
            out.append(obj)
        for attr in ("optimizer", "_optimizer", "optim"):
            stack.append(getattr(obj, attr, None))
    return out


def _free_optimizer_state(trainer, seen):
    freed = 0
    for opt in _optimizers(trainer):
        state = getattr(opt, "state", None)
        if isinstance(state, dict):
            for param, entry in list(state.items()):
                if isinstance(entry, dict):
                    for key in list(entry.keys()):
                        value = entry[key]
                        if _is_tensor(value):
                            ident = _storage_key(value)
                            if ident is not None and ident not in seen:
                                seen.add(ident)
                                freed += ident[1]
                        entry[key] = None
                    entry.clear()
            state.clear()
        groups = getattr(opt, "param_groups", None)
        if isinstance(groups, list):
            for group in groups:
                if isinstance(group, dict):
                    group["params"] = []
            groups.clear()
        for attr in _PAGED_ATTRS:
            if hasattr(opt, attr):
                try:
                    setattr(opt, attr, None)
                except Exception:
                    pass
        for attr in ("page_mng", "_page_mng"):
            manager = getattr(opt, attr, None)
            holder = getattr(manager, "paged_tensors", None)
            if isinstance(holder, list) and holder:
                for value in holder:
                    if _is_tensor(value):
                        ident = _storage_key(value)
                        if ident is not None and ident not in seen:
                            seen.add(ident)
                            freed += ident[1]
                holder.clear()
        holder = getattr(opt, "paged_tensors", None)
        if isinstance(holder, list):
            holder.clear()
    return freed


def _reset_bitsandbytes_registry():
    try:
        from bitsandbytes.optim import GlobalOptimManager
    except Exception:
        return False
    try:
        manager = GlobalOptimManager.get_instance()
    except Exception:
        return False
    cleared = False
    for attr in ("pid2config", "index2config", "module_weight_config_triple"):
        holder = getattr(manager, attr, None)
        if isinstance(holder, dict) and holder:
            holder.clear()
            cleared = True
        elif isinstance(holder, list) and holder:
            holder.clear()
            cleared = True
    if getattr(manager, "optimizer", None) is not None:
        manager.optimizer = None
        cleared = True
    return cleared


def _drop_accelerate_state(trainer):
    for attr in ("accelerator", "_accelerator"):
        acc = getattr(trainer, attr, None)
        if acc is None:
            continue
        for coll in ("_models", "_optimizers", "_schedulers", "_dataloaders",
                     "_custom_objects"):
            holder = getattr(acc, coll, None)
            if isinstance(holder, list):
                holder.clear()
            elif isinstance(holder, dict):
                holder.clear()
        try:
            free = getattr(acc, "free_memory", None)
            if callable(free):
                free()
        except Exception:
            pass


def _close_datasets(trainer):
    for attr in ("train_dataset", "eval_dataset"):
        ds = getattr(trainer, attr, None)
        if ds is None:
            continue
        for obj in (ds, getattr(ds, "data", None)):
            fn = getattr(obj, "cleanup_cache_files", None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass
        try:
            setattr(trainer, attr, None)
        except Exception:
            pass


def release_trainer(trainer, label=""):
    if trainer is None or not _env_on("NNGPT_RELEASE_TRAINER", True):
        return
    try:
        seen = set()
        freed = _free_optimizer_state(trainer, seen)
        paged_bytes, paged_count = _drain_paged_registry(seen)
        freed += paged_bytes
        bnb = _reset_bitsandbytes_registry()
        _drop_accelerate_state(trainer)
        if _env_on("NNGPT_RELEASE_TRAINER_DATASETS", True):
            _close_datasets(trainer)
        for attr in ("optimizer", "lr_scheduler", "callback_handler",
                     "data_collator", "model_wrapped"):
            try:
                setattr(trainer, attr, None)
            except Exception:
                pass
        gc.collect()
        where = f" ({label})" if label else ""
        extra = ""
        if paged_count:
            extra += f"; {paged_count} paged buffer(s) unregistered"
        if bnb:
            extra += "; bitsandbytes registry cleared"
        print(f"[release]{where} optimizer state dropped: "
              f"{freed / 2**20:.0f} MiB" + extra, flush=True)
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        print(f"[release] skipped: {type(exc).__name__}: {exc}", flush=True)
