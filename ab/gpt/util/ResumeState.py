import os
from pathlib import Path

STAMP_PREFIX = "epoch_"
STAMP_SUFFIX = ".done"


def stamped_epochs(state_dir):
    if not state_dir:
        return 0
    base = Path(state_dir)
    n = 0
    while (base / f"{STAMP_PREFIX}{n}{STAMP_SUFFIX}").exists():
        n += 1
    return n


def _has_adapter(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return False
    if (directory / "adapter_config.json").is_file():
        return True
    for found in directory.rglob("adapter_config.json"):
        if found.is_file():
            return True
    return False


def completed_epochs(epoch_root, base_model_name=None):
    if not epoch_root:
        return 0
    root = Path(epoch_root)
    if not root.is_dir():
        return 0
    n = 0
    while True:
        candidate = root / f"A{n}"
        if base_model_name:
            exact = candidate / base_model_name
            if (exact / "adapter_config.json").is_file():
                n += 1
                continue
        if not _has_adapter(candidate):
            return n
        n += 1


def highest_epoch_dir(epoch_root):
    if not epoch_root:
        return -1
    root = Path(epoch_root)
    if not root.is_dir():
        return -1
    highest = -1
    for child in root.iterdir():
        name = child.name
        if child.is_dir() and name.startswith("A") and name[1:].isdigit():
            highest = max(highest, int(name[1:]))
    return highest


def sync_stamps(state_dir, count):
    if not state_dir or count <= 0:
        return 0
    base = Path(state_dir)
    written = 0
    try:
        base.mkdir(parents=True, exist_ok=True)
        for epoch in range(count):
            stamp = base / f"{STAMP_PREFIX}{epoch}{STAMP_SUFFIX}"
            if not stamp.exists():
                stamp.write_text("")
                written += 1
    except Exception as exc:
        print(f"[resume] Could not write the progress stamps in {base}: {exc}",
              flush=True)
        return written
    if written:
        print(f"[resume] Rebuilt {written} missing progress stamp(s) in {base} "
              f"from the adapters on disk", flush=True)
    return written


def resolve_offset(epoch_root, state_dir, base_model_name=None):
    stamped = stamped_epochs(state_dir)
    on_disk = completed_epochs(epoch_root, base_model_name)
    resolved = max(stamped, on_disk)
    if resolved > stamped:
        sync_stamps(state_dir, resolved)
    return resolved


def state_dir_path(epoch_root=None):
    explicit = os.environ.get("NNGPT_CHUNK_STATE_DIR", "").strip()
    if explicit:
        return Path(explicit)
    if epoch_root:
        return Path(epoch_root).parent.parent / "chunk_state"
    return None
