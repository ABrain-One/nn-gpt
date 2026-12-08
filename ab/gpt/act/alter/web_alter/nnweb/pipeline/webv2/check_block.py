"""Import a block file, instantiate one class with guessed arguments and run one forward pass on the CPU.

Run as a subprocess (code from the web can crash or hang):
    CUDA_VISIBLE_DEVICES= python -m ab.gpt.util.knowledge.webv2.check_block FILE CLASS
Prints one line "CHECK_RESULT {json}" with import_ok, init_ok, forward_ok, error.
"""
import importlib.util
import inspect
import json
import re
import sys

CH = 32


def guess(name, param):
    n = name.lower()
    if param.default is not inspect.Parameter.empty:
        return param.default
    if "kernel" in n:
        return 3
    if "stride" in n or "dilation" in n or "groups" in n:
        return 1
    if "head" in n:
        return 4
    if "ratio" in n or "reduction" in n or "expan" in n:
        return 4
    if "drop" in n or "prob" in n:
        return 0.0
    return CH  # channels, dim, planes, features, width ...


def main():
    path, cls = sys.argv[1], sys.argv[2]
    res = dict(import_ok=False, init_ok=False, forward_ok=False, error="", input="")
    try:
        import torch
        spec = importlib.util.spec_from_file_location("block_under_test", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res["import_ok"] = True
        C = getattr(mod, cls)
        params = [p for p in list(inspect.signature(C.__init__).parameters.values())[1:]
                  if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
        kwargs = {p.name: guess(p.name, p) for p in params if p.default is inspect.Parameter.empty}
        m = C(**kwargs).eval()
        res["init_ok"] = True
        res["init_args"] = {k: str(v) for k, v in kwargs.items()}
        cin = next((int(v) for k, v in kwargs.items() if re.fullmatch(r"in_?(chans|channels|planes|features)|dim|channels", k)), None)
        if cin is None:
            cin = next((p.default for p in params if re.fullmatch(r"in_?(chans|channels)", p.name) and isinstance(p.default, int)), CH)
        for shape in ((2, cin, 16, 16), (2, 16, cin)):
            try:
                with torch.no_grad():
                    m(torch.randn(*shape))
                res["forward_ok"], res["input"], res["error"] = True, str(shape), ""
                break
            except Exception as e:  # noqa: BLE001
                res["error"] = f"forward {shape}: {type(e).__name__}: {e}"[:300]
    except BaseException as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"[:300]
    print("CHECK_RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
