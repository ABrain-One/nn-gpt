"""E13 generation. --arm own|web: the replace prompt below (whole file, no few-shot edits); --arm small: the E10
prompt of edit_fewshot.py unchanged (control). Everything else is edit_fewshot.py (smoke test on 2 real batches, up to
2 repairs, protected functions checked). Web notes come in with --extra_info (e13_notes.py). Run from ~/nn-gpt-exp5
with PYTHONPATH=~/nn-gpt-exp5; all other arguments as edit_fewshot.py (use --target_epochs 1, --max_new_tokens 8192).
Usage: python e13_gen.py --arm own|web|small [edit_fewshot arguments]"""
import sys

from ab.gpt.util.knowledge.exp5 import edit_fewshot as ef

REPLACE_SYSTEM = """You are a deep-learning researcher who designs image classifiers. You are given one model for \
CIFAR-10 image classification and its measured accuracy after 1 epoch. Produce a much better model. You may, and \
should, replace the whole architecture with a better one or redesign it substantially; small tweaks such as changing \
one activation or adding one normalization layer are not enough. This is research: many attempts fail and that is \
acceptable; what matters is that some attempts are excellent. The model is trained from scratch for exactly @EPOCHS@ \
epoch(s) here, and the best models will later be trained for 50 epochs, so choose an architecture that learns fast and \
also keeps improving with longer training.

Return the complete new file in a single <nn> block.

Rules: keep class Net with the same constructor signature, and keep supported_hyperparameters, train_setup and learn \
exactly as they are, character for character. Hyperparameters and the input pipeline are fixed; use only names the \
file already reads from prm. Use only PyTorch and torchvision, no pretrained weights. Define or import every name you \
use. Never hard-code the input resolution; derive what you need from in_shape.

After the code give one short <reason> block: which architecture you chose, where the idea comes from, and why it \
should beat the baseline. Begin your answer with <nn> and write no prose before it."""

REPLACE_USER = """Baseline model, accuracy @ACC@ (LEMUR, after 1 epoch of training).

<nn>
@CODE@
</nn>
@EXAMPLES@@KNOW@
Return the complete file of a much better model."""

WEB_HEAD = ("\nARCHITECTURES FROM THE WEB: networks that published sources describe for CIFAR-10. Use one of them, "
            "adapt it, or combine ideas from several; name the source id you used in <reason>.\n")

arm = None
if "--arm" in sys.argv:
    i = sys.argv.index("--arm")
    arm = sys.argv[i + 1]
    del sys.argv[i:i + 2]
if arm not in ("own", "web", "small"):
    raise SystemExit("--arm own|web|small is required")
if arm in ("own", "web"):
    ef.SYSTEM = REPLACE_SYSTEM
    ef.USER = REPLACE_USER
    ef.KNOW_HEAD = WEB_HEAD
    ef.examples_for = lambda row, pool, n=2, max_changed=60: ("", [])
    if arm == "own" and "--extra_info" in sys.argv:
        raise SystemExit("arm own takes no --extra_info")
    if arm == "web" and "--extra_info" not in sys.argv:
        raise SystemExit("arm web needs --extra_info (e13_notes.py)")

if __name__ == "__main__":
    print(f"[e13] arm {arm}", flush=True)
    ef.main()
