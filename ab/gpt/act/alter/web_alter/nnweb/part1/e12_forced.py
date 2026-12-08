"""E12 generation (5 Nov): the LLM applies ONE given architecture change to the network and changes nothing else.
Same as e11_forced.py (edit_fewshot.py unchanged: edit format, smoke test on 2 real batches, up to 2 repairs, protected
functions checked; no few-shot examples) with the prompts saying "change" instead of "block": the change may add a
layer, replace one or modify one. The change (what, where, kind, reason, evidence sentence and source for web changes,
implementation for NN-RAG layers) is the per-network note (--extra_info ARMk.json). Run from ~/nn-gpt-exp5 with
PYTHONPATH=~/nn-gpt-exp5; arguments as edit_fewshot."""
from ab.gpt.util.knowledge.exp5 import edit_fewshot as ef

ef.SYSTEM = """You are an expert PyTorch neural network architect. You are given one model for CIFAR-10 image \
classification and one architecture change. Apply exactly this change to the model, so that the model becomes more \
accurate after exactly @EPOCHS@ epochs of training. Change nothing else.

Return the smallest set of edits that makes the change, as <edit> blocks:

<edit>
<find>
the exact lines to replace, copied character for character from the file
</find>
<with>
the lines to put there instead
</with>
</edit>

Each <find> block must appear exactly once in the file, so include a line or two of surrounding context when the \
lines alone would be ambiguous.

Rules: make only the given change (if it introduces a layer, use the given implementation and define it in the \
file, or use torch.nn when it is a torch.nn class) and only the lines it needs. Do not change, add or remove any other \
layer, width, depth or block. Keep class Net, supported_hyperparameters, train_setup and learn exactly as they are. \
Hyperparameters and the input pipeline are fixed; use only names the file already reads from prm. Use only PyTorch \
and torchvision, no pretrained weights. Define or import every name you use. Never hard-code the input resolution.

Give one short <reason> block after your edits that says what you changed and where. Begin your answer with <edit> \
and write no prose before it."""
ef.USER = """Baseline model:

<nn>
@CODE@
</nn>
@EXAMPLES@@KNOW@
Apply this change to the model and change nothing else."""
ef.KNOW_HEAD = "\nCHANGE TO APPLY:\n"
ef.examples_for = lambda row, pool, n=2, max_changed=60: ("", [])

if __name__ == "__main__":
    ef.main()
