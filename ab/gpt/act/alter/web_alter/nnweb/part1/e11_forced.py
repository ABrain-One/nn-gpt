"""E11 generation (4 Nov): the LLM adds ONE given block to the network and changes nothing else (forced block).
Reuses edit_fewshot.py unchanged (E7/E9/E10 pipeline: edit format, smoke test on 2 real batches, up to 2 repairs,
protected functions checked) with three replacements made here: the system and user prompts ask to add exactly the
given block; no few-shot examples (they would invite other changes); the block (name, reason, evidence sentence for
web blocks, implementation) is the per-network note (--extra_info). Run from ~/nn-gpt-exp5 with
PYTHONPATH=~/nn-gpt-exp5; arguments as edit_fewshot (--extra_info ARM_blocks.json --name ARM)."""
from ab.gpt.util.knowledge.exp5 import edit_fewshot as ef

ef.SYSTEM = """You are an expert PyTorch neural network architect. You are given one model for CIFAR-10 image \
classification and one building block. Add exactly this block to the model, where it fits the architecture, so that \
the model becomes more accurate after exactly @EPOCHS@ epochs of training. Change nothing else.

Return the smallest set of edits that adds the block, as <edit> blocks:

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

Rules: add only the given block (use the given implementation and define it in the file, or use torch.nn when it is \
a torch.nn class) and only the lines needed to call it. Do not change, add or remove any other layer, width, depth or \
block. Keep class Net, supported_hyperparameters, train_setup and learn exactly as they are. Hyperparameters and the \
input pipeline are fixed; use only names the file already reads from prm. Use only PyTorch and torchvision, no \
pretrained weights. Define or import every name you use. Never hard-code the input resolution.

Give one short <reason> block after your edits that says where you added the block. Begin your answer with <edit> \
and write no prose before it."""
ef.USER = """Baseline model:

<nn>
@CODE@
</nn>
@EXAMPLES@@KNOW@
Add this block to the model and change nothing else."""
ef.KNOW_HEAD = "\nBLOCK TO ADD:\n"
ef.examples_for = lambda row, pool, n=2, max_changed=60: ("", [])

if __name__ == "__main__":
    ef.main()
