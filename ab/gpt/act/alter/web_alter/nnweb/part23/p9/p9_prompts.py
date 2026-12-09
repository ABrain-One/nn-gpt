COMMON = """You are a neural-architecture designer. You are given the strongest CIFAR-10 image classifiers of a \
large dataset of trained networks. They are built on torchvision backbones with ImageNet-pretrained weights and are \
fine-tuned on CIFAR-10 for exactly one epoch; you see their size and their accuracy after that one epoch, and the \
model to improve. You are also given two DONOR networks from other families of the same dataset (DONOR A and DONOR B), \
with their accuracy after one epoch. The TRAINING IS FIXED: every design is trained with exactly the \
supported_hyperparameters, train_setup and learn functions of the model to improve (SGD with momentum 0.9 at a \
constant learning rate 0.01 for all parameters, gradient clipping 3.0, batch 32, 256 x 256 inputs with random flips, \
one epoch). Keep these three functions exactly as they are, character for character, and keep every helper they use.

"""

TASK_C = """Your task: design a NEW architecture that beats the model to improve after exactly one epoch with the \
fixed training, by COMBINING IDEAS FROM DIFFERENT NETWORKS. Take at least one key structural idea from DONOR A and at \
least one from DONOR B (for example a block type, a connection pattern, a way of fusing or pooling features, an \
attention or gating mechanism) and integrate them with the model to improve into one coherent architecture. The \
donors may be weaker or built differently; take their ideas, not their weights or their training. Then analyse and \
design.

"""

TASK_S = """Your task: design a NEW architecture that beats the model to improve after exactly one epoch with the \
fixed training. First analyse the strong models and the model to improve, then design.

"""

RULES = """Rules: class Net with the constructor Net(in_shape, out_shape, prm, device); at most 30,000,000 parameters \
in total (the model to improve has 20.1M). Use only PyTorch and torchvision; pretrained weights only from torchvision \
with weights="DEFAULT" (ImageNet); no other downloads, no other data. Define or import every name you use. Do not \
hard-code the input resolution; derive what you need from the input tensor. Designs that are too similar to an \
existing model, to the model to improve or to your earlier designs are rejected.

"""

RET_C = """Return the complete file in a single <nn> block, then one short <reason> block that names (1) the idea \
taken from DONOR A, (2) the idea taken from DONOR B, and (3) why the combination should raise the accuracy. Begin your \
answer with <nn> and write no prose before it."""

RET_S = """Return the complete file in a single <nn> block, then one short <reason> block: what you changed, what you \
took from which model, and why it should raise the accuracy. Begin your answer with <nn> and write no prose before it."""

P9_SYSTEM = COMMON + (TASK_C if ARM == "C" else TASK_S) + RULES + (RET_C if ARM == "C" else RET_S)

P9_REPAIR = """Your model below does not meet a requirement.

<nn>
@CODE@
</nn>

Problem: @ERR@
@WHERE@
Fix the problem. Return the complete corrected file in a single <nn> block and a short <reason> block. Keep \
supported_hyperparameters, train_setup and learn exactly as in the model to improve. Never delete or weaken error \
checks and never disable parts of the model.""" + (" Keep the ideas you combined from DONOR A and DONOR B." if ARM == "C" else "")

ef.SYSTEM, ef.REPAIR = P9_SYSTEM, P9_REPAIR
