# NNWeb: the code of the thesis experiments, as it ran

The code behind the M.Sc. thesis *Verify, Then Force: Turning Retrieved and LLM-Proposed Architecture Ideas into
Measurable Gains* (Computer Vision Lab, University of Würzburg), from Exp 4 on. It extends the `web_alter` package
(Exp 2 and 3, merged earlier). All experiments use LEMUR models of the NN Dataset on CIFAR-10.

This folder is an **archive of the files exactly as they ran**. They were not refactored, so their md5 still match
the pre-registered protocols of the thesis. Only new files are added; no existing file of the repository is changed.
A cleaned, reusable version of the designer loop can follow in a separate PR.

## Layout

| Folder | Content | Thesis |
|---|---|---|
| `pipeline/exp4/` | two-stage alter pipeline v4: the Exp 3 pipeline with the fixes of its audit (protected functions, output contract, repair messages) | Part I |
| `pipeline/webv2/` | web find-and-verify: web suggestions with their source sentence, support check, verified block code (`build.py`, `check_block.py`, `compare.py`); used by the Part I scripts `exp9_web.py`, `e11_prepare.py`, `e12_reader.py` | Part I |
| `pipeline/exp5/edit_fewshot.py` | whole-file edit generator with few-shot examples, smoke test and repairs; the generator every later experiment wraps | E7, E13-P13 |
| `pipeline/*.py` | block inventory v2, run analyses, extra-info audit, import repair | Part I |
| `part1/` | run, training and report scripts of Part I (`retrain_exp.py`: same-session interleaved retraining; `forced_alter*.py`; `e11_*`, `e12_*`; reports) | E1-E12 |
| `part23/eNN/` | per experiment: generator wrapper, round and runner scripts, selection, decision and report scripts | E13-E24, PC1 |
| `part23/pN/` | the same for the pretrained record (rl-bb-init-9afa16ef) | P0-P13 |

## The experiments in `part23/`

| Folder | What it does |
|---|---|
| e13 | whole web architectures forced vs. the LLM's own design, 27 networks |
| e14 | Gate 1: the five best E13 models vs. the from-scratch record; block diagnosis |
| e15 | four designer prompts from the record |
| e16, e16b | feedback loop continued; 2x2 architecture x training ablation |
| e17, e17c | architecture only, training fixed; fresh-session confirmation |
| e18, e18c, e18l, e18l2 | five generations of the E17 step; confirmation; 50-epoch checks |
| e19, e19c | refinement with repeated screening; confirmation |
| e20 | Part I's verified knowledge in the designer vs. without |
| e21 | withdrawn before any generation (kept for completeness) |
| e22, e23, e24 | fusion of the pretrained record, web vs. no web; web-quoted from-scratch designs; training recipe, web vs. no web |
| pc1 | the lab's accuracy predictor on 57 known 50-epoch trainings |
| p0, p1 | the pretrained record retrained as published; designer loop with free backbones |
| p2 | designer with the training fixed to the record's |
| p3, p4 | readout variants; replication crossed with a one-epoch recipe |
| p5 | forced essential changes vs. a plain request; code similarity (`p5_sim.py`, exact Jaccard of the NN Dataset's 7-token shingles) |
| p6, p8 | refinement of the new design; hyperparameter optimisation of record and design |
| p7 | four bands of required similarity to the record (`p7b/`: rounds 5-8 with the training functions restored) |
| p9 | combining ideas from two donor networks vs. a control |
| p10, p11 | EfficientNet-V2-S in the record; backbone x one-epoch recipe |
| p12, p13 | designer on the new best network; designer with the record's weakness analysis vs. without |

Every experiment was pre-registered; a folder holds the scripts with the md5 its protocol names. Shared helpers
(`retrain_exp_e14.py`, `p2_gen.py`, `p5_sim.py`, `e15_*.py`, `p1_waitmem.sh`, ...) are copied into each folder as they
were on the workstation, so each folder is complete on its own.

## Running the scripts

- They ran on the lab workstations from the home directory: the NNGPT working copy at `~/nn-gpt` and the generator
  worktree at `~/nn-gpt-exp5`, with the old import path `ab.gpt.util.knowledge.*` (the package moved to
  `ab.gpt.act.alter.web_alter` afterwards). To run them unchanged, check out a tree where these modules are at that
  path, or adapt the imports.
- LLM: an OpenAI-compatible vLLM endpoint (Qwen3.8-27B; Llama-3.3-70B and Qwen3.6-27B in Part I). The lab-internal
  URLs are written in the run scripts and can be changed there.
- Training: `retrain_exp_e14.py` trains the selected models interleaved in one session and waits while another
  process holds more than 4,000 MiB of GPU memory; `p1_waitmem.sh` waits for free GPU memory before a session.
- Data: CIFAR-10 in the repository's `data/` folder; the NN Dataset (`ab.nn`) for the library models and the code
  similarity signatures.

## Not included

Protocols, reports, logs, model weights and training histories: they are part of the thesis evidence packages, not of
this code repository. Generated models and their training statistics were contributed to the NN Dataset separately.
