#!/bin/bash
# E11 training on one GPU of the CVL cluster (amendment of 5 Nov 2026, before any E11 training): step 5 of e11_run.sh
# unchanged (retrain_exp.py, 2 epochs, web/own/originals interleaved in one session); only the machine and the paths
# differ (/w = /shared/ssd/home/b-aml/syed). Reason: .57's GPU is held by another user's job with no end time.
# Same code as .57 (nn-gpt *.py tree 9ac4e641, nn-dataset 150cefca, retrain_exp.py f6d9bd05). Generation and originals
# were made on .57; the generation is checked against its manifest first. Runs inside the job syed-e11.
set -u
E=/w/E11_qwen38_forced-block_web-vs-own-vs-original_10nets
export HOME=/w PYTHONUNBUFFERED=1
log() { echo "[$(date '+%F %T')] $*"; }
fail() { log "FAILED: $*"; exit 1; }
[ -e $E/training ] && fail "$E/training exists"
log "0/3 checks on $(hostname)"
(cd $E && md5sum -c --quiet manifest_generation.md5) || fail "generation differs from manifest_generation.md5"
[ "$(find $E/originals -name 'original_*.py' | wc -l)" -ge 50 ] || fail "originals incomplete"
[ "$(md5sum /w/thesis_evidence/retrain_exp.py | cut -c1-8)" = f6d9bd05 ] || fail "retrain_exp.py differs"
[ "$(cd /w/nn-gpt && find ab -name '*.py' | sort | xargs md5sum | md5sum | cut -c1-8)" = 9ac4e641 ] || fail "nn-gpt differs"
log "copy to local disk"
cp -a /w/nn-gpt /local/ && cp -a /w/.local /local/.local || fail "copy to /local"
rm -rf /local/nn-gpt/out
export PYTHONUSERBASE=/local/.local
cd /local/nn-gpt || fail "nn-gpt"
python3 -c "import importlib.metadata as m, torch, ab.nn; print('nn-dataset', m.version('nn-dataset'), '| torch', torch.__version__, '|', torch.cuda.get_device_name(0))" || fail "versions"
python3 -c "import ab.gpt.act.eval.Eval, ab.gpt.util.knowledge.run_eval_chunks; print('imports ok')" || fail "imports"
log "1/3 training (2 epochs, interleaved: web, own, originals)"
python3 /w/thesis_evidence/retrain_exp.py --out $E/training --epochs 2 --run web=$E/generation/web \
  --run own=$E/generation/own --originals $E/originals > $E/training.log 2>&1 || fail "training (see $E/training.log)"
tail -n 1 $E/training.log
log "2/3 lock"
chmod -R a-w $E/training && (cd $E && find training -type f | sort | xargs md5sum > $E/manifest_training.md5) \
  && log "manifest training: $(wc -l < $E/manifest_training.md5) files"
log "3/3 E11 TRAINING DONE"
