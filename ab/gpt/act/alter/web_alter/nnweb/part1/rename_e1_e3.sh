#!/bin/bash
# Rename the E1-E3 folders and their clearly attributable logs (3 Nov). No manifests exist for these runs; only
# folders and files are moved. Dry run by default; "apply" moves. Every move is appended to ~/RENAMES.txt.
cd ~ || exit 1
E1=E1_llama70b_single-shot_web-vs-noweb
E2=E2_llama70b_edit-repair_web-vs-noweb
E3=E3_llama70b_two-stage_web-vs-noweb_27nets
B=baselines_before-E1_sep-oct
MAP="
web_alter_runs $E1/runs
exp1_base.log $E1/exp1_base.log
exp1_web.log $E1/exp1_web.log
extra_info_v1.log $E1/extra_info_v1.log
web_alter_runs_exp2 $E2/runs
exp2_chain.log $E2/chain.log
web_alter_runs_exp3 $E3/runs
web_alter_runs_exp3_test $E3/tests
web_alter_runs_exp4_tests $E3/pipeline_v4_tests
pilot5_runs $E3/pilot_web-v1-v2_7nets
web_v2_pilot $E3/web_v2_builder_pilot
exp3_originals_56 $E3/originals_56
noise_56 $E3/noise_56
exp3_chain.log $E3/chain.log
exp3_originals.log $E3/originals.log
e2_exp3_originals.log $E3/originals_2epochs.log
pilot5_run.log $E3/pilot_run.log
pilot5_v1.log $E3/pilot_v1.log
pilot5_e2.log $E3/pilot_2epochs.log
noise_56.log $E3/noise_56.log
comprehension_v1.log $E3/comprehension_v1.log
rerun_oom.log $E3/rerun_oom.log
rerun_oom_57.log $E3/rerun_oom_57.log
baseline_results_2026-09-22 $B/2026-09-22
baseline_results_2026-09-28 $B/2026-09-28
baseline_e1.log $B/baseline_e1.log
baseline_run2.log $B/baseline_run2.log
"
bad=0
while read -r src dst; do
  [ -z "$src" ] && continue
  [ -e "$src" ] || { echo "missing ~/$src"; bad=1; }
  [ -e "$dst" ] && { echo "exists ~/$dst"; bad=1; }
  [ "$1" = apply ] || echo "~/$src -> ~/$dst"
done <<< "$MAP"
[ $bad = 0 ] || { echo "NOT READY, nothing moved"; exit 1; }
[ "$1" = apply ] || { echo "dry run OK (nothing moved); run again with: apply"; exit 0; }
mkdir -p $E1 $E2 $E3 $B
while read -r src dst; do
  [ -z "$src" ] && continue
  m=$(stat -c %a "$src"); [ -d "$src" ] && chmod u+w "$src"
  mv "$src" "$dst" && chmod "$m" "$dst" && echo "~/$src -> ~/$dst" >> ~/RENAMES.txt || { echo "FAILED at ~/$src"; exit 1; }
done <<< "$MAP"
echo "done: $(echo "$MAP" | grep -c .) moves appended to ~/RENAMES.txt"; ls -d ~/E1_* ~/E2_* ~/E3_* ~/baselines_*
