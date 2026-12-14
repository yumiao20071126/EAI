#!/bin/bash
# After the hard_perturb test evals: (1) diagnostics of bc and bc_dagger on val seeds 50000-50099 (both conditions),
# (2) delete my intermediate training data (checkpoints/logs kept), (3) training-seed replicates 1 and 2 of the final
# recipe, sequentially, each followed by its ONE test evaluation (nominal, real_perturb, hard_perturb) and deletion of
# its training data.
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
PY=/home/qhhu/yushi/proj/.venv/bin/python
while kill -0 $1 2>/dev/null; do sleep 5; done
echo "$(date -u +%H:%M:%S) hard evals done -> diagnostics"
for tag in bc:exp/exp_sort/main/ckpt/iter0/ckpt_last.pt bc_dagger:exp/exp_sort/cont/ckpt/iter7/ckpt_last.pt; do
  name=${tag%%:*}; ck=${tag#*:}
  for c in nominal real_perturb; do
    $PY exp/exp_sort/analyze.py online --ckpt $ck --condition $c --seed-start 50000 --num-episodes 100 --workers 6 \
      --out exp/exp_sort/analysis/final_$name > exp/exp_sort/analysis_final_${name}_$c.log 2>&1
  done
done
echo "$(date -u +%H:%M:%S) diagnostics done; disk before cleanup: $(du -sh exp/exp_sort | cut -f1)"
rm -rf exp/exp_sort/main/data exp/exp_sort/cont/data exp/exp_sort/extra
echo "$(date -u +%H:%M:%S) deleted main/data, cont/data, extra (checkpoints kept); disk: $(du -sh exp/exp_sort | cut -f1)"
for rep in 1 2; do
  exp/exp_sort/replicate.sh $rep 7 6 > exp/exp_sort/rep$rep.log 2>&1 || { echo "rep$rep FAILED"; continue; }
  ck=exp/exp_sort/rep$rep/cont/ckpt/iter7/ckpt_last.pt
  exp/exp_sort/run_test.sh bc_dagger_seed$rep $ck exp_sort_seeds \
    "exp_sort training-seed replicate $rep of the final bc_dagger recipe (own training seeds, torch seed $rep), iteration 7, no val selection; ckpt $ck" \
    nominal real_perturb hard_perturb > exp/exp_sort/test_rep$rep.log 2>&1
  echo "$(date -u +%H:%M:%S) rep$rep tested; disk: $(du -sh exp/exp_sort | cut -f1)"
  rm -rf exp/exp_sort/rep$rep/main/data exp/exp_sort/rep$rep/extra exp/exp_sort/rep$rep/cont/data
  echo "$(date -u +%H:%M:%S) rep$rep data deleted; disk: $(du -sh exp/exp_sort | cut -f1)"
done
echo "$(date -u +%H:%M:%S) final chain done"
