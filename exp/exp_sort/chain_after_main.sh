#!/bin/bash
# After the main recipe finishes: (1) final TEST evals of bc (= main iter0, fixed by definition; nominal + real_perturb
# only, hard_perturb later after bc_dagger is frozen), (2) launch the DAgger continuation "cont" + its GPU watcher.
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
LOG=exp/exp_sort/main.log
until grep -q "\[dagger\] ===== iter 3" $LOG; do
  if ! pgrep -f "learn.dagger --task sort --out-dir exp/exp_sort/main" >/dev/null; then
    sleep 20; grep -q "\[dagger\] ===== iter 3" $LOG || { echo "$(date -u) main run died?"; exit 1; }
  fi
  sleep 10
done
echo "$(date -u +%H:%M:%S) main finished -> bc test evals"
exp/exp_sort/run_test.sh bc exp/exp_sort/main/ckpt/iter0/ckpt_last.pt exp_sort_test \
  "exp_sort bc: BC on 200 DART demos (183 successful kept; sigma 0.02 x U(0.5,1.5); perturb mix; seeds 20000-20199), 12 epochs (7392 steps, batch 64, cuda), conv encoder, cams front+left_wrist+right_wrist 96x128, chunk 10, n_exec 2, EMA ckpt_last; = learn.dagger iteration 0 of exp/exp_sort/main" \
  nominal real_perturb > exp/exp_sort/test_bc.log 2>&1
echo "$(date -u +%H:%M:%S) bc test evals done"
for c in nominal real_perturb; do
  /home/qhhu/yushi/proj/.venv/bin/python exp/exp_sort/analyze.py online --ckpt exp/exp_sort/main/ckpt/iter3/ckpt_last.pt \
    --condition $c --seed-start 50000 --num-episodes 100 --workers 6 --out exp/exp_sort/analysis/main_iter3 \
    > exp/exp_sort/analysis_main_iter3_$c.log 2>&1
done
echo "$(date -u +%H:%M:%S) iter3 analysis done"
CMD="/home/qhhu/yushi/proj/.venv/bin/python exp/exp_sort/dagger_ext.py --out-dir exp/exp_sort/cont \
 --init-ckpt exp/exp_sort/main/ckpt/iter3/ckpt_last.pt \
 --base-dirs exp/exp_sort/main/data/iter0 exp/exp_sort/main/data/iter1 exp/exp_sort/main/data/iter2 exp/exp_sort/main/data/iter3 exp/exp_sort/extra/demo2 \
 --iterations 7 --rollouts 150 --max-steps 4000 --seed-base 20000 --jpeg-quality 80 --num-workers 6 \
 --val-episodes 100 --results-name exp_sort_val --tag cont"
nohup $CMD --start-iter 4 > exp/exp_sort/cont.log 2>&1 &
sleep 2
nohup /home/qhhu/yushi/proj/.venv/bin/python exp/exp_sort/gpu_watch_ext.py exp/exp_sort/cont.log 4 7 "$CMD" \
  > exp/exp_sort/gpu_watch_cont.log 2>&1 &
echo "$(date -u +%H:%M:%S) cont launched"
