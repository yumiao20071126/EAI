#!/bin/bash
# validation sweep (seeds 50000-50059) for both methods; never touches test seeds
cd /home/qhhu/yushi/proj/baseline
for m in rule_based rule_based_front; do
  for t in lift stack sort; do
    for c in nominal real_perturb; do
      /home/qhhu/yushi/proj/.venv/bin/python eval_baseline.py --method $m --task $t --condition $c --seeds 50000:50060 --workers 6 --tag _val 2>&1 | grep -E "^rule_based|Traceback|Error" 
    done
  done
done
echo SWEEP_DONE
