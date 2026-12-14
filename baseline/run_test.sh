#!/bin/bash
# FINAL TEST runs (seeds 100000-100099) with frozen parameters. Usage: ./run_test.sh "nominal real_perturb"
cd /home/qhhu/yushi/proj/baseline
CONDS=${1:-"nominal real_perturb"}
for c in $CONDS; do
  for m in rule_based rule_based_front; do
    for t in lift stack sort; do
      /home/qhhu/yushi/proj/.venv/bin/python eval_baseline.py --method $m --task $t --condition $c \
          --seeds 100000:100100 --workers 6 --videos 2 --tag "" > runs/test_${m}_${t}_${c}.log 2>&1
      grep -E "^rule_based|Traceback|Error" runs/test_${m}_${t}_${c}.log
    done
  done
done
echo TEST_DONE $CONDS
