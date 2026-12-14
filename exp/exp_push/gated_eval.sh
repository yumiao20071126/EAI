#!/bin/bash
# Run val evaluations with 4 workers only while run B is in a training phase (its 4 env workers idle) with enough
# training time left, so that my total env workers stay <= 6 (run B 4 + sort 2). One job = one learn.evaluate call.
# usage: gated_eval.sh <gate_log> <jobs_file> [min_remaining_s]
#   jobs_file lines: ckpt task method seed_start n condition
cd /home/qhhu/yushi/proj
export MUJOCO_GL=egl
GATE=$1; JOBS=$2; MINREM=${3:-120}
while read -r CK T M S N C; do
  [ -z "$CK" ] && continue
  while true; do
    last=$(grep -v "^\s*$" "$GATE" | tail -1)
    rem=$(echo "$last" | python3 -c "
import re, sys
l = sys.stdin.read()
m = re.search(r'^\[train\] ep \d+ step (\d+)/(\d+) .*\(([0-9.]+)s/it\)', l)
print(int((int(m.group(2)) - int(m.group(1))) * float(m.group(3))) if m else -1)")
    if [ "$rem" -ge "$MINREM" ]; then break; fi
    sleep 5
  done
  echo "[gated] $(date -u +%H:%M:%S) start $M $C $S+$N (gate remaining ~${rem}s)"
  /home/qhhu/yushi/proj/.venv/bin/python -m learn.evaluate --policy learned --ckpt $CK --task $T --condition $C \
     --seed-start $S --num-episodes $N --num-workers 4 --name exp_push_${T}_val --method "$M" \
     --notes "exp_push val: $M" 2>&1 | grep -E "^\[eval\] .*(/nominal|/real_perturb):|ERROR|Traceback"
done < "$JOBS"
echo "[gated] all done $(date -u +%H:%M:%S)"
