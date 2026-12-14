#!/bin/bash
# Pause MY cont training subprocess (SIGSTOP) near its end until my side eval (pid $1) finishes, so that cont's
# 6-worker val never overlaps with the side eval's workers (keeps me <= 6 env workers). Own processes only.
EVALPID=$1; TRPID=$2
LOG=/home/qhhu/yushi/proj/exp/exp_sort/cont.log
cur() { awk '/-> expect (GPU|CPU)/{buf=""} {buf=buf"\n"$0} END{print buf}' $LOG; }
until cur | grep -qE "step (3[5-9]|[4-9][0-9])00/|train\] done" || ! kill -0 $EVALPID 2>/dev/null; do sleep 2; done
if kill -0 $EVALPID 2>/dev/null; then
  kill -STOP $TRPID && echo "$(date -u +%H:%M:%S) paused cont training $TRPID"
  while kill -0 $EVALPID 2>/dev/null; do sleep 2; done
  kill -CONT $TRPID && echo "$(date -u +%H:%M:%S) resumed cont training $TRPID"
else
  echo "$(date -u +%H:%M:%S) side eval already finished, nothing to do"
fi
