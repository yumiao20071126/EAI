#!/bin/bash
# wait for driver A (teacher + baselines) to finish, then run the students (sort first), then the optional ablations
cd /home/qhhu/yushi/proj
until grep -q "ALL_DONE" exp/confirm_eval/logs/driver_A.log; do sleep 10; done
bash exp/confirm_eval/run_cells.sh students_sort students_stack students_lift abl_lift abl_stack
