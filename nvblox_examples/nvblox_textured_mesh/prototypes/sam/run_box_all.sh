#!/bin/bash
P=$(dirname "$(readlink -f "$0")")
S=${RESULTS:-$HOME/bags/tunnel_loop/results}/sam_coarse15
export PYTHONPATH=; unset KF_IDS DEBUG_DIR
$HOME/ISAAC_ROS_WS/venvs/sam/bin/python $P/box_prompt.py ${RESULTS:-$HOME/bags/tunnel_loop/results}/coarse15_mesh/post_fine.ply \
  ${RESULTS:-$HOME/bags/tunnel_loop/results}/kf_coarse15 $S $S/${PROPOSALS:-objects_vis_e3}.npz vis_e3 ${OUTNAME:-box1} > $P/box_all.log 2>&1 &
PID=$!; peak=0
while kill -0 $PID 2>/dev/null; do
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ $m -gt $peak ] && peak=$m
  if [ $m -gt 6600 ]; then kill -9 $PID; echo "WATCHDOG KILL at $m MiB"; fi
  sleep 0.2
done
wait $PID; echo "exit $? GPU total peak $peak MiB"; grep -E "^[0-9]+/|^done" $P/box_all.log | tail -2
