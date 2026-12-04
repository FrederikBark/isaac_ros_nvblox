#!/bin/bash
P=$(dirname "$(readlink -f "$0")")
OUT=${RESULTS:-$HOME/bags/tunnel_loop/results}/sam_coarse15
export PYTHONPATH=
$HOME/ISAAC_ROS_WS/venvs/sam/bin/python $P/sam_keyframes.py ${RESULTS:-$HOME/bags/tunnel_loop/results}/kf_coarse15 $OUT > $P/sam_all.log 2>&1 &
PID=$!; peak=0
while kill -0 $PID 2>/dev/null; do
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ $m -gt $peak ] && peak=$m
  if [ $m -gt 6600 ]; then kill -9 $PID; echo "WATCHDOG KILL at $m MiB"; fi
  sleep 0.2
done
wait $PID; echo "exit $? GPU total peak $peak MiB"; grep -E "^[0-9]+/|^done" $P/sam_all.log | tail -3
