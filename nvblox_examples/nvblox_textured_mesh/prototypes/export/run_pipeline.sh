#!/bin/bash
# run_pipeline.sh <name> <mesh> <kf> [args]; GPU watchdog kills at 6600 MiB total
# output: $OUT/<name> (default: current directory), log $OUT/<name>.log
I=$(dirname "$(readlink -f "$0")"); P=$(readlink -f "$I/../.."); OUT=$(readlink -f "${OUT:-.}")
name=$1 mesh=$2 kf=$3; shift 3
m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
[ $m -gt 1500 ] && { echo "skip $name: GPU busy $m MiB"; exit 2; }
rm -rf $OUT/$name
cd $P && PYTHONPATH=$P $HOME/ISAAC_ROS_WS/venvs/sam/bin/python -m nvblox_textured_mesh.pipeline --mesh $mesh --keyframes $kf --out $OUT/$name --frame_id map --mode chunked "$@" > $OUT/$name.log 2>&1 &
pid=$!; peak=0
while kill -0 $pid 2>/dev/null; do
  m=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ $m -gt $peak ] && peak=$m
  if [ $m -gt 6600 ]; then echo "WATCHDOG kill $name at $m MiB"; pkill -P $pid; kill $pid; fi
  sleep 0.5
done
wait $pid; rc=$?
echo "== $name rc=$rc gpu_peak=${peak}MiB"; grep -E '"step": "(plan|export|simplified|texels|baked|done)"' $OUT/$name.log | cut -c1-300
exit $rc
