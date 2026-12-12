#!/bin/sh
# Status of the VHS/CTR baseline run. Stop it with:  kill -- -$(cat out/run.pid)   (kills the whole process group)
cd "$(dirname "$0")"
grep -v "Warning\|meshgrid" out/run_full.log | tail -2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
echo "workers alive: $(ps -eo args | grep -c '[v]hs_baseline/d2env')"
