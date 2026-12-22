#!/usr/bin/env bash
# Train (or resume) one baseline round on this machine, detached from the terminal.
#   tools/run_round_local.sh 0        # round 0; log in experiments/FTHNet_L_baseline_r0.out
# Stop it with:  pkill -f "name=FTHNet_L_baseline_r0"   (rerun the same command to resume)
set -euo pipefail
cd "$(dirname "$0")/.."
R=${1:?round number}
PY=${PY:-$HOME/miniconda3/envs/basiqa/bin/python}
NAME=FTHNet_L_baseline_r$R
setsid nohup "$PY" -W ignore basiqa/train_multi.py -opt options/train/IQA/train_fthnet_baseline.yml \
  --auto_resume --force_yml "round_ids=[$R]" "name=$NAME" train:pbar=false \
  > "experiments/$NAME.out" 2>&1 < /dev/null &
echo "started round $R (pid $!), log: experiments/$NAME.out"
