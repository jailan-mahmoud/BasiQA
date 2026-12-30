#!/usr/bin/env bash
# Run baseline rounds one after another on this machine, detached from the terminal.
#   tools/run_rounds_queue.sh 1 6             # rounds 1..6
#   WAIT_PID=528178 tools/run_rounds_queue.sh 1 6   # first wait for a running job to exit
#   OPT=options/train/IQA/train_fthnet_baseline60k.yml RUN=FTHNet_L_baseline60k tools/run_rounds_queue.sh 0 9
#     # another config: OPT is the options file, RUN the run name (rounds are <RUN>_r<R>)
# Each round resumes if it was interrupted and is skipped if already finished.
# While the queue runs, the system may not sleep, idle-suspend or suspend on lid close (systemd-inhibit):
# a suspend during training left the NVIDIA driver needing a reboot (Xid 31/154, 23 Dec 2026).
# The queue stops at the first round that exits without its final checkpoint.
# Log: experiments/<RUN>_queue.log. Stop: pkill -f run_rounds_queue.sh,
# then stop the current round with pkill -f "name=<RUN>_r<R>".
set -euo pipefail
cd "$(dirname "$0")/.."
FIRST=${1:?first round}
LAST=${2:?last round}
OPT=${OPT:-options/train/IQA/train_fthnet_baseline.yml}
RUN=${RUN:-FTHNet_L_baseline}
export OPT RUN
if [[ -z "${QUEUE_DETACHED:-}" ]]; then
  QUEUE_DETACHED=1 setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --who=BasiQA \
    --why="training $RUN rounds $1-$2" --mode=block \
    "$0" "$@" >> "experiments/${RUN}_queue.log" 2>&1 < /dev/null &
  echo "queue started (pid $!), log: experiments/${RUN}_queue.log"
  exit 0
fi

PY=${PY:-$HOME/miniconda3/envs/basiqa/bin/python}
log() { echo "$(date '+%F %T') $*"; }

if [[ -n "${WAIT_PID:-}" ]]; then
  log "waiting for pid $WAIT_PID to exit"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi

for R in $(seq "$FIRST" "$LAST"); do
  NAME=${RUN}_r$R
  DONE=experiments/$NAME/models/${R}_net_g_latest.pth
  if [[ -f $DONE ]]; then log "round $R already finished, skipping"; continue; fi
  log "round $R starting"
  set +e
  "$PY" -W ignore basiqa/train_multi.py -opt "$OPT" \
    --auto_resume --force_yml "round_ids=[$R]" "name=$NAME" train:pbar=false \
    >> "experiments/$NAME.out" 2>&1 < /dev/null
  STATUS=$?
  set -e
  if [[ $STATUS -ne 0 || ! -f $DONE ]]; then
    log "round $R failed (exit $STATUS); see experiments/$NAME.out. Queue stopped."
    exit 1
  fi
  log "round $R finished"
done
log "all rounds $FIRST-$LAST finished"
