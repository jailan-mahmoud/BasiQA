#!/usr/bin/env python3
"""Live progress bars for the baseline rounds, read from the training logs (training is not touched).

    python3 tools/watch_training.py            # refresh every 10 s; Ctrl+C to quit
    python3 tools/watch_training.py --once     # print once and exit
    python3 tools/watch_training.py --name FTHNet_L_baseline60k --total 60000   # the 60k re-run

Shows the round in progress (from experiments/<name>_queue.log), its iteration, speed,
time left and latest validation, plus a bar over all rounds.
"""
import argparse
import csv
import glob
import os
import re
import shutil
import sys
import time
from datetime import datetime, timedelta

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
EXP = os.path.join(ROOT, 'experiments')
NAME = 'FTHNet_L_baseline'  # run name; rounds are <NAME>_r<k>
TOTAL_ITER = 120000
ROUNDS = 10
ITER_RE = re.compile(r'^(\S+ \S+),\d+ INFO: .*iter:\s*([\d,]+).*time \(data\): ([\d.]+)')
START_RE = re.compile(r'^(\S+ \S+),\d+ INFO: Start training from epoch: \d+, iter: (\d+)')  # also after a resume


def bar(frac, width):
    frac = min(max(frac, 0.0), 1.0)
    full = int(frac * width)
    return '█' * full + ('▌' if frac * width - full >= 0.5 else '') + '·' * (width - full - (frac * width - full >= 0.5))


def tail_lines(path, size=20000):
    with open(path, 'rb') as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - size))
        return f.read().decode('utf-8', 'replace').replace('\r', '\n').splitlines()


def finished(r):
    return os.path.exists(os.path.join(EXP, f'{NAME}_r{r}', 'models', f'{r}_net_g_latest.pth'))


def current_round():
    log = os.path.join(EXP, f'{NAME}_queue.log')
    if os.path.exists(log):
        for line in reversed(tail_lines(log)):
            m = re.search(r'round (\d+) starting', line)
            if m:
                return int(m.group(1))
    outs = sorted(glob.glob(os.path.join(EXP, f'{NAME}_r*.out')), key=os.path.getmtime)
    return int(re.search(r'_r(\d+)\.out$', outs[-1]).group(1)) if outs else None


def latest_val(r):
    path = os.path.join(EXP, f'{NAME}_r{r}', 'val_history.csv')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = [row for row in csv.DictReader(f) if int(row['round']) == r]
    return rows[-1] if rows else None


def running():
    return os.system('pgrep -f "basiqa/train_multi.py" > /dev/null') == 0


def render():
    width = max(20, min(50, shutil.get_terminal_size().columns - 40))
    r = current_round()
    lines = [f'{NAME}   {datetime.now():%Y-%m-%d %H:%M:%S}   '
             f'training {"RUNNING" if running() else "NOT RUNNING"}', '']
    it, sec = 0, 0.40
    if r is not None and not finished(r):
        out = os.path.join(EXP, f'{NAME}_r{r}.out')
        stamp = None
        if os.path.exists(out):
            for line in reversed(tail_lines(out)):
                m = ITER_RE.search(line)
                if m:
                    stamp, it, sec = m.group(1), int(m.group(2).replace(',', '')), float(m.group(3))
                    break
                m = START_RE.search(line)  # (re)started, no progress line yet
                if m:
                    stamp, it = m.group(1), int(m.group(2))
                    break
        if stamp and running():  # the log only has every 1000th iteration: estimate from the elapsed time
            elapsed = (datetime.now() - datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S')).total_seconds()
            it = min(TOTAL_ITER, it + min(int(elapsed / sec), 999))
        left = timedelta(seconds=int((TOTAL_ITER - it) * sec))
        lines.append(f'Round {r}  {bar(it / TOTAL_ITER, width)} {100 * it / TOTAL_ITER:5.1f}%  '
                     f'{it:,}/{TOTAL_ITER:,}')
        lines.append(f'         {sec:.3f} s/iter, about {left} left, '
                     f'ends ~{datetime.now() + left:%a %H:%M}  (last log line {stamp[11:] if stamp else "-"})')
        val = latest_val(r)
        if val:
            lines.append(f'         last validation @ {int(val["iter"]):,}: SRCC {float(val["SRCC"]):.4f}  '
                         f'PLCC {float(val["PLCC"]):.4f}  RMSE {100 * float(val["RMSE"]):.2f}')
    done = sum(finished(k) for k in range(ROUNDS))
    overall = (done + (it / TOTAL_ITER if r is not None and not finished(r) else 0)) / ROUNDS
    remaining = (ROUNDS - done) * TOTAL_ITER - (it if r is not None and not finished(r) else 0)
    eta = timedelta(seconds=int(remaining * sec))
    lines += ['', f'All     {bar(overall, width)} {100 * overall:5.1f}%  {done}/{ROUNDS} rounds done',
              f'         all rounds end ~{datetime.now() + eta:%a %d %b %H:%M}' if remaining else '         all rounds done']
    return '\n'.join(lines)


def main():
    global NAME, TOTAL_ITER
    p = argparse.ArgumentParser()
    p.add_argument('--once', action='store_true')
    p.add_argument('--every', type=float, default=10)
    p.add_argument('--name', default=NAME, help='run name (rounds are <name>_r<k>)')
    p.add_argument('--total', type=int, default=TOTAL_ITER, help='iterations per round')
    args = p.parse_args()
    NAME, TOTAL_ITER = args.name, args.total
    if args.once:
        print(render())
        return
    try:
        while True:
            sys.stdout.write('\033[H\033[J' + render() + '\n\n(Ctrl+C to quit; training keeps running)\n')
            sys.stdout.flush()
            time.sleep(args.every)
    except KeyboardInterrupt:
        print()


if __name__ == '__main__':
    main()
