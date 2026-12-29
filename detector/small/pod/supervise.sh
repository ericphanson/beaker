#!/bin/bash
# Trains the small detector on a rented machine without anybody watching.
#
#     cd /work && supervise.sh OUT PHOTOS GPUS [ARGUMENTS OF train.py ...]
#
# The working directory has the photos and labels in data, and D-FINE's code in D-FINE.
# It starts the training again after a crash or if it hangs, at most five times, and writes a line to OUT/status.txt every
# minute (status.py). At the end, finish.py evaluates the weights, and OUT/done.txt says that the results can be fetched.
# The machine then waits for keep.sh, which fetches them and ends it. Its time limit is the fallback.
out=$1 photos=$2 gpus=$3
shift 3
here=$(cd "$(dirname "$0")" && pwd)
small=$(dirname "$here")
mkdir -p "$out"
say() { echo "$(date -u +%FT%TZ) $*" >> "$out/supervisor.log"; }
rm -f "$out/done.txt"
echo training > "$out/phase.txt"
echo 0 > "$out/crashes.txt"
(while true; do
    python "$here/status.py" "$out" "$photos" > "$out/status.tmp" 2> "$out/status.err" && mv "$out/status.tmp" "$out/status.txt"
    sleep 60
done) &
# The validation, in a process of its own. If it crashes, it goes on with the weights that it has not measured yet.
(until python "$small/follow.py" "$out" --data data --dfine D-FINE --photos "$photos" >> "$out/follow.log" 2>&1; do sleep 60; done) &
follower=$!
ended() { [ -e "$out/final.pth" ] || [ -e "$out/stop.txt" ]; }
until ended; do
    rm -f "$out/last.tmp"
    say "starting, crashes so far: $(cat "$out/crashes.txt")"
    start=(python)
    [ "$gpus" -gt 1 ] && start=(torchrun --standalone --nproc-per-node "$gpus")
    setsid "${start[@]}" "$small/train.py" --data data --dfine D-FINE --out "$out" --photos "$photos" "$@" >> "$out/train.log" 2>&1 &
    run=$!
    touch "$out/alive"
    while kill -0 $run 2> /dev/null; do
        sleep 10
        # Compiling takes a few minutes. Anything longer than that is a deadlock.
        if [ -z "$(find "$out/log.jsonl" "$out/alive" -newermt '-25 minutes' 2> /dev/null)" ]; then
            say "no progress for 25 minutes, ending the training"
            kill -9 -- -$run
        fi
    done
    wait $run
    say "the training ended with status $?"
    ended && break
    pkill -9 -f small/train.py
    crashes=$(($(cat "$out/crashes.txt") + 1))
    echo $crashes > "$out/crashes.txt"
    if [ "$crashes" -gt 5 ]; then
        echo "more than five crashes" > "$out/stop.txt"
        break
    fi
    sleep 15
done
echo "final evaluation" > "$out/phase.txt"
timeout 1200 tail --pid=$follower -f /dev/null
say "final evaluation"
timeout 2400 python "$here/finish.py" "$out" > "$out/finish.log" 2>&1
say "evaluation ended with status $?"
echo finished > "$out/phase.txt"
python "$here/status.py" "$out" "$photos" > "$out/status.txt"
(cd "$out" && sha256sum -- *.pth *.parquet *.jsonl *.txt *.log 2> /dev/null > SHA256SUMS)
date -u +%FT%TZ > "$out/done.txt"
