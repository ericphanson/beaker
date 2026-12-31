"""Makes a browser run like one on a slower processor: python3 slow.py TEXT FACTOR

Stops all processes whose command contains TEXT, and those that they have started, for most of the time, so that each gets
1/FACTOR of it. The throttling of Chromium's DevTools only slows the page, but beaker does most of its work in web workers.
The process that draws goes on, because it stands in for a graphics chip here. Ends with the browser.
"""

import os
import signal
import sys
import time
from pathlib import Path

PERIOD = 0.012
text, factor = sys.argv[1], float(sys.argv[2])


def processes():
    found, parents = set(), {}
    for folder in Path("/proc").iterdir():
        if folder.name.isdigit() and int(folder.name) != os.getpid():
            try:
                command = (folder / "cmdline").read_bytes().decode(errors="replace")
                parents[int(folder.name)] = int(
                    (folder / "stat").read_text().rsplit(")", 1)[1].split()[1]
                )
            except (OSError, IndexError):
                continue
            if "--type=gpu-process" in command:
                del parents[int(folder.name)]
            elif text in command:
                found.add(int(folder.name))
    while more := {pid for pid, parent in parents.items() if parent in found} - found:
        found |= more
    return found


def send(pids, what):
    for pid in pids:
        try:
            os.kill(pid, what)
        except ProcessLookupError:
            pass


pids, looked = processes(), time.monotonic()
while pids:
    began = time.monotonic()
    send(pids, signal.SIGCONT)
    time.sleep(PERIOD / factor)
    send(pids, signal.SIGSTOP)
    # If the processes keep all cores busy, this script wakes up late, and they have run for longer than they should.
    stopped = time.monotonic()
    until = stopped + (stopped - began) * (factor - 1)
    if stopped > looked + 0.5:
        pids, looked = processes(), stopped
    time.sleep(max(0, until - time.monotonic()))
