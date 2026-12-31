"""How much of a core N busy processes get under a script that slows them: python3 slow-test.py SCRIPT N FACTOR"""
import subprocess, sys, time
from pathlib import Path

script, n, factor = sys.argv[1], int(sys.argv[2]), sys.argv[3]
text = f"busy-{time.time_ns()}"
busy = [subprocess.Popen([sys.executable, "-c", "while True: pass", text]) for _ in range(n)]
slow = subprocess.Popen([sys.executable, script, text, factor])
spent = lambda: sum(int(Path(f"/proc/{p.pid}/schedstat").read_text().split()[0]) for p in busy) / 1e9
time.sleep(1)
start, before = time.monotonic(), spent()
time.sleep(8)
share = (spent() - before) / (time.monotonic() - start)
slow.kill()
for p in busy: p.kill()
cores = min(n, 3)
print(f"SHARE {Path(script).name:13} {n} busy on 3 cores, factor {factor}: {share:.2f} cores, expected {cores / float(factor):.2f}, so really {cores / share:.1f} times slower")
