#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.28"]
# ///
"""Rent a GPU or a CPU machine on RunPod, and make sure it stops billing.

    tools/pod.py up NAME --gpu "NVIDIA GeForce RTX 4090" --hours 4 [--max-price 0.40] [--disk 60]
    tools/pod.py up NAME --cpu cpu5c --vcpu 8 --hours 1
    tools/pod.py list                       pods and balance
    tools/pod.py ssh NAME [COMMAND ...]     run a command
    tools/pod.py push NAME LOCAL... REMOTE  copy to the pod
    tools/pod.py pull NAME REMOTE LOCAL     copy from the pod
    tools/pod.py down NAME                  terminate

A pod's main process runs under `timeout --hours`, and the pod is set to terminate when that process
exits, so it ends on time even if nobody is watching. Pods are terminated rather than stopped: a
stopped pod still bills for its disk.

No credential is sent to a pod. Community Cloud machines belong to third parties, so put nothing on
one that you would not show its owner. Credentials come from the environment (see
`.envrc.local.example`).
"""

import argparse
import os
import re
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

API = "https://api.runpod.io/v2"
IMAGE = "runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404"
CPU_IMAGE = "runpod/base:3.1.1-ubuntu2404"
KEY = Path.home() / ".ssh" / "beaker_runpod"
STATE = Path.home() / ".cache" / "beaker-pods"
PREFIX = "beaker-"


def call(method: str, path: str, **kwargs) -> dict:
    name = (
        "RUNPOD_READ_ONLY_API_KEY" if method == "GET" else "RUNPOD_FULL_ACCESS_API_KEY"
    )
    key = os.environ.get(name) or sys.exit(
        f"{name} is not set; load it from .envrc.local"
    )
    headers = {"Authorization": f"Bearer {key}", "User-Agent": "beaker-tools/0.1"}
    response = httpx.request(method, API + path, headers=headers, timeout=60, **kwargs)
    if response.is_error:
        sys.exit(f"{method} {path}: HTTP {response.status_code} {response.text[:400]}")
    return response.json() if response.content else {}


def pods() -> list[dict]:
    return [
        pod for pod in call("GET", "/pods")["pods"] if pod["name"].startswith(PREFIX)
    ]


def find(name: str) -> dict:
    for pod in pods():
        if pod["name"] == PREFIX + name:
            return call("GET", f"/pods/{pod['id']}")
    sys.exit(f"no pod named {name}")


def reachable(name: str) -> dict:
    """The API sometimes omits the SSH address of a running pod for a moment."""
    for _ in range(10):
        pod = find(name)
        if (pod.get("ssh") or {}).get("direct"):
            break
        time.sleep(3)
    return pod


def balance() -> float:
    return call("GET", "/billing/balance")["balanceAmount"]


def remote(pod: dict) -> tuple[list[str], str, str]:
    """Options shared by ssh and scp, then the port and the login."""
    direct = (pod.get("ssh") or {}).get("direct")
    if not direct:
        raise ConnectionError("the pod has no public SSH port yet")
    options = {
        "IdentitiesOnly": "yes",
        "StrictHostKeyChecking": "accept-new",
        "UserKnownHostsFile": STATE / f"{pod['id']}.known_hosts",
        "BatchMode": "yes",
        "LogLevel": "ERROR",
        "ConnectTimeout": 15,
        "ServerAliveInterval": 15,
    }
    flags = [
        flag for key, value in options.items() for flag in ("-o", f"{key}={value}")
    ]
    login = f"{direct['username']}@{direct['host']}"
    return ["-F", "/dev/null", "-i", str(KEY), *flags], str(direct["port"]), login


def ssh(pod: dict, command: str, **kwargs) -> subprocess.CompletedProcess:
    options, port, login = remote(pod)
    return subprocess.run(
        ["ssh", *options, "-p", port, login, command], check=False, **kwargs
    )


def terminate(pod_id: str) -> None:
    call("DELETE", f"/pods/{pod_id}")
    print(f"terminated {pod_id}")


def create(args: argparse.Namespace, kind: str) -> dict | None:
    """One attempt at one type of machine. None means that none is free at the moment."""
    # The deadline is the container's own: when `timeout` ends the main process, the pod terminates.
    start = (
        'mkdir -p -m 700 /root/.ssh; echo "$PUBLIC_KEY" > /root/.ssh/authorized_keys; '
        "chmod 600 /root/.ssh/authorized_keys; "
        f"exec timeout --kill-after=30 {int(args.hours * 3600)} /start.sh"
    )
    if args.cpu:
        machine = {"cpu": {"id": kind, "vcpuCount": args.vcpu}}
    else:
        machine = {
            "gpu": {
                "id": kind,
                "count": 1,
                "minCudaVersion": "12.8",
                "minVcpuCountPerGpu": args.vcpu,
                "minRamPerGpu": args.ram,
            }
        }
    body = {
        "name": PREFIX + args.name,
        "image": args.image or (CPU_IMAGE if args.cpu else IMAGE),
        # CPU machines exist only in RunPod's own data centers.
        "cloud": "SECURE" if args.secure or args.cpu else "COMMUNITY",
        **machine,
        "disk": args.disk,
        "ports": ["22/tcp"],
        "env": {"PUBLIC_KEY": KEY.with_suffix(".pub").read_text().strip()},
        "cmd": ["bash", "-c", start],
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
        # A backup in case the container never reaches the command above.
        "stopAt": (datetime.now(UTC) + timedelta(hours=args.hours + 0.25)).isoformat(
            timespec="seconds"
        ),
    }
    key = os.environ.get("RUNPOD_FULL_ACCESS_API_KEY") or sys.exit(
        "RUNPOD_FULL_ACCESS_API_KEY is not set"
    )
    headers = {"Authorization": f"Bearer {key}", "User-Agent": "beaker-tools/0.1"}
    response = httpx.post(f"{API}/pods", json=body, headers=headers, timeout=120)
    if response.is_error:
        print(f"{kind}: HTTP {response.status_code} {response.text[:200]}", flush=True)
        # RunPod answers 400 both when it has no machine free and when the request is wrong.
        if "available" not in response.text and response.status_code < 500:
            sys.exit(1)
        return None
    return response.json()


def up(args: argparse.Namespace) -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    if any(pod["name"] == PREFIX + args.name for pod in pods()):
        sys.exit(f"a pod named {args.name} already exists")
    give_up = time.time() + args.wait_minutes * 60
    while not (
        pod := next(
            filter(None, (create(args, kind) for kind in args.cpu or args.gpu)), None
        )
    ):
        if time.time() > give_up:
            sys.exit("no machine was free")
        time.sleep(30)
    kind = (pod.get("gpu") or pod["cpu"])["id"]
    print(f"{pod['id']}: {kind} at ${pod['cost']}/h", flush=True)
    if pod["cost"] > args.max_price:
        terminate(pod["id"])
        sys.exit(f"${pod['cost']}/h is above --max-price")
    started = time.time()
    while time.time() < started + args.boot_minutes * 60:
        time.sleep(10)
        try:
            facts = "lscpu | grep 'Model name'; nproc; free -g | sed -n 2p; "
            if not args.cpu:
                facts += (
                    "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; "
                    """python3 -c 'import ctypes; print("cuInit", ctypes.CDLL("libcuda.so.1").cuInit(0))'"""
                )
            result = ssh(
                find(args.name), facts, capture_output=True, text=True, timeout=40
            )
        except (ConnectionError, subprocess.TimeoutExpired):
            continue
        if result.returncode == 0:
            print(f"ready after {time.time() - started:.0f} s\n{result.stdout}")
            if args.cpu or "cuInit 0" in result.stdout:
                return
            # Some hosts list a GPU that CUDA cannot use.
            terminate(pod["id"])
            sys.exit("CUDA does not start on this machine; try again for another one")
    terminate(pod["id"])
    sys.exit(f"no SSH within {args.boot_minutes} minutes")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("up")
    make.add_argument("name")
    kind = make.add_mutually_exclusive_group(required=True)
    kind.add_argument("--gpu", action="append", help="repeat for fallbacks, best first")
    kind.add_argument(
        "--cpu", action="append", metavar="FLAVOR", help="such as cpu5c or cpu5g"
    )
    make.add_argument(
        "--hours",
        type=float,
        required=True,
        help="the pod terminates itself after this",
    )
    make.add_argument("--max-price", type=float, default=0.40, help="dollars per hour")
    make.add_argument("--disk", type=int, default=60, help="GB")
    make.add_argument("--vcpu", type=int, default=8, help="a power of two for --cpu")
    make.add_argument("--ram", type=int, default=24, help="GB, with --gpu")
    make.add_argument("--image", help=f"default: {IMAGE}, or {CPU_IMAGE}")
    make.add_argument(
        "--secure", action="store_true", help="RunPod's own data centers; costs more"
    )
    make.add_argument("--boot-minutes", type=float, default=10)
    make.add_argument(
        "--wait-minutes", type=float, default=0, help="keep trying for a free machine"
    )
    commands.add_parser("list")
    run = commands.add_parser("ssh")
    run.add_argument("name")
    run.add_argument("remote_command", nargs=argparse.REMAINDER)
    push = commands.add_parser("push")
    push.add_argument("name")
    push.add_argument("local", nargs="+")
    push.add_argument("remote")
    pull = commands.add_parser("pull")
    pull.add_argument("name")
    pull.add_argument("remote")
    pull.add_argument("local")
    commands.add_parser("down").add_argument("name")
    args = parser.parse_args()

    if args.command == "up":
        if not re.fullmatch(r"[a-z0-9-]+", args.name):
            sys.exit("use lower-case letters, digits and dashes in the name")
        up(args)
    elif args.command == "list":
        for pod in pods():
            print(
                pod["name"],
                pod["id"],
                pod["status"],
                f"${pod['cost']}/h",
                "since",
                pod["createdAt"],
            )
        print(f"balance ${balance():.2f}")
    elif args.command == "down":
        terminate(find(args.name)["id"])
    elif args.command == "ssh":
        sys.exit(ssh(reachable(args.name), " ".join(args.remote_command)).returncode)
    else:
        options, port, login = remote(reachable(args.name))
        if args.command == "push":
            paths = [*args.local, f"{login}:{args.remote}"]
        else:
            paths = [f"{login}:{args.remote}", args.local]
        sys.exit(subprocess.call(["scp", *options, "-P", port, "-r", *paths]))


if __name__ == "__main__":
    main()
