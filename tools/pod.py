#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.28"]
# ///
"""Rent a machine with or without a GPU on RunPod, and make sure that it is terminated in time.

    tools/pod.py up NAME --gpu "NVIDIA GeForce RTX 4090" --hours 4 [--max-price 0.40] [--disk 60]
    tools/pod.py up NAME --cpu cpu5c --vcpu 8 --hours 1
    tools/pod.py list                       pods and balance
    tools/pod.py ssh NAME [COMMAND ...]     run a command
    tools/pod.py push NAME LOCAL... REMOTE  copy to the pod
    tools/pod.py pull NAME REMOTE LOCAL     copy from the pod
    tools/pod.py down NAME                  terminate
    tools/pod.py volume NAME [--data-center EU-RO-1 --size 150]     create a volume that outlives the pods
    tools/pod.py volumes                    list the volumes

The main process of a pod runs under `timeout` with the number of --hours, and the pod is terminated when this process
exits. This way it ends on time even if you forget about it or lose your connection. Pods are always terminated and never
just stopped, because you would still have to pay for the disk of a stopped pod.

`up --volume ID` mounts a volume at /volume. Volumes keep data between pods, and you pay for them until you delete them in
RunPod's console. A global volume (without --data-center) can be mounted anywhere. The first 100 GB are free, and it is made
for a few large files that are written once. A network volume is an ordinary disk in one data center, so its pods have to
be there too.

This script never sends credentials to a pod. Machines in the Community Cloud belong to third parties, so don't put
anything on them that their owners shouldn't see. The credentials for RunPod are read from environment variables (see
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
    """Returns the pod once its SSH address is available. The API sometimes omits it for a moment, even for running pods."""
    for _ in range(10):
        pod = find(name)
        if (pod.get("ssh") or {}).get("direct"):
            break
        time.sleep(3)
    return pod


def balance() -> float:
    return call("GET", "/billing/balance")["balanceAmount"]


def remote(pod: dict) -> tuple[list[str], str, str]:
    """The options that ssh and scp have in common, the port, and the user name with the address."""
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
    """Tries once to rent a machine of this type. Returns `None` if none is available at the moment."""
    # The container enforces the time limit itself: when `timeout` ends the main process, the pod is terminated.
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
                "count": args.count,
                "minCudaVersion": "12.8",
                "minVcpuCountPerGpu": args.vcpu,
                "minRamPerGpu": args.ram,
            }
        }
    body = {
        "name": PREFIX + args.name,
        "image": args.image or (CPU_IMAGE if args.cpu else IMAGE),
        # CPU machines are only available in RunPod's own data centers.
        "cloud": "SECURE" if args.secure or args.cpu else "COMMUNITY",
        **machine,
        "disk": args.disk,
        "ports": ["22/tcp"],
        "env": {"PUBLIC_KEY": KEY.with_suffix(".pub").read_text().strip()},
        "cmd": ["bash", "-c", start],
        "restarts": {"policy": "NEVER", "terminateOnExit": True},
        # This is a fallback in case the container never gets to run the command above.
        "stopAt": (datetime.now(UTC) + timedelta(hours=args.hours + 0.25)).isoformat(
            timespec="seconds"
        ),
    }
    if args.volume:
        mount = {"volumeId": args.volume, "path": "/volume"}
        if args.volume.startswith("gsb"):
            body["mounts"] = {"global": [mount]}
        else:
            center = call("GET", f"/network-volumes/{args.volume}")["dataCenter"]
            body["mounts"] = {"network": [mount]}
            body["dataCenterIds"] = [center]
            body["cloud"] = "SECURE"
    key = os.environ.get("RUNPOD_FULL_ACCESS_API_KEY") or sys.exit(
        "RUNPOD_FULL_ACCESS_API_KEY is not set"
    )
    headers = {"Authorization": f"Bearer {key}", "User-Agent": "beaker-tools/0.1"}
    response = httpx.post(f"{API}/pods", json=body, headers=headers, timeout=120)
    if response.is_error:
        print(f"{kind}: HTTP {response.status_code} {response.text[:200]}", flush=True)
        # RunPod returns status 400 for invalid requests, but also if no machine is available.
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
            sys.exit("no machine is available")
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
            # On some hosts, the GPU is listed, but CUDA can't use it.
            terminate(pod["id"])
            sys.exit(
                "CUDA doesn't work on this machine; try again to get a different one"
            )
    terminate(pod["id"])
    sys.exit(f"no SSH within {args.boot_minutes} minutes")


def volumes() -> None:
    for kind in ("network", "global"):
        for v in call("GET", f"/{kind}-volumes")[f"{kind}Volumes"]:
            where = (
                f"{v['size']} GB in {v['dataCenter']}" if "size" in v else "anywhere"
            )
            print(v["id"], v["name"], kind, where)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("up")
    make.add_argument("name")
    kind = make.add_mutually_exclusive_group(required=True)
    kind.add_argument(
        "--gpu", action="append", help="GPU type; repeat the option to add fallbacks"
    )
    kind.add_argument(
        "--cpu",
        action="append",
        metavar="FLAVOR",
        help="CPU type, such as cpu5c or cpu5g",
    )
    make.add_argument(
        "--hours",
        type=float,
        required=True,
        help="time limit after which the pod is terminated",
    )
    make.add_argument(
        "--max-price",
        type=float,
        default=0.40,
        help="maximum price per hour in dollars",
    )
    make.add_argument(
        "--count",
        type=int,
        default=1,
        help="number of GPUs; --vcpu and --ram are per GPU",
    )
    make.add_argument("--disk", type=int, default=60, help="disk size in GB")
    make.add_argument(
        "--vcpu",
        type=int,
        default=8,
        help="number of CPU cores; has to be a power of two with --cpu",
    )
    make.add_argument(
        "--ram", type=int, default=24, help="memory in GB, only with --gpu"
    )
    make.add_argument(
        "--image", help=f"Docker image (default: {IMAGE}, or {CPU_IMAGE} with --cpu)"
    )
    make.add_argument(
        "--secure",
        action="store_true",
        help="only use RunPod's own data centers, which cost more",
    )
    make.add_argument("--volume", metavar="ID", help="mount this volume at /volume")
    make.add_argument("--boot-minutes", type=float, default=10)
    make.add_argument(
        "--wait-minutes",
        type=float,
        default=0,
        help="how long to keep trying if no machine is available",
    )
    commands.add_parser("list")
    commands.add_parser("volumes")
    volume = commands.add_parser("volume")
    volume.add_argument("name")
    volume.add_argument("--data-center", help="create a network volume there")
    volume.add_argument("--size", type=int, default=150, help="GB of a network volume")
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
            sys.exit("the name can only contain lowercase letters, digits and dashes")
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
    elif args.command == "volumes":
        volumes()
    elif args.command == "volume":
        body, kind = {"name": PREFIX + args.name}, "global"
        if args.data_center:
            body |= {"size": args.size, "dataCenter": args.data_center}
            kind = "network"
        print("created", call("POST", f"/{kind}-volumes", json=body)["id"])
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
