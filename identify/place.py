"""Train the location network, which predicts how common each species is at a given location and time of year.

    python place.py --data DIR --out place.pth

Reads sightings.parquet and species.parquet, which are written by table.py. Only observations by people in the training
split are used, so there is no overlap with the test photos. In some of the training samples, the date, or both the date
and the location, are replaced by NaN, so that the network also works if they are unknown.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from model import Place

NOWHERE, ANYDAY = (
    0.03,
    0.1,
)  # fractions of the samples without a location and without a date


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--rounds",
        type=float,
        default=10,
        help="number of passes over the training data",
    )
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--last", type=int, default=256)
    args = parser.parse_args()
    torch.manual_seed(0)

    labels = len(pd.read_parquet(args.data / "species.parquet"))
    table = pd.read_parquet(
        args.data / "sightings.parquet",
        columns=["label", "lat", "lon", "accuracy", "day", "split"],
    )
    # Leave out locations with an error of more than 30 km. When iNaturalist obscures the location of a rare species, the
    # error is smaller than that.
    table = table[~(table.accuracy > 30000)]
    parts = {}
    for split in ("train", "dev"):
        own = table[table.split == split]
        place = torch.from_numpy(own[["lat", "lon", "day"]].to_numpy(np.float32)).cuda()
        parts[split] = place, torch.from_numpy(own.label.to_numpy(np.int64)).cuda()
    place, truth = parts["train"]
    count = torch.bincount(truth, minlength=labels).float()

    model = Place(labels, args.width, args.depth, args.last).cuda()
    with torch.no_grad():
        model.out.bias.copy_((count + 1).log() - (count + 1).log().mean())
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=1e-4, fused=True
    )
    steps = int(args.rounds * len(truth) / args.batch)
    total, started = 0.0, time.time()
    for step in range(steps):
        rate = min(1, (step + 1) / 200) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for group in optimiser.param_groups:
            group["lr"] = args.lr * max(rate, 1e-3)
        rows = torch.randint(len(truth), (args.batch,), device="cuda")
        here = place[rows].clone()
        dice = torch.rand(args.batch, device="cuda")
        here[dice < NOWHERE + ANYDAY, 2] = math.nan
        here[dice < NOWHERE] = math.nan
        with torch.autocast("cuda", torch.bfloat16):
            logits = model(here)
        loss = F.cross_entropy(logits.float(), truth[rows])
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total = total + loss.detach()
        if (step + 1) % 1000 == 0:
            print(
                f"{step + 1} of {steps}: loss {float(total) / 1000:.3f}, "
                f"{time.time() - started:.0f} s",
                flush=True,
            )
            total = 0.0

    model.eval()
    place, truth = (x[:500_000] for x in parts["dev"])
    report = {
        "sightings": len(parts["train"][1]),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    hidden = {"place and day": [], "place": [2], "nothing": [0, 1, 2]}
    with torch.inference_mode():
        for name, columns in hidden.items():
            here = place.clone()
            here[:, columns] = math.nan
            losses, ranks = [], []
            for some, right in zip(here.split(20000), truth.split(20000), strict=True):
                logits = model(some)
                losses.append(F.cross_entropy(logits, right, reduction="none"))
                ranks.append((logits > logits.gather(1, right[:, None])).sum(1))
            ranks = torch.cat(ranks).float()
            report[name] = {
                "loss": round(torch.cat(losses).mean().item(), 3),
                "among the first 100": round((ranks < 100).float().mean().item(), 4),
                "among the first 1000": round((ranks < 1000).float().mean().item(), 4),
            }
    print(json.dumps(report, indent=1))
    shape = {
        "labels": labels,
        "width": args.width,
        "depth": args.depth,
        "last": args.last,
    }
    torch.save(
        {"model": model.state_dict(), "shape": shape, "report": report}, args.out
    )


if __name__ == "__main__":
    main()
