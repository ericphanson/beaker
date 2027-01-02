"""Train beaker's detector on the files from pack.py.

    python train.py --data DIR --out DIR --photos 1500000

Progress is logged to `log.jsonl` in the output directory. A checkpoint is saved to `last.pth` regularly. To resume an
interrupted run, start it again with the same arguments.
"""

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import torch
sys.path.append(str(Path(__file__).resolve().parents[2] / "models/detector/training"))  # data.py and metrics.py
from data import BalancedBatches, Pack, TrainSet, collate
from model import Criterion, bird_model, normalise
from rfdetr.main import populate_args
from rfdetr.util.get_param_dicts import get_param_dict
from torch.utils.data import DataLoader


def parameter_groups(model, lr: float, encoder_lr: float) -> list[dict]:
    """Learning rates as in RF-DETR, which are lower for the decoder and the first layers of the encoder."""
    args = populate_args(
        lr=lr, lr_encoder=encoder_lr, lr_vit_layer_decay=0.8, lr_component_decay=0.7
    )
    args.out_feature_indexes = [3, 6, 9, 12]
    groups = {}
    for entry in get_param_dict(args, model):
        if entry["params"].requires_grad:
            key = (entry["lr"], entry.get("weight_decay", args.weight_decay))
            groups.setdefault(key, []).append(entry["params"])
    return [
        {"params": p, "lr": rate, "weight_decay": decay}
        for (rate, decay), p in groups.items()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", type=Path, required=True, help="directory with train.bin"
    )
    parser.add_argument(
        "--labels", default="train.parquet", help="name of the label file in --data"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", default="medium", choices=("nano", "small", "medium"))
    parser.add_argument(
        "--init",
        type=Path,
        help="checkpoint to start from (default: the weights trained on COCO)",
    )
    parser.add_argument(
        "--photos", type=int, required=True, help="total number of training samples"
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=20,
        help="batch size for images of 576 px, which is increased for smaller ones. 20 needs 21 GB of GPU memory",
    )
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[448, 512, 576, 640, 704, 768]
    )
    parser.add_argument(
        "--groups",
        type=int,
        default=13,
        help="number of query groups. More groups converge in fewer steps, but each step takes longer",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--encoder-lr", type=float, default=1.5e-4)
    parser.add_argument("--mosaic", type=float, default=0.15)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--save-every",
        type=int,
        default=2000,
        help="number of steps between checkpoints",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = bird_model(args.size)
    if args.init:
        model.load_state_dict(
            torch.load(args.init, map_location="cpu", weights_only=False)["ema"]
        )
    if args.groups < model.group_detr:
        keep = args.groups * model.num_queries
        model.refpoint_embed.weight = torch.nn.Parameter(
            model.refpoint_embed.weight[:keep].clone()
        )
        model.query_feat.weight = torch.nn.Parameter(
            model.query_feat.weight[:keep].clone()
        )
        model.group_detr = model.transformer.group_detr = args.groups
        for layer in model.transformer.decoder.layers:
            layer.group_detr = args.groups
    model.to(device).train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    averages, lives = (
        [v for v in m.state_dict().values() if v.is_floating_point()]
        for m in (ema, model)
    )
    loss_of = Criterion(model.group_detr)
    optimiser = torch.optim.AdamW(
        parameter_groups(model, args.lr, args.encoder_lr), fused=True
    )
    rates = [group["lr"] for group in optimiser.param_groups]

    step = seen = 0
    if (args.out / "last.pth").exists():
        saved = torch.load(
            args.out / "last.pth", map_location="cpu", weights_only=False
        )
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimiser.load_state_dict(saved["optimiser"])
        step, seen = saved["step"], saved["photos"]
        print(f"continuing after {seen} photos")

    pack = Pack(args.data / args.labels, "train")
    batches = BalancedBatches(
        pack.table, args.batch, args.sizes, args.photos, start=seen, seed=args.seed
    )
    loader = DataLoader(
        TrainSet(pack, args.mosaic, args.seed),
        batch_sampler=batches,
        collate_fn=collate,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    log = (args.out / "log.jsonl").open("a")
    log.write(
        json.dumps(
            {"args": {k: str(v) for k, v in vars(args).items()}, "photos": len(pack)}
        )
        + "\n"
    )
    # Compile the layers, because otherwise the GPU has to wait for Python between the operations.
    for layer in [
        *model.backbone[0].encoder.encoder.encoder.layer,
        *model.transformer.decoder.layers,
    ]:
        layer.compile()
    totals, count, waited, since, before = {}, 0, 0.0, time.time(), seen
    ready = time.time()
    for photos, targets in loader:
        waited += time.time() - ready
        warm = min(1.0, (step + 1) / 1000)
        cosine = 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * seen / args.photos))
        for group, rate in zip(optimiser.param_groups, rates, strict=True):
            group["lr"] = rate * warm * cosine
        photos = normalise(photos.to(device, non_blocking=True))
        targets = {
            k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in targets.items()
        }
        with torch.autocast(device, torch.bfloat16):
            outputs = model(photos)
        outputs = as_float(outputs)
        loss, parts = loss_of(outputs, targets)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        if torch.isfinite(norm):
            optimiser.step()
        step += 1
        seen += len(photos)
        with torch.no_grad():
            decay = 0.9998 * (1 - math.exp(-step / 2000))
            torch._foreach_lerp_(averages, lives, 1 - decay)
        for name, value in parts.items():
            totals[name] = totals.get(name, 0) + value.detach()
        count += 1
        if step % 100 == 0 or seen >= args.photos:
            entry = {
                name: round(float(total) / count, 4) for name, total in totals.items()
            }
            entry |= {
                "step": step,
                "photos": seen,
                "of": args.photos,
                "photos_per_s": round((seen - before) / (time.time() - since), 1),
                "waiting_for_data": round(waited / (time.time() - since), 3),
                "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
            }
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(entry, flush=True)
            totals, count, waited, since, before = {}, 0, 0.0, time.time(), seen
        if step % args.save_every == 0 or seen >= args.photos:
            state = {
                "model": model.state_dict(),
                "ema": ema.state_dict(),
                "optimiser": optimiser.state_dict(),
            }
            state |= {"step": step, "photos": seen, "size": args.size}
            torch.save(state, args.out / "last.tmp")
            (args.out / "last.tmp").rename(args.out / "last.pth")
        ready = time.time()
    torch.save(
        {"ema": ema.state_dict(), "size": args.size, "step": step},
        args.out / "final.pth",
    )


def as_float(outputs):
    if isinstance(outputs, dict):
        return {k: as_float(v) for k, v in outputs.items()}
    if isinstance(outputs, list):
        return [as_float(v) for v in outputs]
    return outputs.float()


if __name__ == "__main__":
    main()
