"""Train the image network on the crops from pack.py.

    python train.py --data DIR --out DIR --model vit_small_patch14_reg4_dinov2.lvd142m \\
        --side 224 --photos 8000000

Progress is logged to `log.jsonl` in the output directory. A checkpoint is saved to `last.pth` regularly. To resume an
interrupted run, start it again with the same arguments.

Use --init to start from the averaged (EMA) weights of another run. The input size can be different, so you can train at a
low resolution first and then finetune at a higher one, which is faster.
"""

import argparse
import copy
import json
import math
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from data import as_run, augment, epochs, loader, read
from model import picture_model
from timm.layers import resample_abs_pos_embed
from timm.optim import param_groups_layer_decay


def fit_positions(weights: dict, model: torch.nn.Module) -> dict:
    """Interpolates the position embeddings of a vision transformer to the input size of the model."""
    old = weights.get("pos_embed")
    if old is not None and old.shape != model.pos_embed.shape:
        size = model.patch_embed.grid_size
        prefix = model.pos_embed.shape[1] - size[0] * size[1]
        weights["pos_embed"] = resample_abs_pos_embed(
            old, size, num_prefix_tokens=prefix
        )
    return weights


@torch.inference_mode()
def predict(model, path: Path, table, side: int, workers: int = 12, batch: int = 512):
    """Computes the logits for all rows of the table, as 16-bit floats on the CPU."""
    model.eval()
    rows = np.array_split(np.arange(len(table)), math.ceil(len(table) / batch))
    found = []
    for photos, _ in loader(path, table, rows, workers):
        with torch.autocast("cuda", torch.bfloat16):
            found.append(
                model(as_run(photos.cuda(non_blocking=True), side)).float().half().cpu()
            )
    return torch.cat(found)


def accuracy(logits: torch.Tensor, labels: np.ndarray) -> dict:
    top = logits.cuda().float().topk(5, 1).indices.cpu().numpy()
    hit = top == labels[:, None]
    return {
        "top1": round(float(hit[:, 0].mean()), 4),
        "top5": round(float(hit.any(1).mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model", required=True, help="name of a pretrained model in timm"
    )
    parser.add_argument(
        "--init", type=Path, help="checkpoint (final.pth) to start from"
    )
    parser.add_argument("--side", type=int, default=224)
    parser.add_argument(
        "--photos", type=int, required=True, help="total number of training samples"
    )
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="learning rate of the last layer"
    )
    parser.add_argument("--layer-decay", type=float, default=0.8)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument(
        "--warmup", type=int, default=500, help="number of warmup steps"
    )
    parser.add_argument("--smooth", type=float, default=0.1)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument(
        "--smallest",
        type=float,
        default=0.35,
        help="minimum area of a random crop, as a fraction of the image",
    )
    parser.add_argument(
        "--families",
        type=int,
        default=1,
        help="only train on one in N families, for quick experiments",
    )
    parser.add_argument("--workers", type=int, default=20)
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
    torch.backends.cudnn.benchmark = True

    path = args.data / "crops.bin"
    table = read(args.data)
    table = table[(table["sample"] == "balanced") & (table.label >= 0)]
    if args.families > 1:
        species = pd.read_parquet(args.data / "species.parquet").family
        chosen = [zlib.crc32(f.encode()) % args.families == 0 for f in species]
        table = table[np.array(chosen)[table.label]]
        table = table.assign(label=np.unique(table.label, return_inverse=True)[1])
    train = table[table.split == "train"].reset_index(drop=True)
    dev = table[table.split == "dev"].reset_index(drop=True)
    labels = int(table.label.max()) + 1

    model = picture_model(
        args.model, labels, args.side, args.drop_path, args.init is None
    )
    if args.init:
        saved = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(fit_positions(saved["ema"], model))
    model.cuda()
    if "vit" not in args.model:
        model.to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    averages, lives = (
        [v for v in m.state_dict().values() if v.is_floating_point()]
        for m in (ema, model)
    )
    groups = param_groups_layer_decay(
        model,
        weight_decay=args.weight_decay,
        no_weight_decay_list=getattr(model, "no_weight_decay", tuple)(),
        layer_decay=args.layer_decay,
    )
    for group in groups:
        group["rate"] = args.lr * group.pop("lr_scale")
    optimiser = torch.optim.AdamW(groups, lr=args.lr, fused=True)
    rates = [group["rate"] for group in groups]

    step, steps = 0, args.photos // args.batch
    if (args.out / "last.pth").exists():
        saved = torch.load(
            args.out / "last.pth", map_location="cpu", weights_only=False
        )
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimiser.load_state_dict(saved["optimiser"])
        step = saved["step"]
        print(f"continuing after step {step}")
    batches = epochs(len(train), args.batch, args.photos, args.seed)[step:]
    log = (args.out / "log.jsonl").open("a")

    def tell(entry: dict) -> None:
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(entry, flush=True)

    tell(
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "photos": len(train),
            "labels": labels,
            "parameters": sum(p.numel() for p in model.parameters()),
        }
    )
    fast = torch.compile(model)
    entropy = torch.nn.CrossEntropyLoss(label_smoothing=args.smooth)
    total = right = torch.zeros((), device="cuda")
    count, waited, since = 0, 0.0, time.time()
    ready = time.time()
    model.train()
    for photos, truth in loader(path, train, batches, args.workers):
        waited += time.time() - ready
        rate = min(1.0, (step + 1) / args.warmup)
        rate *= 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for group, base in zip(optimiser.param_groups, rates, strict=True):
            group["lr"] = base * rate
        photos = augment(photos.cuda(non_blocking=True), args.side, args.smallest)
        if "vit" not in args.model:
            photos = photos.to(memory_format=torch.channels_last)
        truth = truth.cuda(non_blocking=True)
        with torch.autocast("cuda", torch.bfloat16):
            logits = fast(photos)
        loss = entropy(logits.float(), truth)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        step += 1
        with torch.no_grad():
            decay = min(0.9998, 1 - 1 / (1 + step / 10))
            torch._foreach_lerp_(averages, lives, 1 - decay)
            total = total + loss.detach()
            right = right + (logits.argmax(1) == truth).float().mean()
        count += 1
        if step % 200 == 0 or step == steps:
            passed = time.time() - since
            tell(
                {
                    "step": step,
                    "of": steps,
                    "loss": round(total.item() / count, 3),
                    "right": round(right.item() / count, 3),
                    "photos_per_s": round(count * args.batch / passed),
                    "waiting_for_data": round(waited / passed, 3),
                    "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
                }
            )
            total = right = torch.zeros((), device="cuda")
            count, waited, since = 0, 0.0, time.time()
        if step % args.save_every == 0 and step < steps:
            state = {"model": model.state_dict(), "ema": ema.state_dict(), "step": step}
            torch.save(
                state | {"optimiser": optimiser.state_dict()}, args.out / "last.tmp"
            )
            (args.out / "last.tmp").rename(args.out / "last.pth")
        ready = time.time()
    torch.save(
        {
            "ema": ema.state_dict(),
            "model": args.model,
            "side": args.side,
            "labels": labels,
        },
        args.out / "final.pth",
    )
    tell({"dev": accuracy(predict(ema, path, dev, args.side), dev.label.to_numpy())})


if __name__ == "__main__":
    main()
