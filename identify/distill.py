"""Train a smaller image network to imitate the present one (knowledge distillation).

    python distill.py --data DIR --teacher picture-336.pth --out DIR \\
        --model mobilenetv4_conv_medium.e250_r384_in12k --side 320 --photos 1500000

Both networks look at the same view of each bird, and the student learns to predict the probabilities of the teacher. A
quarter of the loss is the label of the photo. The student also learns to predict the last layer of features of the teacher,
because it uses a copy of its classifier. `--model teacher` with `--blocks 0 1 2 3` starts from these blocks of the teacher.
Without `--blocks`, it is the whole teacher.

The output directory has the same files as the one of train.py, and evaluate.py and export.py read both.
"""

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from data import augment, epochs, loader, read
from model import Student, load_picture
from timm.optim import param_groups_layer_decay
from train import accuracy, predict


def views(photos: torch.Tensor, big: int, small: int, smallest: float):
    """The same random view of each photo for the teacher and for the student."""
    seen = augment(photos, big, smallest)
    if small == big:
        return seen, seen
    return seen, F.interpolate(seen, (small, small), mode="bilinear", antialias=True)


def groups_of(model: Student, args: argparse.Namespace) -> list[dict]:
    """The parameters of the body with a lower learning rate for earlier layers, and those of the new layers."""
    groups = param_groups_layer_decay(
        model.body,
        weight_decay=args.weight_decay,
        no_weight_decay_list=getattr(model.body, "no_weight_decay", tuple)(),
        layer_decay=args.layer_decay,
    )
    top = max(group["lr_scale"] for group in groups)
    for group in groups:
        group["rate"] = args.lr * args.body_rate * group.pop("lr_scale") / top
    for part in (model.bridge, model.head):
        for value in part.parameters():
            decay = args.weight_decay if value.ndim > 1 else 0.0
            groups.append({"params": [value], "weight_decay": decay, "rate": args.lr})
    return groups


@torch.no_grad()
def fit_bridge(model: Student, pairs, damp: float = 0.01) -> float:
    """Starts the new layer with the linear map from the pretrained features to those of the teacher that has the smallest
    squared error. With random values, the first steps would destroy much of what the pretrained network knows."""
    wide = model.bridge.in_features + 1
    square = torch.zeros(wide, wide, device="cuda", dtype=torch.float64)
    cross = torch.zeros(wide, model.width, device="cuda", dtype=torch.float64)
    total = 0.0
    model.eval()
    for view, goal in pairs:
        with torch.autocast("cuda", torch.bfloat16):
            own = model.body(view)
        own = F.pad(own.double(), (0, 1), value=1.0)
        square += own.T @ own
        cross += own.T @ goal.double()
        total += (goal.double() - goal.double().mean(0)).square().sum().item()
    ridge = damp * square.diagonal().mean() * torch.eye(wide, device="cuda")
    ridge[-1, -1] = 0
    found = torch.linalg.solve(square + ridge, cross)
    model.bridge.weight.copy_(found[:-1].T)
    model.bridge.bias.copy_(found[-1])
    # The part of the variance that the map explains, without the constant and the ridge.
    explained = 2 * (found * cross).sum() - (found * (square @ found)).sum()
    constant = cross[-1].square().sum() / square[-1, -1]
    return float((explained - constant) / total)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model", required=True, help="name of a pretrained model in timm, or teacher"
    )
    parser.add_argument(
        "--blocks", type=int, nargs="+", help="blocks to keep, with teacher"
    )
    parser.add_argument(
        "--init", type=Path, help="final.pth of a shorter run to start from"
    )
    parser.add_argument(
        "--width", type=int, help="inputs of the classifier (default: as the teacher)"
    )
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument(
        "--photos", type=int, required=True, help="total number of training samples"
    )
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument(
        "--lr", type=float, default=1e-3, help="learning rate of the last layers"
    )
    parser.add_argument(
        "--body-rate", type=float, default=1.0, help="factor for the pretrained layers"
    )
    parser.add_argument("--layer-decay", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument(
        "--label", type=float, default=0.25, help="weight of the label in the loss"
    )
    parser.add_argument(
        "--features", type=float, default=1.0, help="weight of the features in the loss"
    )
    parser.add_argument(
        "--fit", type=int, default=200, help="batches for the first bridge, or 0"
    )
    parser.add_argument("--drop-path", type=float, default=0.0)
    parser.add_argument("--smallest", type=float, default=0.35)
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument(
        "--checks", type=int, default=10, help="number of evaluations during the run"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    path = args.data / "crops.bin"
    table = read(args.data)
    if (table.split == "test").any():
        raise SystemExit("test photos in the training data")
    train = table[table.split == "train"].reset_index(drop=True)
    dev = table[(table.split == "dev") & (table["sample"] == "balanced")]
    dev = dev.reset_index(drop=True)

    teacher, big = load_picture(args.teacher)
    blocks = None
    if args.model == "teacher":
        blocks = args.blocks or list(range(len(teacher.blocks)))
    depth = blocks and len(blocks)
    model = Student(
        args.model, teacher.num_classes, args.width or teacher.num_features, args.side,
        depth=depth, drop=args.drop_path,
    )  # fmt: skip
    basis = model.copy_classifier(teacher).cuda()
    if blocks:
        model.copy_body(teacher, blocks)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu")["ema"])
    teacher.cuda().requires_grad_(False)
    model.cuda().to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    averages, lives = (
        [v for v in m.state_dict().values() if v.is_floating_point()]
        for m in (ema, model)
    )
    groups = groups_of(model, args)
    optimiser = torch.optim.AdamW(groups, lr=args.lr, fused=True)
    rates = [group["rate"] for group in groups]

    step, steps = 0, args.photos // args.batch
    if (args.out / "last.pth").exists():
        saved = torch.load(args.out / "last.pth", map_location="cpu")
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optimiser.load_state_dict(saved["optimiser"])
        step = saved["step"]
    batches = epochs(len(train), args.batch, args.photos, args.seed)
    log = (args.out / "log.jsonl").open("a")

    def tell(entry: dict) -> None:
        log.write(json.dumps(entry) + "\n")
        log.flush()
        print(entry, flush=True)

    def save(name: str) -> None:
        state = {"ema": ema.state_dict(), "model": args.model, "side": args.side}
        state |= {"labels": model.labels, "width": model.width, "depth": depth}
        if name == "last":
            state |= {"model": model.state_dict(), "step": step}
            state |= {"optimiser": optimiser.state_dict()}
        torch.save(state, args.out / f"{name}.tmp")
        (args.out / f"{name}.tmp").rename(args.out / f"{name}.pth")

    def check() -> dict:
        # The batches of the validation photos have to fit into memory along with those for training.
        logits = predict(ema, path, dev, args.side, args.workers, args.batch)
        return accuracy(logits, dev.label.to_numpy())

    tell(
        {
            "args": {k: str(v) for k, v in vars(args).items()},
            "photos": len(train),
            "after_step": step,
            "parameters": sum(p.numel() for p in model.parameters()),
        }
    )
    look = torch.compile(lambda x: teacher.forward_features(x)[:, 0])

    @torch.no_grad()
    def lesson(photos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """A view for the student, and the features and log probabilities of the teacher."""
        photos = photos.cuda(non_blocking=True)
        seen, view = views(photos, big, args.side, args.smallest)
        with torch.autocast("cuda", torch.bfloat16):
            goal = look(seen)
            wanted = teacher.head(goal)
        view = view.to(memory_format=torch.channels_last)
        return view, goal.float() @ basis.T, wanted.float().log_softmax(-1)

    if step == 0 and args.fit and args.model != "teacher" and not args.init:
        first = loader(path, train, batches[-args.fit :], args.workers)
        explained = fit_bridge(model, (lesson(photos)[:2] for photos, _ in first))
        ema.load_state_dict(model.state_dict())
        tell({"bridge_explains": round(explained, 3)})
    fast = torch.compile(model.both)
    names = ("loss", "teacher", "label", "features", "right", "teacher_right", "same")
    total, count, waited = torch.zeros(len(names), device="cuda"), 0, 0.0

    since = ready = time.time()
    model.train()
    for photos, truth in loader(path, train, batches[step:], args.workers):
        waited += time.time() - ready
        rate = min(1.0, (step + 1) / args.warmup)
        rate *= 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / steps))
        for group, base in zip(optimiser.param_groups, rates, strict=True):
            group["lr"] = base * rate
        truth = truth.cuda(non_blocking=True)
        view, goal, wanted = lesson(photos)
        with torch.autocast("cuda", torch.bfloat16):
            found, logits = fast(view)
        logs = logits.float().log_softmax(-1)
        copied = F.kl_div(logs, wanted, reduction="batchmean", log_target=True)
        label = F.nll_loss(logs, truth)
        near = F.mse_loss(found.float(), goal) / goal.var()
        loss = (1 - args.label) * copied + args.label * label + args.features * near
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        step += 1
        with torch.no_grad():
            decay = min(0.9998, 1 - 1 / (1 + step / 10))
            torch._foreach_lerp_(averages, lives, 1 - decay)
            best, right = logs.argmax(1), wanted.argmax(1)
            own = [loss, copied, label, near, (best == truth).float().mean()]
            own += [(right == truth).float().mean(), (best == right).float().mean()]
            total += torch.stack(own)
        count += 1
        if step % 200 == 0 or step == steps:
            means = [round(v, 4) for v in (total / count).tolist()]
            passed = time.time() - since
            entry = {"step": step, "of": steps, **dict(zip(names, means, strict=True))}
            entry["photos_per_s"] = round(count * args.batch / passed)
            entry["waiting_for_data"] = round(waited / passed, 3)
            entry["gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
            tell(entry)
            total.zero_()
            count, waited, since = 0, 0.0, time.time()
        if step % max(1, steps // args.checks) == 0 and step < steps:
            tell({"step": step, "dev": check()})
            save("last")
            since = time.time()
        ready = time.time()
    save("final")
    tell({"dev": check()})


if __name__ == "__main__":
    main()
