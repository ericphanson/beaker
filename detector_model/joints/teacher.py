"""A large network that learns the joints from our labels, and marks the joints of many more birds for the small head.

    python teacher.py train BIRDS.parquet --photos PHOTOS --dino DINOV2 --labels LABELS.jsonl --out teacher.pt
    python teacher.py mark BIRDS.parquet --photos PHOTOS --dino DINOV2 --weights teacher.pt --out MARKS.jsonl

DINOV2 is a copy of github.com/facebookresearch/dinov2 with dinov2_vitb14_reg.pth, the weights of its authors, in it. Code and
weights have the Apache License 2.0. The weights were trained on photos without any labels, so all that the teacher knows
about joints is from our labels. It sees a square around the bird, and finds for each joint a map of its place and
whether it can be seen, as the head does. Each line of MARKS.jsonl has all 16 joints on the rulers of the labels, and with
`seen` how likely each one is visible. The teacher is too sure of itself, so its logits are divided by 3 for that.
"""

import argparse
import copy
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from features import MEAN, STD, seen_through
from head import JOINTS, centers, decoded, loss
from labels import NAMES, in_photo, read
from torch import nn

SIDE, PATCH = 448, 14  # the input, and the patches of DINOv2
ROOM = 1.3  # the square has this many times the longer side of the bird
DIM, DEPTH, WIDTH = 768, 12, 256
SPREAD, REACH = 0.018, 0.07  # of the maps, as fractions of the square


class Teacher(nn.Module):
    def __init__(self, dino: Path):
        super().__init__()
        self.back = torch.hub.load(
            str(dino), "dinov2_vitb14_reg", source="local", pretrained=False
        )
        self.layers = [DEPTH * k // 4 - 1 for k in (1, 2, 3, 4)]
        self.into = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, WIDTH)) for _ in self.layers
        )
        self.up = nn.ConvTranspose2d(WIDTH, WIDTH, 2, 2)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(WIDTH, WIDTH, 3, padding=1),
                nn.GroupNorm(16, WIDTH),
                nn.GELU(),
                nn.Conv2d(WIDTH, WIDTH, 3, padding=1),
                nn.GroupNorm(16, WIDTH),
            )
            for _ in range(3)
        )
        self.place = nn.Conv2d(WIDTH, JOINTS, 1)
        self.bird = nn.Sequential(
            nn.LayerNorm(DIM), nn.Linear(DIM, WIDTH), nn.GELU(), nn.Dropout(0.2)
        )
        self.judge = nn.Sequential(
            nn.Linear(2 * WIDTH + 1, WIDTH), nn.GELU(), nn.Dropout(0.2)
        )
        self.verdict = nn.Linear(WIDTH, JOINTS)

    def forward(self, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns the logarithms of the maps with 64 x 64 cells, and the logits of being visible."""
        count = seen.shape[-1] // PATCH
        found = self.back.get_intermediate_layers(
            seen, self.layers, return_class_token=True
        )
        z = sum(into(patches) for into, (patches, _) in zip(self.into, found))
        z = self.up(z.transpose(1, 2).unflatten(2, (count, count)))
        for block in self.blocks:
            z = z + block(z)
        place = self.place(F.gelu(z)).flatten(2).float()
        chance = place.softmax(-1)
        # What is at the place of the joint, and the whole bird
        at = chance @ z.flatten(2).transpose(1, 2).float()
        bird = self.bird(found[-1][1])[:, None].expand(-1, JOINTS, -1).float()
        known = self.judge(torch.cat([at, bird, chance.amax(-1, keepdim=True)], -1))
        logits = (known * self.verdict.weight).sum(-1) + self.verdict.bias
        return place, logits.float()


def square(bird) -> np.ndarray:
    """The matrix from pixels of the photo to those of the input."""
    x0, y0, x1, y1 = np.array(bird.box) * [*bird.size, *bird.size]
    side = max(x1 - x0, y1 - y0) * ROOM
    x, y, zoom = (x0 + x1) / 2, (y0 + y1) / 2, SIDE / side
    return np.array([[zoom, 0, SIDE / 2 - zoom * x], [0, zoom, SIDE / 2 - zoom * y]])


def random_view(bird, rng) -> np.ndarray:
    """The bird turned by about 18 degrees, at a random place and size, often mirrored, and a little squashed."""
    turn = np.radians(np.clip(rng.normal(0, 18), -50, 50))
    squash = rng.uniform(-0.12, 0.12) * np.array([1, -1])
    scale = np.exp(rng.uniform(-0.3, 0.18) + squash)
    turned = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    linear = turned * scale[:, None]
    if rng.random() < 0.5:
        linear = linear @ np.diag([-1, 1])
    middle = np.array([SIDE / 2, SIDE / 2])
    shift = middle - linear @ middle + rng.uniform(-0.09, 0.09, 2) * SIDE
    return np.hstack([linear, shift[:, None]]) @ np.vstack([square(bird), [0, 0, 1]])


def example(bird, photo: np.ndarray, goal: np.ndarray, seed: int):
    """A random view of a bird, its joints as fractions of it, and which ones have a label. Joints outside of the view are
    hidden, which is NaN."""
    rng = np.random.default_rng(seed)
    matrix = random_view(bird, rng)
    joints = (in_photo(goal, bird) @ matrix[:, :2].T + matrix[:, 2]) / SIDE
    joints[((joints < 0) | (joints > 1)).any(-1)] = np.nan
    return seen_through(photo, matrix, rng, SIDE), joints, ~np.isinf(goal[:, 0])


def given(views: list[np.ndarray], device: str) -> torch.Tensor:
    pixels = (np.stack(views).astype("f4") / 255 - MEAN) / STD
    return torch.from_numpy(pixels.astype("f4")).to(device).permute(0, 3, 1, 2)


def groups(teacher: Teacher, rate: float, back: float) -> list[dict]:
    """The early layers of DINOv2 learn more slowly than the late ones, and these more slowly than the new ones."""
    found = []
    for name, each in teacher.named_parameters():
        speed = rate
        if name.startswith("back."):
            part = name.split(".")
            last = {"blocks": int(part[2]) if len(part) > 3 else 0, "norm": DEPTH - 1}
            speed = back * 0.8 ** (DEPTH - 1 - last.get(part[1], -1))
        decay = 0.05 if each.ndim > 1 else 0.0
        found.append(
            {"params": [each], "lr": speed, "most": speed, "weight_decay": decay}
        )
    return found


def opened(bird, photos: Path) -> np.ndarray:
    return cv2.imread(str(photos / f"{bird.photo}.jpg"))[..., ::-1]


def train(args) -> None:
    truth = read(args.labels)
    table = pd.read_parquet(args.birds)
    table = table[table.name.isin(truth) & (table.split == "train")]
    birds = list(table.itertuples())
    photos = [opened(bird, args.photos) for bird in birds]
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    teacher = Teacher(args.dino)
    weights = torch.load(args.dino / "dinov2_vitb14_reg.pth", map_location="cpu")
    teacher.back.load_state_dict(weights)
    teacher.to(args.device)
    # It is only for training without labels.
    teacher.back.mask_token.requires_grad = False
    best = torch.optim.AdamW(groups(teacher, args.rate, args.back))
    mean, at = copy.deepcopy(teacher), centers(SIDE // PATCH * 2, 1.0).to(args.device)
    parts = max(1, len(birds) // args.batch)
    steps, start, totals = args.steps or args.epochs * parts, time.time(), []
    print(len(birds), "birds,", steps, "steps", flush=True)

    def batches(pool):
        while True:
            for few in np.array_split(rng.permutation(len(birds)), parts):
                seeds = rng.integers(1 << 40, size=len(few))
                yield [
                    pool.submit(example, birds[k], photos[k], truth[birds[k].name], s)
                    for k, s in zip(few, seeds.tolist())
                ]

    with ThreadPoolExecutor(args.threads) as pool:
        source = batches(pool)
        ahead = [next(source) for _ in range(4)]
        for step in range(steps):
            views, *labels = zip(*(each.result() for each in ahead.pop(0)))
            ahead.append(next(source))
            points, known = (torch.tensor(np.stack(each)) for each in labels)
            points = points.float().to(args.device)
            for group in best.param_groups:
                share = min(1, (step + 1) / 100) * (
                    1 + math.cos(math.pi * step / steps)
                )
                group["lr"] = group["most"] * share / 2
            teacher.train()
            with torch.autocast(args.device, dtype=torch.bfloat16):
                place, seen = teacher(given(views, args.device))
            visible = points[..., 0].isfinite()
            known = known.to(args.device)
            total = loss(place, seen, points, visible, known, at, SPREAD)
            best.zero_grad()
            total.backward()
            nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
            best.step()
            totals.append(float(total.detach()))
            keep = min(0.998, (step + 1) / (step + 11))
            with torch.no_grad():
                for a, b in zip(mean.parameters(), teacher.parameters()):
                    a.lerp_(b, 1 - keep)
            if (step + 1) % 100 == 0 or step + 1 == steps:
                line = {"step": step + 1, "loss": round(float(np.mean(totals)), 4)}
                print(json.dumps(line | {"seconds": round(time.time() - start, 1)}))
                totals = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    half = {k: v.half().cpu() for k, v in mean.state_dict().items()}
    torch.save({"net": half}, args.out)


@torch.inference_mode()
def mark(args) -> None:
    teacher = Teacher(args.dino)
    teacher.load_state_dict(torch.load(args.weights, map_location="cpu")["net"])
    teacher.to(args.device).eval()
    at = centers(SIDE // PATCH * 2, 1.0).to(args.device)
    birds = list(pd.read_parquet(args.birds).itertuples())
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def view(bird):
        return seen_through(opened(bird, args.photos), square(bird), None, SIDE)

    with ThreadPoolExecutor(args.threads) as pool, args.out.open("w") as file:
        for k in range(0, len(birds), args.batch):
            few = birds[k : k + args.batch]
            with torch.autocast(args.device, dtype=torch.bfloat16):
                place, seen = teacher(given(list(pool.map(view, few)), args.device))
            points = decoded(place, at, REACH).cpu().numpy().astype(float)
            chance = (seen / args.heat).sigmoid().cpu().numpy()
            for bird, joints, sure in zip(few, points, chance):
                matrix = square(bird)
                in_it = (joints * SIDE - matrix[:, 2]) / matrix[0, 0]
                x0, y0, x1, y1 = bird.area
                rulers = (in_it - [x0, y0]) / [x1 - x0, y1 - y0] * 100
                line = {
                    "photo": bird.name,
                    **dict(zip(NAMES, rulers.round(1).tolist())),
                }
                line["seen"] = sure.round(4).tolist()
                file.write(json.dumps(line) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("what", choices=["train", "mark"])
    parser.add_argument("birds", type=Path, help="birds.parquet of select_birds.py")
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--labels", type=Path, nargs="+")
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--steps", type=int, help="instead of the epochs")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--rate", type=float, default=5e-4)
    parser.add_argument("--back", type=float, default=3e-5, help="the rate of DINOv2")
    parser.add_argument(
        "--heat", type=float, default=3, help="divides the logits of its marks"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    {"train": train, "mark": mark}[args.what](args)


if __name__ == "__main__":
    main()
