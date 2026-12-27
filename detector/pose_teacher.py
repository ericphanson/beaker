# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy", "open-clip-torch>=3.2", "pillow", "torch>=2.8"]
# ///
"""BioCLIP 2's patch features around the main bird, from which poses of unlabeled photos are read.

    python -I pose_teacher.py --photos DIR --birds features.npz --out teacher.npz

The features are those of bioclip2-mobile's experiment 064: ClearCLIP's version of the last block and the
normalized tokens after blocks 14, 17 and 20, averaged over the patches in the bird's box and in a ring around it.
`features.py` has found the birds. Needs a GPU.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import open_clip
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

HUB = "hf-hub:imageomics/bioclip-2"
SIDE, GRID = 224, 16
BLOCKS = (14, 17, 20)
# The ring ends at a square 1.5 times as long as the longer side of the box.
WINDOW = 1.5


def region(box: np.ndarray, width: int, height: int) -> np.ndarray:
    """The patches whose centre is in the bird's box or in the square around it."""
    x0, y0, x1, y1 = box * (width, height, width, height)
    side = min(max(WINDOW * max(x1 - x0, y1 - y0), 8), min(width, height))
    left = np.clip((x0 + x1) / 2 - side / 2, 0, width - side)
    top = np.clip((y0 + y1) / 2 - side / 2, 0, height - side)
    centres = (np.arange(GRID) + 0.5) / GRID
    x, y = np.meshgrid(centres * width, centres * height)
    square = (x >= left) & (x < left + side) & (y >= top) & (y < top + side)
    inside = (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    chosen = square | inside
    if not chosen.any():
        distance = (x - (x0 + x1) / 2) ** 2 + (y - (y0 + y1) / 2) ** 2
        chosen.flat[distance.argmin()] = True
    return chosen.ravel()


def tokens(visual, x: torch.Tensor) -> torch.Tensor:
    """(photos, patches, width): the four layers side by side."""
    x = visual._embeds(x)
    layers = []
    for i, block in enumerate(visual.transformer.resblocks[:-1]):
        x = block(x)
        if i in BLOCKS:
            layers.append(F.layer_norm(x[:, 1:].float(), x.shape[-1:]))
    # ClearCLIP (Lan et al. 2024): the last block's attention among queries, without residual and feed-forward.
    last = visual.transformer.resblocks[-1]
    attention = last.attn
    heads, width = attention.num_heads, x.shape[-1]
    split = F.linear(last.ln_1(x), attention.in_proj_weight, attention.in_proj_bias)
    query, _, value = split.chunk(3, dim=-1)
    query, value = (
        t.unflatten(-1, (heads, -1)).transpose(1, 2) for t in (query, value)
    )
    weights = (query @ query.transpose(-1, -2) * (width // heads) ** -0.5).softmax(-1)
    clear = attention.out_proj((weights @ value).transpose(1, 2).flatten(2))
    clear = F.normalize(visual.ln_post(clear[:, 1:]) @ visual.proj, dim=-1)
    return torch.cat([clear.float(), *layers], -1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--photos", type=Path, required=True)
    parser.add_argument("--birds", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    files = {p.stem: p for p in args.photos.rglob("*") if p.is_file()}
    known = np.load(args.birds)
    first = np.unique(known["bird_photo"], return_index=True)
    boxes = known["boxes"][first[1]]
    names = known["photo"][first[0]]

    model = open_clip.create_model(HUB).cuda().eval()
    visual = model.visual.half()
    mean, std = (
        torch.tensor(v).view(1, 3, 1, 1).cuda().half()
        for v in (visual.image_mean, visual.image_std)
    )

    def read(k: int):
        with Image.open(files[names[k]]) as photo:
            photo = ImageOps.exif_transpose(photo).convert("RGB")
        pixels = np.asarray(photo.resize((SIDE, SIDE), Image.BICUBIC))
        return pixels, region(boxes[k], *photo.size)

    rows, start = [], time.time()
    with ThreadPoolExecutor(8) as pool, torch.inference_mode():
        for at in range(0, len(names), args.batch):
            some = pool.map(read, range(at, min(at + args.batch, len(names))))
            pixels, chosen = (np.stack(part) for part in zip(*some, strict=True))
            x = torch.from_numpy(pixels).cuda().permute(0, 3, 1, 2).half() / 255
            weights = torch.from_numpy(chosen).cuda().float()
            weights /= weights.sum(1, keepdim=True)
            found = torch.einsum(
                "np,npw->nw", weights, tokens(visual, (x - mean) / std)
            )
            rows.append(found.half().cpu().numpy())
            if at % (20 * args.batch) == 0:
                print(f"{at} of {len(names)}, {time.time() - start:.0f} s", flush=True)
    np.savez(args.out, photo=names, boxring=np.concatenate(rows))


if __name__ == "__main__":
    main()
