"""Evaluate BioCLIP 2 on the same test crops, for comparison. It has an MIT license, and is much larger than our model.

    python reference.py --data DIR --out bioclip2.json

We use the model zero-shot: we compute text embeddings for the scientific and English names of all species, and choose
the species whose embedding is closest to that of the image. BioCLIP 2 was trained on iNaturalist photos, and we did not
check whether these include our test photos, so its accuracy may be overestimated.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn.functional as F
from data import MEAN, STD, as_run, loader, read

NAME = "hf-hub:imageomics/bioclip-2"
TEXTS = (
    "a photo of {} with common name {}.",
    "a photo of the {}, commonly called {}, in the wild.",
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    species = pd.read_parquet(args.data / "species.parquet").sort_values("label")
    table = read(args.data)
    table = table[(table.split == "test") & (table.label >= 0)].reset_index(drop=True)
    model, _, prepare = open_clip.create_model_and_transforms(NAME)
    model = model.cuda().eval()
    tokens = open_clip.get_tokenizer(NAME)
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        words = 0
        for text in TEXTS:
            lines = [
                text.format(*n)
                for n in zip(species.scientific, species.english, strict=True)
            ]
            parts = [
                model.encode_text(tokens(lines[k : k + 256]).cuda())
                for k in range(0, len(lines), 256)
            ]
            words = words + F.normalize(torch.cat(parts).float(), dim=-1)
        words = F.normalize(words, dim=-1)
        # Our crops are normalized with the mean and standard deviation of ImageNet, but CLIP uses different ones.
        own, clip = (
            (MEAN, STD),
            (prepare.transforms[-1].mean, prepare.transforms[-1].std),
        )
        (m0, s0), (m1, s1) = (
            [torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in pair]
            for pair in (own, clip)
        )
        best = []
        rows = np.array_split(np.arange(len(table)), len(table) // 256 + 1)
        for photos, _ in loader(args.data / "crops.bin", table, rows, 12):
            x = (as_run(photos.cuda(), 224) * s0 + m0 - m1) / s1
            seen = F.normalize(model.encode_image(x).float(), dim=-1)
            best.append((seen @ words.T).topk(5, 1).indices.cpu().numpy())
    best = np.concatenate(best)
    truth = table.label.to_numpy()
    report = {
        "model": NAME,
        "parameters": sum(p.numel() for p in model.visual.parameters()),
    }
    for sample in ("balanced", "natural"):
        own = (table["sample"] == sample).to_numpy()
        entry = {
            "photos": int(own.sum()),
            "top1": round(float((best[own, 0] == truth[own]).mean()), 4),
            "top5": round(float((best[own] == truth[own][:, None]).any(1).mean()), 4),
        }
        for level in ("genus", "family"):
            names = species[level].to_numpy()
            entry[level] = round(
                float((names[best[own, 0]] == names[truth[own]]).mean()), 4
            )
        report[sample] = entry
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
