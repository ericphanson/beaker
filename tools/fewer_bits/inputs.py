"""Second moments of the inputs of the species model's location network and of its last layers, for quantize.py --more-inputs.

    python inputs.py MODEL.onnx CROPS PLACES.parquet --out INPUTS.pt

These layers see one input for each bird, so the few thousand crops of collect.py are too few for them. They are cheap to run, so we
take 20,000 places and days of the training photos, and a third as many inputs without a place. CROPS is the directory of the
crops, for the last layers of the image network."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import torch
from collect import GPU
from graph import Net
from photos import identify

COUNT = 20_000


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", type=Path)
    parser.add_argument("crops", type=Path)
    parser.add_argument("places", type=Path, help="lat, lon, day and split of photos")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    net = Net(onnx.load(args.model), GPU)
    sums, seen = {}, {}

    def note(part: str, share: float = 1):
        """Adds the inputs of the layers whose weights have names with this start."""

        def before(k: int, given) -> None:
            kind, inputs, _, _ = net.nodes[k]
            name = inputs[1] if len(inputs) > 1 else ""
            if kind == "Gemm" and name.startswith(part) and given[1].numel() >= 1024:
                values = given[0].double()
                old = sums.get(name, (0, 0))
                sums[name] = (
                    old[0] + share * values.T @ values,
                    old[1] + share * values.sum(0),
                )
                seen[name] = seen.get(name, 0) + share * len(values)

        return before

    table = pd.read_parquet(args.places, columns=["lat", "lon", "day", "split"])
    table = table[table.split == "train"].dropna(subset=["lat", "lon"])
    table = table.sample(COUNT, random_state=0)
    places = table[["lat", "lon"]].astype(np.float32)
    places["day"] = pd.to_datetime(table.day).dt.day_of_year.astype(np.float32)
    places = torch.from_numpy(places.to_numpy(np.float32)).to(GPU)
    photo = torch.zeros(1, 3, 280, 280, device=GPU)
    with torch.no_grad():
        for place in places.split(1000):
            net({"photo": photo, "place": place}, note("place."))
        nowhere = torch.full((1, 3), torch.nan, device=GPU)
        net({"photo": photo, "place": nowhere}, note("place.", COUNT // 3))
        for k, feeds in enumerate(identify(args.crops)):
            if k % 2 == 0:  # each crop comes twice, with and without its place
                net({n: v.to(GPU) for n, v in feeds.items()}, note("picture."))
    result = {
        n: ((a / seen[n]).cpu(), (b / seen[n]).cpu()) for n, (a, b) in sums.items()
    }
    torch.save(result, args.out)


if __name__ == "__main__":
    main()
