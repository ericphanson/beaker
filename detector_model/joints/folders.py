"""Make one folder for each labeler, with its share of the pages, list.txt and the instructions.

    python folders.py PAGES OUT --split train --prefix t --folders 9 [--seed 1]

The birds are shuffled, so that each labeler gets all kinds. Another seed and prefix give a second, independent labeling.
"""

import argparse
import random
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("pages", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--folders", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    names = sorted(path.stem for path in args.pages.glob(f"{args.split}-*.jpg"))
    random.Random(args.seed).shuffle(names)
    for k in range(args.folders):
        folder, few = args.out / f"{args.prefix}{k + 1}", names[k :: args.folders]
        folder.mkdir(parents=True)
        for name in few:
            shutil.copy(args.pages / f"{name}.jpg", folder)
        (folder / "list.txt").write_text("\n".join(few) + "\n")
        shutil.copy(Path(__file__).with_name("LABELS.md"), folder)
        print(folder, len(few))


if __name__ == "__main__":
    main()
