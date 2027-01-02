"""How far two independent labelings of the same birds are apart.

python noise.py DIR FIRST.jsonl SECOND.jsonl
"""

import sys
from pathlib import Path

import pandas as pd
from labels import errors, read, table

birds = pd.read_parquet(Path(sys.argv[1]) / "birds.parquet")
first, second = (read([Path(name)]) for name in sys.argv[2:4])
rows = errors(first, second, birds[birds.name.isin(first)])
print(rows.bird.nunique(), "birds")
print(table(rows).to_string())
for kind, group in rows.groupby("kind"):
    print(f"\n{kind}\n{table(group).to_string()}")
