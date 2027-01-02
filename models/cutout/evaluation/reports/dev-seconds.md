# dev: seconds per photo

By `score.py times` on an RTX A5000 with nothing else running, once each, 100 photos per column.

| Birds detected | 1 | 2 to 4 | 5 or more |
|---|---|---|---|
| before, `base` | 0.11 | 0.24 | 0.96 |
| after, `after` | 0.10 | 0.22 | 0.83 |
| one look at all birds, `after-once` | 0.12 | 0.12 | 0.11 |
| before, with an input of 1,024 pixels, `birefnet-1024` | 0.16 | 0.40 | 1.64 |
