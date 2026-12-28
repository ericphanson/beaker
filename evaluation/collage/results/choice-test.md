# The test of choosing one bird of each species

Output of `choice.py score`. [PLAN.md](../PLAN.md#choosing-one-bird-of-each-species) explains the terms, and [RESULTS.md](../RESULTS.md#choosing-one-bird-of-each-species) what the numbers mean. Numbers are percentages with 95% intervals.

```bash
score="uv run --with-requirements choice.py python -I choice.py score"
answers="choice-key.csv labels/choice-judge-1.csv labels/choice-judge-2.csv"
$score choices/scored $answers
$score choices/corrected $answers --unjudged whole
$score choices/corrected $answers --unjudged missing
```

## As scored

On 28 December 2026 at 13:58 UTC, with the choices, the script and the plan of commit abafb65.

The judges gave the same answer for 94% of 265 birds.
Judge 1 gave the same answer again for 16 of 16 birds.
Judge 2 gave the same answer again for 16 of 16 birds.
Birds: {'whole': 177, 'disputed': 30, 'missing': 58} 

213 species, 172 with a whole bird. Percentages with 95% intervals:

| | Shown with a missing part | Lost, of those with a whole bird | Shown |
|---|---|---|---|
| commit f6ba460 | 8.9 (5.2 to 13.1) | 10.5 (6.1 to 15.3) | 169 |
| the same with fewer than six species | 18.8 (13.6 to 24.4) | 0.0 (0.0 to 0.0) | 213 |
| new choice, new rules | 6.1 (3.3 to 9.4) | 4.1 (1.2 to 7.3) | 183 |
| new choice, today's rules | 8.9 (5.6 to 13.1) | 4.1 (1.2 to 7.2) | 183 |

Differences in what is shown with a missing part:

- new choice, new rules, compared with commit f6ba460: -2.8 (-6.6 to 0.5)
- new choice, new rules, compared with the same with fewer than six species: -12.7 (-17.4 to -8.5)
- new choice, new rules, compared with new choice, today's rules: -2.8 (-6.1 to 0.5)
- new choice, today's rules, compared with commit f6ba460: 0.0 (-1.9 to 1.9)
- errors with the new rules, compared with today's in the same choice: -2.8 (-6.6 to 0.9)

| Reason | commit f6ba460 | new choice, new rules | new choice, today's rules |
|---|---|---|---|
| hidden | 18 | 11 | 18 |
| cut off | 0 | 0 | 0 |
| bad cutout | 2 | 3 | 2 |

## Corrected

`choose.rs` had [two mistakes](../RESULTS.md#two-mistakes-in-the-evaluation-program). These are the choices of the corrected program for the same photos, detections and rules, with the same answers. No judge saw two of the birds, so there are two versions.

### If these two birds are whole

The judges gave the same answer for 94% of 265 birds.
Judge 1 gave the same answer again for 16 of 16 birds.
Judge 2 gave the same answer again for 16 of 16 birds.
Birds: {'whole': 177, 'disputed': 30, 'missing': 58} 

No judge saw these birds, which count as whole: 023-2-0 169-3-0 

213 species, 174 with a whole bird. Percentages with 95% intervals:

| | Shown with a missing part | Lost, of those with a whole bird | Shown |
|---|---|---|---|
| commit f6ba460 | 8.9 (5.2 to 13.1) | 10.9 (6.5 to 15.7) | 169 |
| the same with fewer than six species | 18.8 (13.6 to 24.4) | 0.0 (0.0 to 0.0) | 213 |
| new choice, new rules | 6.1 (3.3 to 9.4) | 1.7 (0.0 to 4.0) | 187 |
| new choice, today's rules | 10.3 (6.6 to 14.6) | 2.3 (0.6 to 4.7) | 190 |

Differences in what is shown with a missing part:

- new choice, new rules, compared with commit f6ba460: -2.8 (-6.6 to 0.5)
- new choice, new rules, compared with the same with fewer than six species: -12.7 (-17.4 to -8.5)
- new choice, new rules, compared with new choice, today's rules: -4.2 (-7.5 to -1.4)
- new choice, today's rules, compared with commit f6ba460: 1.4 (0.0 to 3.3)
- errors with the new rules, compared with today's in the same choice: -4.7 (-8.0 to -1.9)

| Reason | commit f6ba460 | new choice, new rules | new choice, today's rules |
|---|---|---|---|
| hidden | 18 | 11 | 20 |
| cut off | 0 | 0 | 0 |
| bad cutout | 2 | 3 | 3 |

### If a part is missing in both

The judges gave the same answer for 94% of 265 birds.
Judge 1 gave the same answer again for 16 of 16 birds.
Judge 2 gave the same answer again for 16 of 16 birds.
Birds: {'whole': 177, 'disputed': 30, 'missing': 58} 

No judge saw these birds, which count as missing: 023-2-0 169-3-0 

213 species, 172 with a whole bird. Percentages with 95% intervals:

| | Shown with a missing part | Lost, of those with a whole bird | Shown |
|---|---|---|---|
| commit f6ba460 | 8.9 (5.2 to 13.1) | 10.5 (6.1 to 15.3) | 169 |
| the same with fewer than six species | 18.8 (13.6 to 24.4) | 0.0 (0.0 to 0.0) | 213 |
| new choice, new rules | 7.0 (3.8 to 10.8) | 1.7 (0.0 to 4.0) | 187 |
| new choice, today's rules | 10.8 (7.0 to 15.0) | 2.3 (0.6 to 4.7) | 190 |

Differences in what is shown with a missing part:

- new choice, new rules, compared with commit f6ba460: -1.9 (-5.2 to 1.4)
- new choice, new rules, compared with the same with fewer than six species: -11.7 (-16.4 to -7.5)
- new choice, new rules, compared with new choice, today's rules: -3.8 (-6.6 to -0.9)
- new choice, today's rules, compared with commit f6ba460: 1.9 (0.5 to 3.8)
- errors with the new rules, compared with today's in the same choice: -4.2 (-7.5 to -1.4)

| Reason | commit f6ba460 | new choice, new rules | new choice, today's rules |
|---|---|---|---|
| hidden | 18 | 11 | 20 |
| cut off | 0 | 0 | 0 |
| bad cutout | 2 | 3 | 3 |
