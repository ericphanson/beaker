# Rules for missing parts on the validation birds

Output of `choice.py dev`. All 618 birds of [birds.csv](../birds.csv) are validation birds here, because the test of the old question has been opened. [PLAN.md](../PLAN.md#choosing-one-bird-of-each-species) explains the rules and the terms. Numbers are percentages with 95% intervals. The simulation has no intervals, since real photos of one species resemble each other more than these.

168 birds with a missing part, 100 of them so that a judge left them out, 257 whole

| Rules | Rejects birds with a missing part | of those left out | Difference from the new rules | Rejects whole birds |
|---|---|---|---|---|
| today's rules | 69.0 (62.0 to 76.1) | 82.0 (74.4 to 89.1) | -8.9 (-15.6 to -2.3) | 16.0 (11.7 to 20.5) |
| limits of 8d613e3 | 63.1 (55.8 to 70.4) | 76.0 (67.4 to 84.2) | -14.9 (-20.4 to -9.8) | 1.9 (0.4 to 3.8) |
| **new rules** | 78.0 (71.3 to 84.2) | 87.0 (80.0 to 93.3) | 0.0 (0.0 to 0.0) | 3.5 (1.5 to 5.9) |
| without the largest piece | 54.8 (47.0 to 62.3) | 63.0 (53.3 to 72.3) | -23.2 (-29.8 to -17.1) | 3.1 (1.2 to 5.4) |
| largest piece 90% | 75.0 (68.2 to 81.5) | 85.0 (77.6 to 91.7) | -3.0 (-5.8 to -0.6) | 3.1 (1.2 to 5.4) |
| largest piece 97.5% | 79.8 (73.4 to 85.8) | 88.0 (81.1 to 94.1) | 1.8 (0.0 to 4.1) | 4.3 (2.0 to 6.9) |
| without gaps | 72.6 (65.6 to 79.4) | 85.0 (77.7 to 91.8) | -5.4 (-9.1 to -2.2) | 2.3 (0.8 to 4.3) |
| gaps 1% | 84.5 (78.7 to 89.9) | 92.0 (86.3 to 96.9) | 6.5 (3.0 to 10.5) | 12.8 (8.9 to 17.0) |
| gaps 4% | 74.4 (67.6 to 81.0) | 86.0 (78.7 to 92.5) | -3.6 (-6.6 to -1.1) | 2.3 (0.8 to 4.3) |
| without the edge of the photo | 60.7 (53.2 to 68.0) | 71.0 (61.8 to 79.8) | -17.3 (-23.2 to -11.8) | 3.5 (1.5 to 5.9) |
| edge 7.5% | 80.4 (74.0 to 86.2) | 89.0 (82.5 to 94.8) | 2.4 (0.6 to 4.9) | 8.2 (4.9 to 11.5) |
| edge 30% | 74.4 (67.6 to 80.9) | 83.0 (75.2 to 90.1) | -3.6 (-6.6 to -1.1) | 3.5 (1.5 to 5.9) |
| without the head | 75.0 (68.3 to 81.5) | 82.0 (73.9 to 89.4) | -3.0 (-5.8 to -0.6) | 1.6 (0.4 to 3.2) |

12000 made-up species of 3 to 6 ordinary birds:

| | Shown with a missing part | so that a judge left it out | Lost, of those with a whole bird |
|---|---|---|---|
| best bird, fewer than six species | 25.2% | 10.8% | 0.0% |
| best bird, 12 species (f6ba460) | 14.0% | 3.5% | 16.4% |
| new choice, today's rules | 16.2% | 4.4% | 0.3% |
| new choice, limits of 8d613e3 | 14.5% | 4.2% | 0.0% |
| **new choice, new rules** | 8.1% | 0.5% | 0.1% |
