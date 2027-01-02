# The new cutout file (v4.1) and the one before (v4) on all validation photos

Both ran in the same build of beaker, with the new detector. Made with the scripts in [`models/cutout/evaluation`](../../cutout/evaluation): `score.py report`, `thin.py report` and
`pieces.py report`.

## v4.1 against v4

|  | only first | only other | difference, 95% interval |
| --- | --- | --- | --- |
| spoiled | 5 | 3 | -0.1 points (-0.3 to +0.1) |
| spoiled, at 5% | 10 | 9 | -0.0 points (-0.4 to +0.3) |
| spoiled, at 20% | 1 | 1 | +0.0 points (-0.1 to +0.1) |
| - over 10% of the birds missing | 4 | 2 | -0.1 points (-0.3 to +0.1) |
| - over 10% stray | 1 | 1 | +0.0 points (-0.1 to +0.1) |
| - a bird mostly missing | 0 | 1 | +0.0 points (+0.0 to +0.1) |
| - a bird missing that the detector missed | 0 | 0 | +0.0 points (-0.2 to +0.2) |
| hazy | 3 | 3 | +0.0 points (-0.2 to +0.2) |
| nothing shown | 0 | 0 | +0.0 points (-0.2 to +0.2) |
| nothing shown of detected birds | 0 | 0 | +0.0 points (-0.2 to +0.2) |

With 2 birds or more:

|  | only first | only other | difference, 95% interval |
| --- | --- | --- | --- |
| spoiled | 1 | 2 | +0.3 points (-0.6 to +1.4) |

With another bird within the margin:

|  | only first | only other | difference, 95% interval |
| --- | --- | --- | --- |
| spoiled | 1 | 2 | +0.4 points (-0.9 to +1.9) |

|  | only first | only other | difference, 95% interval |
| --- | --- | --- | --- |
| trimmed picture cuts a bird | 0 | 0 | +0.0 points (-0.2 to +0.2) |
| bounds over a fifth too long | 0 | 1 | +0.0 points (+0.0 to +0.1) |
| either | 0 | 1 | +0.0 points (+0.0 to +0.1) |

v4 shows nothing of detected birds, though v4.1 is not spoiled: 0 of 2382, 0.0% (0.0 to 0.2)

v4.1 shows nothing of detected birds, though v4 is not spoiled: 0 of 2382, 0.0% (0.0 to 0.2)

|  | only first | only other | difference, 95% interval |
| --- | --- | --- | --- |
| a bird detected | 0 | 0 | +0.0 points (-0.3 to +0.3) |
| something shown | 0 | 0 | +0.0 points (-0.3 to +0.3) |
| nothing shown of what was detected | 0 | 0 | +0.0 points (-8.8 to +8.8) |

| photos with | n | spoiled, 95% interval | difference, 99% interval |
| --- | --- | --- | --- |
| largest bird under 10% | 176 | 40.3% (32.4 to 48.0) | +0.0 points (-3.2 to +3.2) |
| largest bird 10 to 30% | 419 | 16.9% (13.5 to 20.6) | +0.0 points (-1.0 to +0.9) |
| largest bird 30 to 60% | 880 | 8.9% (6.9 to 11.0) | +0.0 points (-0.6 to +0.7) |
| largest bird 60% or more | 975 | 3.2% (2.1 to 4.4) | -0.2 points (-0.6 to +0.0) |
| 1 bird | 2117 | 7.1% (6.0 to 8.3) | -0.1 points (-0.4 to +0.1) |
| 2 birds or more | 333 | 30.0% (24.7 to 35.6) | +0.3 points (-0.9 to +1.8) |
| 5 birds or more | 111 | 44.1% (34.5 to 54.5) | +0.9 points (+0.0 to +4.0) |
| another bird within the margin | 244 | 32.0% (25.7 to 38.6) | +0.4 points (-1.4 to +2.4) |
| something in front | 296 | 19.3% (13.8 to 24.7) | +0.0 points (-1.3 to +1.3) |
| cut off by the photo | 336 | 3.9% (2.0 to 5.9) | +0.0 points (-1.8 to +1.8) |
| hidden (COD10K) | 145 | 20.7% (14.5 to 27.6) | +0.0 points (-2.8 to +2.8) |
| among plants | 430 | 7.2% (4.8 to 9.7) | -0.2 points (-0.9 to +0.0) |
| on water | 330 | 6.7% (4.2 to 9.6) | -0.3 points (-1.8 to +0.9) |
| in flight | 200 | 2.0% (0.5 to 4.1) | +0.0 points (-2.8 to +2.8) |
| spread wings, long legs | 556 | 8.1% (5.9 to 10.4) | +0.2 points (-0.5 to +1.1) |
| dark | 23 | 4.3% (0.0 to 13.0) | +0.0 points (-20.6 to +20.6) |
| COCONut | 556 | 20.0% (16.7 to 23.4) | -0.2 points (-1.1 to +0.5) |
| Open Images | 1446 | 2.8% (2.0 to 3.8) | -0.1 points (-0.3 to +0.0) |
| VOC | 201 | 12.9% (8.5 to 17.9) | +0.0 points (-2.6 to +2.6) |
| OVIS | 84 | 42.9% (29.8 to 57.1) | +0.0 points (-4.8 to +4.8) |
| EntitySeg and BIG | 18 | 44.4% (22.2 to 66.7) | +0.0 points (-25.5 to +25.5) |

edge error, shrunk, 88 photos: v4 0.1002 (0.0903 to 0.1102); v4.1 0.1002 (0.0902 to 0.1103); ratio 1.000 (0.990 to 1.010); v4.1 higher in 42.0% (31.8 to 52.3) of the photos

## Thin parts

|  | thin pixels kept, 1557 birds | birds that lost a part, 1002 birds | birds that lost a leg, 812 birds | added, 2147 birds | birds with an extra part, 2147 birds |
| --- | --- | --- | --- | --- | --- |
| `v4` | 76.9% (+0.0: -0.4 to +0.4) | 28.6% (+0.0: -0.5 to +0.5) | 28.6% (+0.0: -0.6 to +0.6) | 0.10% (+0.00: -0.00 to +0.00) | 4.8% (+0.0: -0.3 to +0.3) |
| `v4.1` | 76.8% (-0.2: -0.3 to +0.0) | 29.0% (+0.4: -0.5 to +1.3) | 28.9% (+0.4: -0.6 to +1.4) | 0.10% (-0.00: -0.01 to +0.00) | 4.8% (-0.0: -0.6 to +0.5) |

## Separate parts

Parts of a bird that v4 shows and v4.1 doesn't:

|  | loose | loose 1% | lost 0.1% | lost 0.3% | lost 1% | lost 3% |
| --- | --- | --- | --- | --- | --- | --- |
| `v4` | 5.4% | 4.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `v4.1` | 5.4% (+0.0: -0.33 to +0.33) | 3.8% (-0.1: -0.42 to +0.17) | 18.1% (+18.1: +15.76 to +20.70) | 5.8% (+5.8: +4.77 to +7.02) | 1.2% (+1.2: +0.80 to +1.67) | 0.3% (+0.3: +0.12 to +0.50) |

Parts of a bird that v4.1 shows and v4 doesn't:

|  | loose | loose 1% | lost 0.1% | lost 0.3% | lost 1% | lost 3% |
| --- | --- | --- | --- | --- | --- | --- |
| `v4.1` | 5.4% | 3.8% | 0.0% | 0.0% | 0.0% | 0.0% |
| `v4` | 5.4% (+0.0: -0.33 to +0.33) | 4.0% (+0.1: -0.17 to +0.42) | 18.6% (+18.6: +15.94 to +21.33) | 7.3% (+7.3: +6.01 to +8.56) | 2.0% (+2.0: +1.45 to +2.48) | 0.6% (+0.6: +0.34 to +0.90) |

## Both new files against both files before

The detector v3.1 with the cutout file v4.1 ("after"), against v3.0 with v4 ("before"). Before, 261 of 2450 cutouts were spoiled, 10.7% (9.3 to 12.1).

|  | only first | only other | difference, 95% interval |
| --- | --- | --- | --- |
| spoiled | 33 | 21 | -0.5 points (-1.1 to +0.1) |
| spoiled, at 5% | 48 | 28 | -0.8 points (-1.5 to -0.1) |
| spoiled, at 20% | 21 | 14 | -0.3 points (-0.7 to +0.2) |
| - over 10% of the birds missing | 22 | 8 | -0.6 points (-1.0 to -0.1) |
| - over 10% stray | 14 | 16 | +0.1 points (-0.4 to +0.6) |
| - a bird mostly missing | 13 | 7 | -0.2 points (-0.6 to +0.1) |
| - a bird missing that the detector missed | 4 | 2 | -0.1 points (-0.3 to +0.1) |
| hazy | 5 | 7 | +0.1 points (-0.2 to +0.4) |
| nothing shown | 9 | 5 | -0.2 points (-0.4 to +0.1) |
| nothing shown of detected birds | 0 | 0 | +0.0 points (-0.2 to +0.2) |

With 2 birds or more:

|  | only first | only other | difference, 95% interval |
| --- | --- | --- | --- |
| spoiled | 8 | 6 | -0.6 points (-2.8 to +1.6) |

With another bird within the margin:

|  | only first | only other | difference, 95% interval |
| --- | --- | --- | --- |
| spoiled | 7 | 4 | -1.2 points (-3.9 to +1.3) |

|  | only first | only other | difference, 95% interval |
| --- | --- | --- | --- |
| trimmed picture cuts a bird | 0 | 0 | +0.0 points (-0.2 to +0.2) |
| bounds over a fifth too long | 4 | 3 | -0.0 points (-0.3 to +0.2) |
| either | 4 | 3 | -0.0 points (-0.3 to +0.2) |

before shows nothing of detected birds, though after is not spoiled: 0 of 2378, 0.0% (0.0 to 0.2)

after shows nothing of detected birds, though before is not spoiled: 0 of 2382, 0.0% (0.0 to 0.2)

|  | only first | only other | difference, 95% interval |
| --- | --- | --- | --- |
| a bird detected | 7 | 7 | +0.0 points (-0.6 to +0.6) |
| something shown | 7 | 7 | +0.0 points (-0.6 to +0.6) |
| nothing shown of what was detected | 0 | 0 | +0.0 points (-10.3 to +10.3) |

| photos with | n | spoiled, 95% interval | difference, 99% interval |
| --- | --- | --- | --- |
| largest bird under 10% | 176 | 41.5% (33.5 to 49.4) | -1.1 points (-5.7 to +3.5) |
| largest bird 10 to 30% | 419 | 18.4% (14.9 to 22.4) | -1.4 points (-4.3 to +1.0) |
| largest bird 30 to 60% | 880 | 8.8% (6.7 to 10.9) | +0.1 points (-0.9 to +1.2) |
| largest bird 60% or more | 975 | 3.5% (2.3 to 4.7) | -0.5 points (-1.5 to +0.4) |
| 1 bird | 2117 | 7.5% (6.3 to 8.7) | -0.5 points (-1.2 to +0.2) |
| 2 birds or more | 333 | 30.9% (25.6 to 36.7) | -0.6 points (-3.5 to +2.3) |
| 5 birds or more | 111 | 45.0% (35.2 to 55.7) | +0.0 points (-4.6 to +4.7) |
| another bird within the margin | 244 | 33.6% (26.9 to 40.6) | -1.2 points (-4.9 to +2.0) |
| something in front | 296 | 18.9% (13.4 to 24.7) | +0.3 points (-2.7 to +3.6) |
| cut off by the photo | 336 | 5.4% (3.0 to 7.8) | -1.5 points (-3.6 to +0.3) |
| hidden (COD10K) | 145 | 22.8% (16.6 to 29.7) | -2.1 points (-7.6 to +2.1) |
| among plants | 430 | 7.2% (4.8 to 9.8) | -0.2 points (-1.4 to +0.7) |
| on water | 330 | 7.3% (4.6 to 10.3) | -0.9 points (-2.4 to +0.0) |
| in flight | 200 | 2.0% (0.5 to 4.0) | +0.0 points (-2.0 to +2.0) |
| spread wings, long legs | 556 | 8.5% (6.2 to 10.9) | -0.2 points (-1.8 to +1.4) |
| dark | 23 | 4.3% (0.0 to 13.0) | +0.0 points (-20.6 to +20.6) |
| COCONut | 556 | 20.9% (17.5 to 24.3) | -1.1 points (-3.1 to +0.9) |
| Open Images | 1446 | 2.8% (2.0 to 3.8) | -0.1 points (-0.8 to +0.5) |
| VOC | 201 | 12.9% (8.5 to 17.9) | +0.0 points (-2.5 to +2.5) |
| OVIS | 84 | 44.0% (28.6 to 59.5) | -1.2 points (-10.7 to +8.3) |
| EntitySeg and BIG | 18 | 44.4% (22.2 to 66.7) | +0.0 points (-25.5 to +25.5) |

edge error, shrunk, 80 photos: before 0.0976 (0.0871 to 0.1088); after 0.0968 (0.0863 to 0.1076); ratio 0.992 (0.964 to 1.018); after higher in 50.0% (38.8 to 61.3) of the photos

Thin parts, of the 2,148 birds that both detectors find:

|  | thin pixels kept, 1555 birds | birds that lost a part, 1001 birds | birds that lost a leg, 811 birds | added, 2145 birds | birds with an extra part, 2145 birds |
| --- | --- | --- | --- | --- | --- |
| before | 77.0% | 28.7% | 29.0% | 0.10% | 4.5% |
| after | 76.8% (-0.2: -0.6 to +0.2) | 29.1% (+0.4: -0.9 to +1.7) | 29.0% (+0.0: -1.4 to +1.4) | 0.10% (-0.00: -0.01 to +0.01) | 4.8% (+0.3: -0.4 to +1.0) |

## v4 alone

2450 photos with birds in 1805 groups; 1253 without; 0 failed.

|  | photos | share, 95% interval |
| --- | --- | --- |
| spoiled | 251 of 2450 | 10.2% (9.0 to 11.6) |
| spoiled, at 5% | 357 of 2450 | 14.6% (13.1 to 16.1) |
| spoiled, at 20% | 196 of 2450 | 8.0% (6.8 to 9.2) |
| - over 10% of the birds missing | 133 of 2450 | 5.4% (4.5 to 6.4) |
| - over 10% stray | 74 of 2440 | 3.0% (2.3 to 3.8) |
| - a bird mostly missing | 148 of 2450 | 6.0% (5.0 to 7.2) |
| - a bird missing that the detector missed | 76 of 2450 | 3.1% (2.4 to 3.9) |
| hazy | 18 of 2439 | 0.7% (0.4 to 1.1) |
| nothing shown | 68 of 2450 | 2.8% (2.1 to 3.5) |
| nothing shown of detected birds | 0 of 2382 | 0.0% (0.0 to 0.2) |

|  | photos | share, 95% interval |
| --- | --- | --- |
| trimmed picture cuts a bird | 0 of 2199 | 0.0% (0.0 to 0.2) |
| bounds over a fifth too long | 13 of 2192 | 0.6% (0.3 to 0.9) |
| either | 16 of 2199 | 0.7% (0.4 to 1.1) |

|  | photos | share, 95% interval |
| --- | --- | --- |
| a bird detected | 42 of 1253 | 3.4% (2.4 to 4.5) |
| something shown | 42 of 1253 | 3.4% (2.4 to 4.5) |
| nothing shown of what was detected | 0 of 42 | 0.0% (0.0 to 8.8) |

| photos with | n | spoiled, 95% interval |
| --- | --- | --- |
| largest bird under 10% | 176 | 40.3% (32.4 to 48.0) |
| largest bird 10 to 30% | 419 | 16.9% (13.5 to 20.6) |
| largest bird 30 to 60% | 880 | 8.9% (6.9 to 11.0) |
| largest bird 60% or more | 975 | 3.2% (2.1 to 4.4) |
| 1 bird | 2117 | 7.1% (6.0 to 8.3) |
| 2 birds or more | 333 | 30.0% (24.7 to 35.6) |
| 5 birds or more | 111 | 44.1% (34.5 to 54.5) |
| another bird within the margin | 244 | 32.0% (25.7 to 38.6) |
| something in front | 296 | 19.3% (13.8 to 24.7) |
| cut off by the photo | 336 | 3.9% (2.0 to 5.9) |
| hidden (COD10K) | 145 | 20.7% (14.5 to 27.6) |
| among plants | 430 | 7.2% (4.8 to 9.7) |
| on water | 330 | 6.7% (4.2 to 9.6) |
| in flight | 200 | 2.0% (0.5 to 4.1) |
| spread wings, long legs | 556 | 8.1% (5.9 to 10.4) |
| dark | 23 | 4.3% (0.0 to 13.0) |
| COCONut | 556 | 20.0% (16.7 to 23.4) |
| Open Images | 1446 | 2.8% (2.0 to 3.8) |
| VOC | 201 | 12.9% (8.5 to 17.9) |
| OVIS | 84 | 42.9% (29.8 to 57.1) |
| EntitySeg and BIG | 18 | 44.4% (22.2 to 66.7) |

| warn below | missing birds found | share | good photos with a warning |
| --- | --- | --- | --- |
| 2% | 48 of 79 | 60.8% (48.9 to 72.6) | 0.9% (0.5 to 1.4) |
| 5% | 49 of 79 | 62.0% (50.0 to 74.0) | 1.0% (0.6 to 1.4) |
| 10% | 54 of 79 | 68.4% (58.1 to 78.5) | 1.2% (0.7 to 1.7) |
| 15% | 59 of 79 | 74.7% (64.6 to 84.3) | 1.9% (1.3 to 2.5) |
| 20% | 63 of 79 | 79.7% (70.1 to 88.6) | 4.4% (3.5 to 5.2) |
| 30% | 68 of 79 | 86.1% (78.2 to 93.2) | 21.6% (19.9 to 23.3) |

| pixels for one of the model's | photos | width of the edge, 10% to 90% |
| --- | --- | --- |
| 0 to 0.5 | 356 | 1.4 (1.2 to 2.0) |
| 0.5 to 1 | 577 | 2.1 (1.6 to 3.3) |
| 1 to 2 | 1052 | 3.0 (2.3 to 4.6) |
| 2 to 3 | 3 | 6.0 (5.7 to 6.8) |
| 3 to 99 | 7 | 12.5 (9.8 to 16.1) |

edge error, shrunk, 90 photos: v4 0.1023 (0.0922 to 0.1129)

| against the first | spoiled | over 10% missing | over 10% stray | a bird missing | hazy |
| --- | --- | --- | --- | --- | --- |
| v4.1 | -0.1 (-0.3 to +0.1) | -0.1 (-0.3 to +0.1) | +0.0 (-0.1 to +0.1) | +0.0 (+0.0 to +0.1) | +0.0 (-0.2 to +0.2) |
