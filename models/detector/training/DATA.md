# Photos for the second small detector

The first small detector finds nearly as many birds as the present one, but takes many more other things for birds. The new photos are chosen against this. In all, the table has 410,237 photos: 148,420 of the first attempt and 261,817 new ones. A last check found 40 that are too close to validation or test photos (`without.txt`), so the training used 410,197.

| Source | Photos (first + new) | Birds, as said by | License | Share |
| --- | ---: | --- | --- | ---: |
| Open Images V7, with boxes | 5,707 + 9,127 | boxes by people | CC BY 2.0 | 13% |
| COCO 2017, birds | 906 + 2,327 | boxes by people | of each photo, from CC BY to CC BY-NC-ND | 3% |
| CUB-200 and iNaturalist 2017 | 56,972 | boxes by people | research, CC BY-NC | 16% |
| iNaturalist, flocks | 17,453 | teachers | CC BY-NC, CC BY, CC0 | 13% |
| iNaturalist, one species in turn | 53,312 | teachers | CC BY-NC, CC BY, CC0 | 14% |
| Open Images V7, people saw a bird | 18,108 | teachers | CC BY 2.0 | 9% |
| Camera traps, 17 datasets of LILA BC | 10,194 | teachers, if people saw a bird | CDLA-Permissive; Idaho's 639 may be used but not sold | 3.5% |
| Open Images V7, people saw no bird | 27,069 + 17,540 | none | CC BY 2.0 | 8.5% |
| Open Images V7, other animals, statues, toys, kites | 26,073 | none labeled, unclear ones ignored | CC BY 2.0 | 6% |
| COCO 2017, without birds | 19,997 + 17,949 | none | as above | 5% |
| iNaturalist, mammals, insects, plants, fungi, sea animals | 20,316 + 107,187 | none | CC BY-NC, CC BY, CC0 | 9% |

- **Hard photos.** Sources ending in `-hard` have the photos in which the first small detector misses a labeled bird at a score of 0.5, or has a box with 0.2 or more on no bird. They get 40% of the training and the others keep it from forgetting. `assemble.py` has the share of each source.
- **Kept apart.** We left out all photographers of the photos in `models/detector/evaluation` and of the pool of the collages (23,132 photos, some of which the first attempt trained on), and 4,381 copies, found with small gray pictures of the photos. We overlooked two evaluations of other models: 451 of the 1,525 test photos for poses are by photographers who also took training photos, and 10 validation photos for cutouts are training photos. COCO names no photographers, so for COCO only the photos themselves are kept apart. For the iNaturalist sets of 2026 we only used the numbers of photos and photographers.
- **Not used.** Objects365 is over 300 GB, names no photographers, and D-FINE has already learned from it.
- **Labels.** `teach.py` runs both teachers, the quarters and the first small detector at 84 to 88 photos per second on one GPU. The column `soft` has every box to which a teacher gave 0.05 or more, with the mean score of both, also for the photos of the first attempt.

## Errors in the labels

We looked at 140 photos of the new sources. Of about 170 labeled birds, 1 was not a bird (a squid) and 4 were drawings or ornaments. The systematic errors were:

- A bird that people saw had no label because the teachers were unsure. In photos from nature, the best box now counts from 0.5 on (31 of 32 such boxes that we looked at were right). In Open Images a third of them are drawings, so there it does not. We left out 9,361 photos without any label for their bird.
- Fish, butterflies and other animals were ignored instead of being counted as no birds. If people drew a box and named something else, the teachers' box is now dropped, and camera-trap photos of other animals count as photos without birds.
- iNaturalist photos without a name were birds as often as not. They are left out.

## Second validation set

It has 1,947 photos, and none of their photographers is in the training photos of either detector: 936 everyday photos with boxes by people, 479 of birds in nature, and 532 photos of other things, nearly all of which a third detector (Faster R-CNN) took for birds. Nine birds turned out to be in them. We looked at all 1,626 boxes on which people and detectors disagreed, without knowing whose they were (`val2.py`). It is for choices, not for the final test. With a threshold of 0.35:

| Detector | Birds found, everyday | Birds found, nature | Wrong boxes per photo, everyday | Wrong boxes per photo, other things |
| --- | ---: | ---: | ---: | ---: |
| present, whole photo | 95.5% | 98.2% | 0.07 | 0.20 |
| D-FINE-X | 96.1% | 99.6% | 0.14 | 0.42 |
| first small detector | 96.8% | 99.1% | 0.37 | 1.18 |
