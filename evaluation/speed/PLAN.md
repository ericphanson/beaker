# How fast is beaker on a Mac?

Written before the final measurements. The question: how much time does the Mac's GPU save, and does
beaker still say the same?

## What is measured

Whole runs of the program, from start to exit, because that is what people wait for.

| Measure | Definition |
|---|---|
| Latency | Seconds for a run on one photo |
| Throughput | Seconds per photo in a run on 24 photos, and in one on 192. The GPU slows down as it warms up, after about 3 s of work, so the longer run says what a large folder takes |
| First run | Seconds for a run on one photo when beaker and Core ML have nothing in their caches |
| Processor time | Seconds per photo, summed over the cores |
| Memory | The most a run used |
| One prediction | Milliseconds for one image through one model, in a program that has the model open. It tells which model to work on |

The commands are `detect`, `identify`, `cutout`, `quality` and `cull`, with their default options.

## Photos

The 24 largest development photos of `models/detector/evaluation` (11 to 22 megapixels, from Wikimedia Commons
and Birdsnap). A run on 192 photos uses each of them eight times, under different names. All programs get
the same files. Time also depends on the size of the photos and the number of birds, so the seconds apply
to photos like these.

## How the comparison is kept fair

- The programs take turns, in a new random order in each round. What changes slowly, such as the
  temperature, then affects all of them.
- There is a pause before each run, so that it does not start with the heat of the one before.
- For each run the script notes what other programs used of the GPU and of the processor. A run with more
  than the limit is thrown away and repeated. The results say how many there were.
- The results are the median of the rounds, and the ratio to the first program with a 95% interval, from
  drawing whole rounds again.
- The same program is entered twice, under two names. The difference between the two is what this
  method cannot tell from nothing.
- The Mac is on mains power and not in low-power mode.

## Does it say the same?

Faster and different is a failure. Three checks, all on development data. The sealed photos stay sealed:
no rule changes here.

1. **Repeats.** `detect` on all 2,925 development photos, three times, two of them at the same time. The output must be
   the same to the last byte.
2. **Processor and GPU.** How far boxes, angles, confidences, names and masks are apart.
3. **Labels.** The scores of `models/detector/evaluation` and `models/cutout/evaluation` for both.

It fails if a score is worse by more than 0.2 percentage points, or if its 95% interval excludes zero on
the bad side.

## Chance or bias?

Added after the first results, and before the data for this part. The GPU failed check 3 by a little: a few
birds whose confidence is close to the limit of 0.5 fell on the other side of it. One run on each device
cannot tell whether the GPU is worse, or whether such birds fall to either side by chance.

- Each of the 2,925 development photos is saved again in 8 versions. Every colour value of every pixel is
  changed by -1, 0 or +1 at random, which nobody can see. JPEG files are saved with quality 100.
- Both devices look at every version, without and with close-ups. The scores are those of
  `models/detector/evaluation`, where each photo counts with its mean over the 8 versions. So a bird that falls to
  either side by chance does so for both devices.
- The processor would need hours for all. It looks only at the photos where the GPU's answer is unsettled in some
  version: a bird more or less, a confidence below 0.58, or a box that overlaps that of the first version by
  less than 0.9. For the other photos the GPU's answer counts for both. To check that, the processor also looks
  at 150 of the others, drawn at random, in 2 versions.
- Added after a first look: an answer is also unsettled if a box's overlap with a label is within 0.05 of the 0.5
  that counts as found. Without this, 1 of the 2,693 photos called settled scored differently on the two
  devices in the complete runs on the original photos.
- The original photos do not count here, because they raised the question.

The rule stays as it is: the GPU fails if a score is worse by more than 0.2 percentage points, or if the 95% interval of
the difference excludes zero on the bad side. For comparison, the results also say how far the scores of the
processor alone differ from one version to the next.
