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

The 24 largest development photos of `evaluation/detector` (11 to 22 megapixels, from Wikimedia Commons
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
3. **Labels.** The scores of `evaluation/detector` and `evaluation/cutout` for both.

It fails if a score is worse by more than 0.2 percentage points, or if its 95% interval excludes zero on
the bad side.
