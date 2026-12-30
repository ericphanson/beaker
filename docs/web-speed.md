# How fast the website is

The website should be quick to open and easy to use on a slow connection and an old phone. This page defines what we measure,
explains how, and has the results for each version. [web.md](web.md#fast-on-slow-connections) describes what made the website faster,
and what is left to do.

## What we measure

One visit has all the steps that can take a while. Somebody opens the website on a phone for the first time, looks at the
examples, comes back later, adds six photos, and makes a collage of them.

| | From | Until |
|---|---|---|
| **Open** | opening the address for the first time | the GUI is on the screen |
| First page | the same | the example photos on the first page are there |
| Later visit | opening the address again, when the browser has stored the website | the example photos are there |
| **First bird** | choosing six photos | beaker has found the first bird |
| **All names** | the same | all six photos have names and scores |
| Collage | opening the collages after that | the birds of all six photos are cut out |
| Standstill | | the longest time in the whole visit in which nothing on the screen changes |

All of these are in seconds. Open, First bird and All names matter most, because these are the waits that make people leave. First
bird and All names include most of the time for downloading the models. The script leaves the file dialog open for 5 seconds. Since
#105 the download begins when the dialog opens, so on 4G, about half of the detector is there before the photos are chosen.

There are also three sizes in MB:

- **MB to open** is what has been downloaded when the GUI is on the screen, compressed as it was sent.
- **MB in all** is what has been downloaded when the collage is complete: the program, ONNX Runtime and all four models.
- **Memory** is the most that the largest process of the browser needed during the visit.

## Results

These are medians of three visits, on 3 cores of a shared server with an AMD EPYC (Rome) processor. The sizes are medians of all six
visits.

| Version | What changed for the website |
|---|---|
| 0.7.0 | the first version. It asked before it downloaded the models. The script agrees within 3 seconds, which count for First bird |
| #102 | smaller fonts, better compression, and tiles that load earlier. The quality model had already become smaller. It still asked |
| #105 | the species model had become smaller, which saves about 70 seconds on the slow connection. The models are downloaded as soon as the file dialog is open, without a question, and every wait shows its progress |
| #108 | the smaller detector |
| 0.8.0 | a small program for the page, and a second one for its web workers |

### Slow connection (1.6 Mbit/s, 150 ms)

<!-- poor: written by speed.mjs -->
| Version | Open | First page | Later visit | First bird | All names | Collage | Standstill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.7.0, 2026-12-29 | 27 | 31 | 3.0 | 189 | 361 | 11 | 25 |
| #102: smaller program, 2026-12-29 | 16 | 18 | 1.8 | 180 | 338 | 11 | 8.7 |
| #105: models downloaded ahead, 2026-12-29 | 16 | 19 | 1.5 | 177 | 242 | 11 | 1.6 |
| #108: small detector, 2026-12-29 | 16 | 18 | 1.4 | 71 | 142 | 11 | 0.8 |
| 0.8.0, 2026-12-30 | 11 | 13 | 2.5 | 70 | 140 | 12 | 1.7 |
<!-- end -->

### 4G (9 Mbit/s, 60 ms)

<!-- 4g: written by speed.mjs -->
| Version | Open | First page | Later visit | First bird | All names | Collage | Standstill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.7.0, 2026-12-29 | 6.1 | 9.1 | 3.2 | 52 | 129 | 10 | 10 |
| #102: smaller program, 2026-12-29 | 3.6 | 5.1 | 1.3 | 54 | 131 | 11 | 10 |
| #105: models downloaded ahead, 2026-12-29 | 3.6 | 5.0 | 1.6 | 40 | 102 | 11 | 1.3 |
| #108: small detector, 2026-12-29 | 3.7 | 5.2 | 1.2 | 18 | 50 | 13 | 0.9 |
| 0.8.0, 2026-12-30 | 2.5 | 4.6 | 1.9 | 17 | 49 | 13 | 1.1 |
<!-- end -->

### Sizes

<!-- sizes: written by speed.mjs -->
| Version | MB to open | MB in all | Memory |
| --- | ---: | ---: | ---: |
| 0.7.0, 2026-12-29 | 5.0 | 75 | 1458 |
| #102: smaller program, 2026-12-29 | 3.0 | 66 | 1237 |
| #105: models downloaded ahead, 2026-12-29 | 3.0 | 51 | 1218 |
| #108: small detector, 2026-12-29 | 3.0 | 31 | 982 |
| 0.8.0, 2026-12-30 | 1.9 | 32 | 989 |
<!-- end -->

## How to measure

This needs Linux, with at least 3 cores that have nothing else to do.

```bash
just web-build
just web-speed 0.9.0    # what the tables call this version
```

It makes three visits on each of two simulated connections, which takes about 15 minutes. It adds the raw values of every run to
[speed.jsonl](../evaluation/web/speed.jsonl), writes the medians into the tables above, and prints how the values differ from those of
the version before.

- **When:** before every release, from a commit on `main`, and for a change that should make the website faster or could make it
  slower.
- **What counts:** SPREAD
- **Only compare values from the same kind of processor and the same browser.** If they change, the tables say so. Then measure the
  previous version again as well. The command always uses 3 cores. It also prints the milliseconds for a fixed calculation on the
  slowed-down processor ("Test loop"). If these change, the processor was busy or is a different one.
- **Older versions:** the [workflow Web](https://github.com/ericphanson/beaker/actions/workflows/web.yml) stores the websites that it
  has built for 90 days as the artifact `site`. `python3 scripts/pages.py models SITE` adds the models to one, and
  `node evaluation/web/speed.mjs NAME --site SITE` measures it.
- **Repeating:** if the values differ a lot, run the command again. The new runs are added to those before if the name and the commit
  are the same.
- **The build has a limit for the most important size.** It fails if the page's program is larger than 2 MB when compressed
  (`beaker-gui/web/pack.mjs`), because on a slow connection nearly all of the time to open is spent on this download.

[waits.mjs](../evaluation/web/waits.mjs) makes the visit, in Chromium at the size of a phone. It stops with an error if a step fails,
such as a model that doesn't start. `just web-waits` shows all steps of the visit. `just web-visit` measures the opening on more
connections and processors. Its steps are defined a little differently, so only compare its results with each other.

## What this doesn't show

- **Real phones and Safari.** The connection and the processor are simulated: the processor is 4 times slower than that of the
  computer, and there is no graphics chip. The values are good for comparing versions, but a real phone can be faster or slower.
- **Large photos.** The six photos are examples from the website, with 1.3 to 2 megapixels and at most 0.21 MB each. Photos from a
  camera take longer to read and to cut out.
- **How smoothly the GUI moves**, for example when somebody scrolls. `just web-visit` counts the frames per second.
