# How fast the website is

The website should be quick to open and easy to use on a slow connection and an old phone. This page defines what we measure,
explains how, and has the results for each version and [what is left to gain](#what-is-left-to-gain).
[web.md](web.md#fast-on-slow-connections) describes what made the website faster.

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
#105 the download begins when the dialog opens. On 4G, this is about 5 MB before the photos are chosen: almost half of ONNX Runtime
and the present detector.

There are also three sizes in MB:

- **MB to open** is what has been downloaded when the GUI is on the screen, compressed as it was sent.
- **MB in all** is what has been downloaded when the collage is complete: the program, what runs the models, and all four models.
- **Memory** is the most that the largest process of the browser needed during the visit.

## Results

These are medians of three visits, on 3 cores of a shared server with an AMD EPYC (Rome) processor.

The rows up to 0.8.0 cannot be compared with later ones until they are measured again. The script that imitates a slow processor
did not slow all versions equally then: with 2 busy threads on the 3 cores they ran 3.8 times slower, but with 6 only 2.3 times. Now
it is 4 to 4.6 times with any number (`evaluation/web/slow.py`).

| Version | What changed for the website |
|---|---|
| 0.7.0 | the first version. It asked before it downloaded the models. The script agrees within 3 seconds, which count for First bird |
| #102 | smaller fonts, better compression, and tiles that load earlier. The quality model had already become smaller. It still asked |
| #105 | the species model had become smaller, which saves about 70 seconds on the slow connection. The models are downloaded as soon as the file dialog is open, without a question, and every wait shows its progress |
| #108 | the smaller detector |
| 0.8.0 | a small program for the page, and a second one for its web workers. While the second one is still being downloaded, an example photo takes 2 seconds instead of 0.7 to become sharp, which is the standstill of 1.6 seconds |

### Slow connection (1.6 Mbit/s, 150 ms)

<!-- poor: written by speed.mjs -->
| Version | Open | First page | Later visit | First bird | All names | Collage | Standstill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.7.0, 2026-12-29 | 29 | 31 | 3.4 | 193 | 364 | 10 | 25 |
| #102: smaller program, 2026-12-29 | 17 | 18 | 1.5 | 184 | 342 | 11 | 8.7 |
| #105: smaller species model, 2026-12-29 | 17 | 18 | 1.8 | 179 | 243 | 12 | 1.6 |
| #108: smaller detector, 2026-12-29 | 17 | 18 | 2.0 | 72 | 142 | 11 | 0.9 |
| 0.8.0, 2026-12-30 | 11 | 13 | 2.0 | 72 | 142 | 11 | 1.6 |
<!-- end -->

### 4G (9 Mbit/s, 60 ms)

<!-- 4g: written by speed.mjs -->
| Version | Open | First page | Later visit | First bird | All names | Collage | Standstill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.7.0, 2026-12-29 | 8.0 | 9.0 | 2.7 | 49 | 127 | 10 | 10 |
| #102: smaller program, 2026-12-29 | 4.3 | 5.0 | 2.0 | 51 | 124 | 10 | 9.9 |
| #105: smaller species model, 2026-12-29 | 4.4 | 5.0 | 1.5 | 41 | 100 | 10 | 1.3 |
| #108: smaller detector, 2026-12-29 | 4.4 | 5.1 | 1.6 | 17 | 48 | 12 | 0.8 |
| 0.8.0, 2026-12-30 | 3.8 | 4.9 | 1.6 | 16 | 50 | 14 | 1.1 |
<!-- end -->

### Sizes (on the slow connection)

<!-- sizes: written by speed.mjs -->
| Version | MB to open | MB in all | Memory |
| --- | ---: | ---: | ---: |
| 0.7.0, 2026-12-29 | 5.0 | 75 | 1498 |
| #102: smaller program, 2026-12-29 | 3.0 | 66 | 1227 |
| #105: smaller species model, 2026-12-29 | 3.0 | 51 | 1203 |
| #108: smaller detector, 2026-12-29 | 3.0 | 31 | 993 |
| 0.8.0, 2026-12-30 | 2.0 | 32 | 998 |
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
- **What counts:** if Open, First bird or All names gets worse by more than repeated visits differ, find out why before the release. In
  the 30 visits above, those of the same version differed by at most 8% for Open. For First bird and All names, they differed by at
  most 2% on the slow connection, where the download decides, and by 17% and 9% on 4G. Later visit varied by up to 0.6 s, Standstill
  by 1.1 s and Collage by 2.9 s, so small changes of these mean nothing. Memory varied by about 10%, and MB in all not at all.
- **Only compare values from the same kind of processor and the same browser.** If they change, the tables say so. Then measure the
  previous version again as well. The command always uses 3 cores. It also prints the milliseconds for a fixed calculation on the
  slowed-down processor ("Test loop"). If these change, the processor was busy or is a different one.
- **Older versions:** the [workflow Web](https://github.com/ericphanson/beaker/actions/workflows/web.yml) stores the websites that it
  has built for 90 days as the artifact `site`. `python3 scripts/pages.py models SITE` adds the models to one, and
  `node evaluation/web/speed.mjs NAME --site SITE` measures it. Websites from before 0.9 don't say from which commit they were built,
  so they also need `--commit COMMIT`. Those of pull requests name GitHub's temporary merge commit.
- **Repeating:** if the values differ a lot, run the command again. The new runs are added to those before if the name and the commit
  are the same.
- **The build has a limit for the most important size.** It fails if the page's program is larger than 1.65 MB when compressed
  (`beaker-gui/web/pack.mjs`), because on a slow connection nearly all of the time to open is spent on this download.

[waits.mjs](../evaluation/web/waits.mjs) makes the visit, in Chromium at the size of a phone. It stops with an error if a step fails,
such as a model that doesn't start. `just web-waits` shows all steps of the visit. `just web-visit` measures the opening on more
connections and processors. Its steps are defined a little differently, so only compare its results with each other.

## On your own phone or computer

The website itself can show how fast it is on a real device. Open its [settings](https://ericphanson.github.io/beaker/#species!settings)
and scroll to "Speed on this device":

- **Where the models run** switches between the graphics chip, where ONNX Runtime runs the models, and the CPU, where
  [our own engine](../beaker-engine/README.md) does. If a browser has no WebGPU, both are the CPU.
- **Analyze the example photos here** runs all models on the 25 examples, instead of showing the results that come with the website.
  Afterwards it says how long that took and where the models ran. "Analyze again" does it without the download.
- **Start like a first visit** deletes the models, the website's files, all results and all added photos from the browser, and loads the
  page again. Nothing comes from a cache then, so everything is downloaded as by a new visitor. The settings stay.

The live website and all previews of pull requests share these settings and the stored models, so a preview starts with the choices
that were made on the live website. Start each of them like a first visit to compare them.

## What is left to gain

Most of what makes a visitor wait today is the download. A new visitor needs 1.6 MB for the page, 1.5 MB for the workers, and 17.2 MB
for all four models, and on the slow connection each MB takes 5 seconds. The program can hardly get smaller, because most of it is the
GUI itself. The models can only get much smaller if we train new ones. There are still ways to make people wait less. The gains are
estimates:

| Change | Gain | Cost |
|---|---|---|
| Show the first page as plain HTML, with the example photos, while the program is downloaded | the photos appear after about 3 instead of 13 s on the slow connection | the first page has to be written twice, and its buttons only work once the program is there |
| Download the detector as soon as the examples are shown, on every connection | up to 30 s less until the first bird on the slow connection | 5.7 MB of data for people who only look at the examples. On fast connections, we already do it |
| Cut out the birds after the names, before somebody opens the collages | most of the time in the column Collage | 1.4 MB, and work for the processor that may be in vain |
| Faster programs for graphics chips | unknown | real devices are needed to measure it, and we have none that a script can use |
| Compress the models for graphics chips with Zstandard | 1.7 MB | a second copy of each file on the server |
| Later visits: show the stored version at once | one round trip | a new version appears one visit later |
| Leave out code of egui that beaker never uses | 0.1 MB | a crash if egui needs it after an update |

These are off the list:

- **Arithmetic with 8 bits** was slower on ARM and changed some results.
- **RTen**, another engine written in Rust, took 33 to 108% longer than ONNX Runtime.
- **Brotli** would make the program 8% smaller, but only some browsers can unpack it in a script.

## What this doesn't show

- **Real phones and Safari.** The connection and the processor are simulated: the processor is 4 times slower than that of the
  computer, and there is no graphics chip. The values are good for comparing versions, but a real phone can be faster or slower:
  [try it](#on-your-own-phone-or-computer).
- **Large photos.** The six photos are examples from the website, with 1.3 to 2 megapixels and at most 0.21 MB each. Photos from a
  camera take longer to read and to cut out.
- **How smoothly the GUI moves**, for example when somebody scrolls. `just web-visit` counts the frames per second.
