# Recordings of bird voices

Scripts that find out which recordings of birds may be redistributed, and that cut a short clip from a few of them. They were written to decide whether beaker can play the voice of a species. Nothing here is part of beaker yet.

```bash
# Lists of recordings with their licenses. No sound is downloaded.
songs_data/collect.py inaturalist xeno-canto gbif commons wabad --folder DIR

# How many species have a recording, by source, license, continent and how often the species is observed
songs_data/count.py --folder DIR --species species.parquet

# Clips of 5 to 12 seconds for the species in trial.csv, and a page to listen to them
songs_data/trial.py find measure cut page --folder DIR
```

`species.parquet` is written by `species_model/table.py`. `trial.py measure` needs `perch_v2_fp32.onnx` and `perch_v2_labels.txt` from [Perch-v2-Models](https://huggingface.co/tphakala/Perch-v2-Models) in `DIR/models`.

`collect.py` sends at most one request per second to each service and keeps every answer in `DIR/cache`, so a second run sends nothing. The user agent contains no address. Wikimedia therefore allows only a few files at a time, and `trial.py find` stops asking it after the first refusal. Run it again later to get the rest.

## Licenses

We count a recording as open if it is in the public domain or licensed under CC0 or CC BY. The license must be that of the sound. GBIF also has a license for each dataset and each observation, which often differs:

- The dataset of the Borror Laboratory of Bioacoustics is CC0, but its recordings are marked "Copyright Borror Lab of Bioacoustics".
- The dataset of the Animal Sound Archive in Berlin is CC BY, but its recordings are CC BY-NC-SA or CC BY-SA.

## How a clip is chosen

`measure` looks at the first 90 seconds of each recording, in windows of 5 seconds:

- [Perch 2](https://arxiv.org/abs/2508.04665) by Google (Apache 2.0) estimates which species is heard, and whether people speak. It knows all but a few of beaker's species.
- The contrast is the difference between the loudest 5% and the quietest 20% of the recording in each frequency, averaged over the tenth of the frequencies where it is largest.

`cut` takes the best 10 seconds of the best recording, and moves both ends to the quietest moment nearby. A clip gets a high-pass filter, a fade at both ends and a loudness of -23 LUFS, with peaks limited to -1.5 dB. We don't remove noise.
