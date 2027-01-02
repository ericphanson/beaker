# Writing style

This guide applies to everything that people read: the README and other documentation, `--help`, messages, the desktop app, evaluation reports, and code comments.

Write the way an experienced developer explains their own tool to another developer: direct, specific, and in ordinary technical English. Good models are the [README of beaker 0.6](https://github.com/ericphanson/beaker/blob/beaker-v0.6.1/README.md) and the posts on [ericphanson.com](https://ericphanson.com), although they are a bit more casual than we need to be.

The most common problem is prose that has been compressed or "simplified" until it no longer sounds like English. Tools "know", "say" and "name" things, standard terms are replaced by homemade ones, and readers have to decode clipped sentences. If you wouldn't say a sentence out loud to a colleague, rewrite it. Changing single words is usually not enough. Work out what the reader needs from the paragraph, and write that down from scratch.

## Use standard terms

| Instead of | Write |
|---|---|
| `-o` names another place | use `-o` to write the output somewhere else |
| gives a Mac the numbers of other computers | makes the results on a Mac match other platforms |
| the program ends with 1 | exits with status 1 |
| what `--json` printed, lines | JSON Lines output, JSON records |
| the photos' folder has another name by then | the directory was renamed in the meantime |
| a share of the box | a fraction of the box size |
| 1 in 45 of the others are wrong | about 2% of the rest are wrong |
| beaker looks for the birds anew | beaker runs detection again |
| takes the birds in a line as they are | reuses the detections from the input |
| Whatever can take a second tells a `Watch` | long-running operations report their progress to a `Watch` |
| what people had not labelled | unlabeled photos |
| without a network | offline |
| the pixels of the upright photo | pixel coordinates, after applying the EXIF orientation |
| spoiled, thrown out, harm | what actually happens: "a wing is cut off", "not kept", "overwrites" |

Standard terms like these need no explanation: output directory, stdin and stdout, flag, option, default, overwrite, metadata, sidecar file, bounding box, crop, background removal, mask, confidence threshold, false positive, precision and recall, validation set, held-out test set, confidence interval, preprocessing, cache, CPU and GPU, thread, batch, release, dependency.

## Sentences

- Say what something does, and then why or when you would want it: "By default, beaker picks the fastest available device. Pass `--device cpu` if you need results that match other platforms."
- Connect your sentences with words like because, so, but, otherwise, or "in that case". A series of short statements that leaves the logic to the reader is harder to read than one normal sentence.
- The subject should be whoever acts: you, beaker, the detector, the command. Avoid chains of relative clauses ("the shot that the photographer who ...") and inversions ("In photos without a bird that had already fooled another program, beaker sees one in 1 of 5").
- Avoid aphorisms, clever contrasts ("a hint, not a judgment") and personification.
- Contractions, "you" and "note that" are fine. "We" is fine in evaluation reports and when you describe how beaker was developed. Don't use "I", jokes or emoji.
- Give percentages with a precision that fits the sample size. State the confidence interval once, in the table, instead of in every sentence.
- Use American spelling, such as color, behavior, optimize, labeled, judgment and gray. This also applies to option values and identifiers.
- Dashes, semicolons and parentheses are fine in moderation.

## Structure

- Start with an example. A command with a comment explains more than a paragraph about the command.
- Use tables for reference and prose for explanations. Choose headings that people would search for, such as Installation, Usage, Output files, Limitations and Development.
- Being concise means leaving things out, not squeezing them together. Remove details that users don't need, or move them to another page and link to it. Give the rest enough room to be clear.

## What belongs in `docs/`

A page in `docs/` describes what is true now, for one kind of reader: `guide/` is for people who use beaker, and `development/` for those who change it. Measurements and ideas that we rejected go to `evaluation/`, or to the directory of a model in `models/`. They are moved there and not shortened, because we want to keep them. If the reason for a decision matters to somebody who changes the code, give it in one or two sentences with a link to the report. Whenever you add something to a page, look for what can go.

## Help texts and messages

- Describe an option in one line, in the imperative or as a noun phrase, like other command-line tools do: "Output directory (default: next to each photo)", "Minimum confidence for birds".
- Use conventional names for values: `<PATH>`, `<DIR>`, `<N>`, `<COLOR>`, `<WIDTHxHEIGHT>`, `<FRACTION>`.
- An error message says what failed and what to do about it: "cannot write to photos/: permission denied; use -o to choose another output directory".

## Examples

Before:

> **Blur** runs from 0, sharp, to 100. It is measured on the middle of the head at full size, and depends little on contrast and noise. A soft edge shows less in a large head, so for a head of over 200 pixels, blur is given as if it had 200.

After:

> **Blur** goes from 0 (sharp) to 100 (very blurry). It is measured at full resolution on the center of the head, and is fairly insensitive to contrast and noise. Since the same blur is less noticeable on a large head, heads over 200 pixels are scored as if they were scaled down to 200 pixels.

Before:

> Beaker replaces only files that it made from the same photo and that nobody changed or made read-only since, which it knows by a mark inside them. Where another file is in the way, the result gets the next free name.

After:

> Beaker never overwrites your files. It will replace its own earlier output for the same photo, unless the file has been edited or made read-only since. If some other file already has the name, beaker picks a different one, such as `heron.jpg_cutout.png`.

Check every fact, like that file name, in the code or by running beaker. A nice sentence that is wrong is worse than an awkward one that is right.
