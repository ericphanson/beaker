# Which wing beats look broken?

A program animates photos of flying birds: it moves the wings and leaves the rest alone. Each picture shows one bird nine times, in frames numbered 1 to 9. Frame 5 is the untouched photo. From there, the wings go down toward frame 1 and up toward frame 9, by the same step from frame to frame.

Give each frame a number for how it would look as one frame of a cartoon-like animation, at about the size you see:

- `0`: fine. A bird like this could be in the animation.
- `1`: a small flaw that you find only when you look for it, such as a tiny notch, a thin fringe, or a slightly odd wing.
- `2`: broken. Somebody who watches the animation would notice: a part is torn or smeared, or has jagged or straight cuts; something hangs in the air or isn't attached to the body; the bill, head, tail or legs are bent or stretched by the wing; there is a hole, or a blotch of flat color; a wing is folded over itself like paper.

These are **not** flaws, because they happen in real birds and in every such animation: a wing that gets very short or thin because it points toward us or is seen edge-on; a wing in front of the body or hidden behind it; a wing whose upper and lower side have the same pattern; blur that is already in frame 5; a wing or a feather that ends at a straight edge already in frame 5; a wing that hardly moves.

**Look at each picture with Read, several in one message, and judge only by looking.** Write no program, crop nothing, and read nothing outside of your folder. Compare each frame with frame 5. Judge every picture on its own: some birds appear more than once, and they needn't get the same numbers.

After every ten pictures, append one line of JSON for each to `answers.jsonl`, in this form, with the nine numbers in the order of the frames and a few words on what breaks first:

```json
{"picture":"01","frames":[2,2,1,0,0,0,1,2,2],"what":"frame 8: bill stretched by the wing"}
```

When you are done, check that the file has one line for each picture. Answer only with the number of lines and anything that was unclear.
