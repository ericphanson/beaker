# Would you keep this bird?

Somebody makes a collage of their bird photos: about two dozen birds, cut out and arranged on a plain background, as a picture
for the wall or to send to a friend. **Would you keep this bird in it?**

Each numbered pair shows the bird as it would look in the collage, at that size, and the photo it comes from, with a yellow box
around the bird. A bird that is smaller than the others here would also be smaller in the collage. Judge the cutout. The photo
only helps you to see what is missing.

| Verdict | When |
|---|---|
| `keep` | You would be happy to have it in the collage. It does not have to be perfect: a missing toe, a bit of a twig, a soft edge or an odd pose is fine, and so is a bird seen from behind |
| `unsure` | You see a flaw, and could decide either way |
| `leave out` | It would spoil the collage, and you would rather have one bird fewer |

For `unsure` and `leave out`, also give the main reason:

| Reason | When |
|---|---|
| `cut off` | The edge of the photo cuts off a part of the bird, so that the cutout ends in a straight line |
| `hidden` | Something in front of the bird, such as a branch, leaves, grass, water or another bird, hides so much that the bird is incomplete, in pieces or without its head |
| `blurred` | The bird itself is out of focus, blurred by motion, or so noisy that it looks bad at this size |
| `too small` | The bird has so few pixels, or would be so small, that one cannot see much of it |
| `bad cutout` | The photo shows the whole bird, but the cutout lacks a part of it, or includes background, a perch or another animal |
| `no bird` | It is something else, such as a statue, a toy, a feather, another animal or a dead bird |

If several reasons apply, take the one that bothers you most.

The three birds in `examples.png` show where the lines are:

- **Example A:** `keep`. Its feet are under water, and it is not quite complete at the tail, but that hardly shows.
- **Example B:** `unsure`, `hidden`. The bird is sharp and beautiful, but a branch separates the tail from the rest.
- **Example C:** `leave out`, `cut off`. The rear of the bird is beyond the edge of the photo, and the cutout ends in a long straight line.

## How to work

Open the sheets `sheet-01.png`, `sheet-02.png` and so on, one at a time and in this order, at their full size of 1800 by 1992 pixels,
and look at every bird. Judge each one by itself. Some birds come up twice; do not look up your earlier answer. There is no
right number of birds to keep or to leave out. Do not open any other files, do not measure the pictures with a program, and do
not discuss them with anybody.

Write one line per number to a CSV file with the columns `number,verdict,reason`, and leave the reason empty for `keep`:

```csv
number,verdict,reason
1,keep,
2,leave out,cut off
```
