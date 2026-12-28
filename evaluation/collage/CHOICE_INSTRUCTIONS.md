# Is a part of the bird missing?

Somebody makes a collage of their bird photos: about a dozen birds, cut out and arranged on a plain background, as a picture for the
wall or to send to a friend. **Is a part of the bird visibly missing in the cutout, so that it would bother you in a collage?**

Each numbered pair shows a cutout on a gray-green background, and next to it the part of the photo around the bird, with a yellow box
around it. Judge the cutout. The photo only helps you to see what is missing, and why. If the bird reaches the edge of the picture on
the right, that is the edge of the photo.

| Answer | When |
|---|---|
| `yes` | You see it at first glance, and it would bother you: the head, the tail, a wing or a piece of the body is missing, or a gap goes through the bird |
| `a little` | A small part is missing, such as the end of the tail or of a wing, or there is a narrow gap. You see it if you look at the bird, but could live with it |
| `no` | The bird is complete, or what is missing does not show in a collage: feet in the grass or under water, the lower side of a swimming bird, a leg that is tucked in, or a few feathers at the edge |

For `yes` and `a little`, also give the main reason:

| Reason | When |
|---|---|
| `hidden` | Something in front of the bird, such as a branch, leaves, grass, a feeder or another bird, hides the part in the photo |
| `cut off` | The part is beyond the edge of the photo |
| `bad cutout` | The part can be seen in the photo, but is missing in the cutout |

Only judge whether something is missing. It does not matter whether the bird is sharp, large or beautiful, whether you see it from
behind, or whether a bit of the background, a twig or a perch sticks to it. If the cutout shows no bird at all, answer `yes` and
`bad cutout`.

The six birds in `examples.png` show where the lines are:

- **Example A:** `no`. It is swimming, and nobody misses what is under water.
- **Example B:** `a little`, `cut off`. The end of the tail is beyond the edge of the photo.
- **Example C:** `a little`, `hidden`. A twig in front of the bird leaves a narrow gap above the feet.
- **Example D:** `yes`, `hidden`. A branch divides the bird, and the pieces are apart.
- **Example E:** `yes`, `cut off`. The rear of the bird is beyond the edge of the photo.
- **Example F:** `yes`, `bad cutout`. The middle of the bird can be seen in the photo, but not in the cutout.

## How to work

Open the sheets `sheet-01.png`, `sheet-02.png` and so on, one at a time and in this order, at their full size, and look at every
bird. Judge each one by itself. Some birds come up twice; do not look up your earlier answer. Other birds are from the same photo or
show the same bird again. There is no right number of birds with a missing part. Do not open any other files, do not measure the
pictures with a program, and do not discuss them with anybody.

Write one line per number to a CSV file with the columns `number,missing,reason`, and leave the reason empty for `no`:

```csv
number,missing,reason
1,no,
2,yes,hidden
3,a little,cut off
```
