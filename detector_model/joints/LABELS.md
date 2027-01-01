# Mark the joints of birds

Each picture shows one bird, with rulers from 0 to 100 at the top (x, from left to right) and at the left (y, from top to bottom). For each bird, write down where its joints are.

**Look at each picture with Read, several in one message, and judge only by looking.** Write no program, crop nothing, run no tool for images, and read nothing outside of your folder. Mark the bird in the middle of the picture, whose longer side takes up about five sixths of it, and ignore all others.

After every ten pictures, append one line of JSON for each of them to the file that you were told, in the order of the list. A bird with a spread wing gets all 16 joints, and one with folded wings only the 10 of the body and the legs:

```json
{"photo":"0001","wings":"spread","bill":[8.5,21.8],"neck":[25.0,31.2],"tail_base":[72.5,63.5],"tail":[90.2,81.3],"left_leg":[61.5,57.2],"left_ankle":null,"left_foot":[71.0,59.3],"right_leg":null,"right_ankle":null,"right_foot":null,"left_shoulder":[38.3,40.2],"left_wrist":[38.8,19.5],"left_wing_tip":[76.3,5.3],"right_shoulder":null,"right_wrist":[21.0,55.4],"right_wing_tip":[40.7,92.9]}
{"photo":"0002","wings":"folded","bill":[8.5,21.8],"neck":[25.0,31.2],"tail_base":[72.5,63.5],"tail":[90.2,81.3],"left_leg":[51.5,57.2],"left_ankle":[55.1,70.6],"left_foot":[48.0,89.3],"right_leg":[43.2,58.5],"right_ankle":null,"right_foot":[39.5,91.2]}
```

Positions are [x, y] on the rulers, with one decimal. Read them off carefully: compare the point with the nearest lines of the grid, which are 10 apart. An error of 1 or 2 is fine, and one of 4 is not. The most common error is to place all points of a bird a little too low or too far to the side. To avoid it, find for the tip of the bill, the tail and the tips of the wings on which side of the nearest vertical and of the nearest horizontal line they are, and how far away.

`wings` is `"spread"` if at least one wing is open, as in flight, when landing, or when stretching, and `"folded"` otherwise.

| Joint | Where it is |
|---|---|
| `bill` | The tip of the bill |
| `neck` | The middle of the neck where it leaves the body, so that the body ends and the neck begins. In birds without a visible neck, such as most songbirds, this is the middle between the throat and the nape, just below the head |
| `tail_base` | The middle of the tail where it leaves the body |
| `tail` | The end of the tail, in the middle between its two corners |
| `left_leg`, `right_leg` | Where the bare leg leaves the feathers |
| `left_ankle`, `right_ankle` | The bend in the middle of the leg, which points backward and looks like a knee. In many small birds the feathers begin there: then `leg` and `ankle` are the same place |
| `left_foot`, `right_foot` | The end of the leg, where the toes begin |
| `left_shoulder`, `right_shoulder` | Where the front edge of the wing meets the body |
| `left_wrist`, `right_wrist` | The bend in the front edge of the wing, about halfway between the shoulder and the tip |
| `left_wing_tip`, `right_wing_tip` | The end of the longest wing feather |

- **Hidden joints are `null`**: outside of the picture, behind another part of the bird, a branch, grass or water, or so blurred that you would have to guess by more than about 5. If only a few feathers cover the point and you can tell where it is, mark it.
- Left and right are those of the bird, not of the picture. In a bird that faces us, its left wing is on the right side of the picture. In a bird that flies over us, with the head at the top of the picture, we see the belly, and its left wing is on the right side of the picture. If we see its back, its left wing is on the left.
- Most of these birds are hard: a wing that is seen from its edge, a wing that covers the other one, a long tail that looks like a wing, or a leg in the shade of the body. First find out which part is which. A wing starts at the shoulder, just behind the neck, and the tail at the other end of the body.
- If the picture shows no real bird, or only a part of one, write `{"photo":"0001","bad":"the reason in a few words"}` instead.

When you are done, check that the file has one line for each picture in your list. Answer only with the number of lines and anything that was unclear.
