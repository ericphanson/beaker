# Mark the joints of birds

Each picture shows one bird, with rulers from 0 to 100 at the top (x, from left to right) and at the left (y, from top to bottom). For each bird, write down where its joints are.

**Look at each picture with Read, several in one message, and judge only by looking.** Write no program, crop nothing, run no tool for images, and read nothing outside of your folder. Mark the bird in the middle of the picture, whose longer side takes up about five sixths of it, and ignore all others.

After every ten pictures, append one line of JSON for each of them to the file that you were told, in the order of the list, with this form and all 16 joints:

```json
{"photo":"0001","wings":"folded","bill":[8.5,21.8],"neck":[25.0,31.2],"tail_base":[72.5,63.5],"tail":[90.2,81.3],"left_leg":[51.5,57.2],"left_ankle":null,"left_foot":[41.0,59.3],"left_shoulder":null,"left_wrist":[38.8,29.5],"left_wing_tip":[76.3,62.3],"right_leg":[38.2,54.5],"right_ankle":null,"right_foot":[35.5,58.2],"right_shoulder":null,"right_wrist":null,"right_wing_tip":null}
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
| `left_shoulder`, `right_shoulder` | Only for spread wings: where the front edge of the wing meets the body. `null` for a folded wing |
| `left_wrist`, `right_wrist` | The bend in the front edge of the wing. In a spread wing it is about halfway between the shoulder and the tip. In a folded wing it is the foremost point of the wing, near the breast |
| `left_wing_tip`, `right_wing_tip` | The end of the longest wing feather. In a folded wing it lies over the rump or the tail |

- **Hidden joints are `null`**: outside of the picture, behind another part of the bird, a branch, grass or water, or so blurred that you would have to guess by more than about 5. If only a few feathers cover the point and you can tell where it is, mark it.
- Left and right are those of the bird, not of the picture. In a bird that faces us, its left wing is on the right side of the picture. In a bird that flies over us, with the head at the top of the picture, we see the belly, and its left wing is on the right side of the picture. If we see its back, its left wing is on the left.
- In a bird seen from the side with folded wings, usually only one wing can be seen, and the other one is `null`. But the tip of the other wing often shows next to the tail.
- If the picture shows no real bird, or only a part of one, write `{"photo":"0001","bad":"the reason in a few words"}` instead.

When you are done, check that the file has one line for each picture in your list. Answer only with the number of lines and anything that was unclear.
