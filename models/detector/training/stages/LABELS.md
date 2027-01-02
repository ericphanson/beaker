# Mark sky, water and ground

People will put more birds into these photos: swimmers on the water, walkers on the ground and flyers in the air. For this we need to know which photos work, and where these places are.

Each picture shows one photo, with rulers from 0 to 100 at the top (x, from left to right) and at the left (y, from top to bottom).

**Look at each picture with Read, about ten in one message, and judge only by looking.** Write no program, crop nothing, run no tool for images, and read nothing outside of your folder.

## Is the photo a stage?

Imagine three more birds of a size that fits the photo, standing on its ground, swimming on its water, or flying in front of its sky. The photo's own birds stay where they are.

| `stage` | Meaning |
|---|---|
| `"good"` | Sky, water or ground fill a third of the photo or more in one piece, without things in between, so there is a clear place for all three birds. A photo that shows nothing but sky, only water or only a lawn is good, too, if there is room next to its own birds |
| `"limited"` | There is a place, but it is smaller than that, or there are branches, wires, people or things all over it, or it is so blurred that you can only just tell what it is |
| `"no"` | No place: branches and leaves, a feeder, a hand, a wall, the inside of a room, a background so blurred that nobody can tell what it is, or a bird that fills the photo |

How beautiful the photo is doesn't matter. Birds on a wire or on a single branch in front of the sky are good if there is enough sky for three flying birds. Sky behind a tree full of branches is limited at best.

## Regions

For `"good"` and `"limited"`, mark the regions as outlines. Everything outside of all outlines counts as "something else": trees, bushes, reeds, buildings, people, far hills, single large rocks.

| Region | What belongs to it |
|---|---|
| `sky` | Sky and clouds, also behind thin branches and wires |
| `water` | Water on which a bird can swim, with waves, foam and reflections |
| `ground` | Ground on which a bird can stand so that you would see its feet or at least its whole body: short grass, sand, mud, stones, roads, snow, ice, bare soil. Not reeds and high grass, in which a duck would disappear, and not a steep slope or a wall |
| `else` | Something else that covers a part of a region which you have marked before: a rock in the water, a boat, a bush on the lawn |
| `front` | The same, but it stands near the camera, so that a bird on the water or ground would be behind it: reeds at the lower edge, a branch in front of the lake |

Later outlines cover earlier ones. So first mark a lake as a whole, and then the rock in it. Leave out everything that is thinner than about 3 units, such as posts and wires, and the photo's own birds: mark what is behind them as if they weren't there. Edges of 3 to 10 points are enough. An error of 1 or 2 units is fine, and one of 4 is not. The far edge of water and ground is the most important one, so read it off carefully at the left side, in the middle and at the right side.

`horizon` is the height of the camera's eyes on the ruler: the line where the sea or a wide plain meets the sky. If hills, trees or houses hide it, guess: it is a little above the far shore of a lake, and far things of the height of a person end there. If the camera looks down and the water or the ground fills the photo up to the top, the horizon is above the photo, and the number is negative, such as -20. If the photo shows no water and no ground, write `null`.

## The file

After every ten pictures, append one line of JSON for each of them to the file that you were told, in the order of the list:

```json
{"photo":"0001","stage":"good","horizon":31,"regions":[["sky",[[0,0],[100,0],[100,28],[0,27]]],["water",[[0,36],[55,35],[100,38],[100,100],[0,100]]],["else",[[70,52],[82,50],[84,58],[69,59]]]]}
{"photo":"0002","stage":"no"}
```

When you are done, check that the file has one line for each picture in your list. Answer only with the number of lines and anything that was unclear.
