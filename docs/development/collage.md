# Collages

The crate `beaker-collage` arranges and draws birds. It has no models and opens no files, so it also runs in a browser. `beaker::collage` re-exports it and adds `cut_out`, which makes its birds from photos. The documentation of the crate (`cargo doc -p beaker-collage --open`) explains the units and how to write a layout.

| Module | Task |
|---|---|
| `bird`, `place`, `geometry`, `distance` | A bird with its outline as a distance field, where it is on the canvas, and the gap between two birds |
| `flaw` | Which birds are left out, and why |
| `reason`, `why` | [Why a bird is there](#reasons), so large and turned like that |
| `aim`, `seats` | Mirroring and turning a bird so that it looks somewhere, and who goes where (Hungarian algorithm), with birds of the same color apart |
| `packing` | Growing birds on a grid of cells until there is no more room: on the canvas, in a shape, or on a tile without edges |
| `layouts` | One module for each layout. `spread` finds the first places in a shape, and `crowd` knows what is hidden behind others |
| `draw`, `setting`, `text`, `ground` | Stickers with borders and shadows, what else is drawn (paper, wires, mat, captions), the outlines of letters, and background colors |
| `title`, `typeface` | A title above or below the birds: its lines and its size in a picture, and the fonts that come with beaker |
| `backdrop` | Pictures behind the birds. `Scenery` lists those that come with beaker |
| `decor` | Plants and other things around the birds. `Decoration` lists those that come with beaker |
| `bough` | Where birds can sit on a plant, for the layout `branch` |
| `dial` | The table of settings that only some designs have, such as the number of rings. The knobs in the GUI and `--adjust` both follow from it |
| `pattern` | Patterns that repeat a few birds. One module for each: `rosette`, `kaleidoscope` (flower and tiles), `fit` (also Escher), `mosaic`, `border` |
| `print` | Prints of a finished picture: `scene` (its input), `color` and `press` (choosing and mixing inks), and one module for each technique |
| `svg` | A collage as vector graphics, in which each bird is an object |
| `credit`, `page` | Where the parts of a picture come from, and a page that shows them, as PDF or picture |
| `motion` | Birds that turn toward a point while it moves, and glide to a new arrangement |

`Design` is a layout or a pattern, and `Design::of` is the default for a number of birds. `arrange` leaves out bad birds, calls the layout, brings covered faces to the front, and shrinks the canvas until no bird is enlarged. Only if the longer side would be less than 2,000 pixels, birds are enlarged up to twice, because a collage of a few small birds would otherwise be a stamp. `Style::covered` estimates how large the birds of a layout will be, so that birds with few pixels are left out or get smaller beforehand. If a new layout often shrinks the canvas, check that number first.

Birds that the detector reports as flying have this in `About::pose`. They may be turned twice as far as others, `Plate` puts them above the line on which the others stand, and `Pairs` avoids putting them next to a bird that isn't flying.

## Reasons

`Arrangement::reasons` has the reasons for each bird of the input, the most important one first: why it has its place, why it is larger or smaller than others, and why it looks where it does, or why it is left out. A `Reason` (`reason.rs`) is the same type that [scenes](scenes.md) use. It is written down where the decision is made:

- `flaw.rs` has the words for birds that are left out, or that are only there because there are few others.
- Each layout returns the reasons for its own places in `Arranged::reasons`, such as the back row of `Class`. In `Arranged::looks`, it returns where each bird should look.
- `why.rs` compares the final places with that, so the reasons for the size and the direction are the same in all layouts. `Aiming::why` knows whether a bird looks where it should, what was changed for that, and what has prevented it.
- `Pattern::picture` returns the reasons for its choice of birds in `Drawn::reasons`.

What nobody would ask has no reason, and what only was chance has none either, for example where a bird is in `Packed`. Only what a person has chosen has `Source::Person`. The tests in `why.rs` compare the reasons of all layouts with their places. With `beaker collage --explain`, `scene::explain::on_birds` in `beaker-animation` writes the two most important reasons in the picture.

A program that moves, turns or replaces birds afterwards, for example with `Arrangement::look`, also has to change their reasons.

## Patterns and prints

- Flowers and tiles need the photo, not the cutout. `beaker::collage::from_photo` crops the photo around the head and scores the result, so that the caller can keep the best of many photos. `Pattern::picture` draws them on a plain color instead.
- A `Kaleidoscope` is the piece that they repeat. `Choices::piece` is one that a person has chosen. Its coordinates are fractions of the width of the photo, so it stays the same with another resolution, and also on a plain color (`About::part` is the part of the photo that a cutout shows). `Source::piece` returns the piece that would be drawn. `Kaleidoscope::area` and `density` tell which part of the photo a picture needs, and how many pixels of it, so a program only has to keep that part. A `Source` can have several `Layer`s, such as the whole photo with few pixels and a small part of it with many.
- A bird without a visible eye or bill can become a flower, too. `Head::guess` starts from the middle of its head or its body instead.
- `Fit::search` looks for the densest arrangement in which birds keep their distance (`Fit::space`). With density alone, legs and tails lie across neighbors, and the picture looks crowded, because no bird is visible as a whole. The search also prefers arrangements in which different birds alternate, because rows of the same bird look like stripes.
- A `Mosaic` only reads the large bird to decide which small one goes where. Nothing of its photo is in the picture, and no small bird is recolored, so the large one is as colorful as the others allow. `Tones` brings its colors into their range. Places are filled from the top to the bottom, so each bird is chosen by the part that can be seen: about 26 points of it are compared with the colors below them, in several directions. Where the large bird has a strong color, hue counts more than lightness, and the same bird may appear more often. Heads lie on the tails of the birds ahead of them. `Mosaic::of` prefers a large bird whose markings the others can show.
- The eye of the large bird is made of birds as well: a disc, a ring, and one light bird where the photo shows a reflection. `circle` measures how large the eye is in the photo, because the area from the detector is often larger. The eye is enlarged if one couldn't see its birds otherwise.
- With more birds, the large one stays where it is, and so do the places of the small ones. But one more bird also changes others, because each depends on those above it. In three tests with 40 and 41 birds, 56 to 91% of the picture stayed the same, and with 30 and 41 birds about a quarter.
- A print starts from a `Scene`. `Scene::of` draws an arrangement for it, with a narrow gap where birds overlap. The inks and the paper are chosen from the colors of the birds and of what was around them in the photo (`About::surroundings`, which `cut_out` fills in). `Lines` and `Spiral` can also be saved as SVG.

## Sizes

`Dial::Sizes` says how large birds are beside each other:

- **Equal:** all birds are about equally large. This is the default, except for `Branch`.
- **Natural:** an eagle is larger than a wren. Their true sizes differ by a factor of about eight, so we use the square root of the species' size (`Traits::size`), compared with the median of the birds in the picture. This is the default for `Branch` and for [scenes](scenes.md).
- **True:** the sizes differ as much as in nature. Neither the head nor the detail of the photo changes them, so a wren can be very small.

Birds without a name have the median size.

- **Few pixels:** a bird from a small part of a photo can be enlarged to twice its pixels for its size, and to four times with true sizes. If the picture then has less detail than its size in pixels allows, `Arrangement::fitted` makes it smaller.
- **The bird in the middle** of `Stare` is as many times larger than usual for its species as `Dial::Middle` says, so a wren in the middle can be smaller than an eagle beside it.
- **Which layouts have it:** those in which the sizes of the birds are free. In `Group` and `Class`, every face has to be visible, and large wings would hide the others. In a shape, the birds fill the space evenly, so almost nothing would change. In `Flock`, the size shows the distance.
- **On wires, no bird covers another:** if large birds reach over their neighbors or the next wire, all birds become smaller until they don't (`layouts/wires.rs`). In 480 collages of 121 birds that we hadn't used before, no bird was covered by more than 10%. Without this rule, one was in 7% of them.
- **Test:** we made 42 collages of birds that we hadn't used before, 6 for each layout, with equal and with natural sizes. An AI judge that didn't know which was which compared them. Natural sizes looked more natural in 39 of 42 pairs, and less natural in 1. The picture looked better in 27 pairs (71% of those with a difference, 95% interval 55 to 83%) and worse in 11. The ring and the wires lost 4 of 6 pairs each, because a few birds of very different sizes leave gaps in a ring, and a large bird in flight covered others on a wire (this was before the rule above). That is one reason why equal sizes are the default.

## SVG

`beaker collage photos/ -o collage.svg` saves a collage for drawing programs. `Arrangement::svg` draws the same arrangement as `Arrangement::picture_on`, and `svg::pattern` does this for the patterns that have `Drawn::layers` (rosette, border and fit). Everything else becomes one embedded picture (`svg::one_picture`), and the command prints a note about it.

- **A bird** is a group with the species as its `id`, as its label in Inkscape, and as the tooltip in browsers. It contains the shadow, the white edge as a path, and the cutout, all in pixel coordinates of the cutout. The `transform` of the group contains the place, the size, the turn and the mirroring. If a bird is shown several times, all copies refer to one cutout.
- **Cutouts** are embedded as PNG, because Illustrator can't read WebP. A JPEG with a mask would take about a third of the space, but not every program supports masks. They keep all the pixels that beaker has loaded for the collage, which is usually more than the canvas needs, so birds can be enlarged a bit. A larger `--size` gives them more pixels.
- **Shadows** and the soft halo around letters are small pictures instead of filters, for the same reason.
- **Letters** are paths, so the file looks the same without the font.
- **Rings:** in a rosette, each bird lies on the one before it, and the first one on the last. No order from back to front can do that, so a bird has a clip wherever one that was drawn before it has to cover it (`Around::order`).
- **Credits** for the background, the plants, the font and the photos are in the metadata (Dublin Core and Creative Commons). File names are left out.

## Backgrounds

`backgrounds/` has pictures that are in the public domain: paintings, drawings, Japanese prints and photographs of skies, water, woods, mountains, fields and towns. There are also photos of places that Eric P. Hanson took for beaker (CC0). `backgrounds.json` lists them with their sources, which `beaker pictures` prints, and `just backgrounds FOLDER` makes the WebP files from the scans in a folder, or downloads those that are missing. It converts the colors of a scan to sRGB. The files have 12 MB together. They are a part of the command and the desktop GUI, and the website downloads each one when somebody chooses it.

- **What makes a good one:** Birds are the subject, so a background needs large quiet areas and little contrast. Dark, white and colorful birds all have to stand out from it. We compared about 50 pictures behind the same birds. We left out most photographs of forests, reeds and waves, because they have as much fine detail as feathers, and pictures in the colors of the birds. Fourteen others came later, for habitats that had few pictures or none, such as forest, rock and snow, and town.
- **`Backdrop`** fills a canvas of any shape with a picture. Its `focus` is a point that stays visible. A program decodes the file, because the crate has no decoder for WebP. `Arrangement::picture_on` draws birds on the canvas, and `Backdrop::under` puts it behind a pattern. `Backdrop::fade` has no picture, only one color at the top that becomes another one at the bottom. It is drawn in the size of the canvas, and between two steps of a color, the pixels form a pattern of both, so nobody sees bands.
- **Birds on a picture** have a white border of 0.8% instead of 2.2% (`Finish::on_picture`). Without any border, dark birds merge with each other and with dark pictures. With the usual one, they look like stickers. Names have a soft halo, so that they can be read on light and dark parts of the picture.
- **`backdrop::suiting`** scores the pictures for some birds, for the order in the GUI and for `--background picture`, which takes one of the best (`backdrop::best`). It never takes one of the photos of places, because birds only look at home there if they have their true size, as in a scene.
  - A picture suits a bird if it shows the habitat of the bird's photo, or if birds from there look right in front of it (`suits` in `backgrounds.json`). If the habitat is unknown, the pose tells something about it, as for decorations.
  - The sky suits every bird half as well, so birds from many habitats get the sky. Birds in flight also add to pictures with a high sky.
  - The night counts half, because most birds are seen by day.
  - We tested this on 40 sets of birds that we had not used before. An AI judge that didn't know the rules compared the chosen picture with a random other one. The birds looked more at home in front of the chosen one in 28 of the 40 pairs (70%, 95% interval 55 to 82%), and 26 of the chosen ones looked better. In most of the others, the sky was behind water birds. So we let the habitats count more, and compared the two versions on 20 other sets for which they chose differently: the new one won 13 times, and looked better 17 times. One rule is newer than both tests: the grasses do not count as a high sky.
- **Prints** have no picture behind them, because the paper is a part of them. `flower`, `tiles` and `escher` have none because they fill the canvas (`Pattern::fills_canvas`).

## Where the parts come from

`Credit` says where a part of a picture comes from: title, author, year, license, the page of the museum, and what it is in the picture (`Role`). `Scenery`, `Decoration` and `Typeface` have a method `credit`. A program adds those of the photos, because only it knows them, and `credits` puts all of them in order, each part once. Everything that names the parts uses this list, such as `collage.credits[]` in the [JSON output](../guide/json.md#pictures). `Credit::by` and `Display` write it as one line: `Calm Sea, Gustave Courbet, 1866 · public domain`.

### The page beside a picture

`page::Piece` is a finished picture with its birds and with the plates and paintings that it was made from. `Piece::page` arranges them on A4 or US Letter paper, and the result can be saved as a PDF or as pictures. It's meant to be printed and to lie or hang beside the collage, so it looks like a label in a museum rather than a list.

- **Layout** (`page/layout.rs`): up to seven birds stand on the upper edge of the picture, and up to 45 stand around it. Below are the whole plates, not only the plants that were cut out of them. If that is too much for one page, the birds or the plates get pages of their own. The code tries many sizes and takes the best one that has room for all text.
- **Text** (`page/words.rs`): a fact that nobody knows is left out. The page never shows the name of a file, and no date or place of a photo, because people give such a page away. If all photos are from the same website, its address is written once, and below each bird is the number of its photo. If a license requires its address (CC BY), it's written out, because a printed link can't be clicked.
- **Birds** look the way they were cut out. They stand on their feet if the detector found them, so a tail can hang over the edge.
- **Plates:** `plates/` in `backgrounds/` and `decorations/` has a small copy of each whole plate or painting. `just backgrounds` and `just decorations` make them, too.
- **PDF** (`page/pdf.rs`): text can be selected, sources and licenses are links, and the file only contains the letters that it needs. The metadata has the title and nothing about the photos. `ROOM` is a part that a program can replace with a note. Beaker uses it to recognize its own files.

## Decorations

`decorations/` has 34 plants and other things that were cut out of old paintings, prints and photographs. `decorations.json` lists them with their sources, which `beaker pictures` prints, too, and `just decorations FOLDER` cuts them out of the scans in a folder, or downloads those that are missing. `build.rs` turns this list and the one of the backgrounds into Rust, so that the website's program needs no code to read them. No collage has decorations unless somebody asks for them.

| Name | From | Artist | Museum |
|---|---|---|---|
| `lilies` | Common American Swan, 1838 | Robert Havell after John James Audubon | [National Gallery of Art](https://www.nga.gov/artworks/32552) |
| `reeds` | Yellow-breasted Rail, 1836 | Robert Havell after John James Audubon | [National Gallery of Art](https://www.nga.gov/artworks/32470) |
| `marigold` | Marsh Marigold (Caltha palustris), 1924 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26116) |
| `iris` | Western Blue Flag (Iris missouriensis), 1933 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26083) |
| `grass` | The Large Piece of Turf, 1503 | Albrecht Dürer | [Albertina](https://sammlungenonline.albertina.at/objects/39098) |
| `phlox` | Prairie Titlark | Robert Havell, Jr. after John James Audubon | [National Gallery of Art](https://www.nga.gov/artworks/30599) |
| `mushrooms` | Untitled (Study of Mushrooms), 1880 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26503) |
| `campion` | Moss Campion (Silene acaulis), 1924 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26134) |
| `poppies` | Mexican Poppy (Eschscholtzia mexicana), 1927 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26125) |
| `thistle` | Thistle (Cirsium arizonica), 1938 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26392) |
| `cactus` | Lloyd's Strawberry Cactus (Echinocereus lloydii), 1925 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26108) |
| `fern` | Three fern fronds | Unknown artist | [Wellcome Collection](https://wellcomecollection.org/works/ccfgcanx) |
| `pine` | Ponderosa pine (Pinus ponderosa Douglas ex Lawson & P. Lawson): two trees in open landscape, about 1857 | Unknown artist | [Wellcome Collection](https://wellcomecollection.org/works/v9ynte87) |
| `shells` | Plate 50: A Partial Mantis Shrimp with Tower Snail Shells, about 1575 to the 1590s | Joris Hoefnagel | [National Gallery of Art](https://www.nga.gov/artworks/69870) |
| `log` | The Fallen Tree, 1804 | Robert Hills | [Yale Center for British Art](https://collections.britishart.yale.edu/catalog/tms:9738) |
| `stump` | Studies of the trunk, blossoms and fruit of a wild apple tree (Malus sylvestris), 1788 | Ludwig Pfleger | [The Metropolitan Museum of Art](https://www.metmuseum.org/art/collection/search/388418) |
| `rock` | Study of a rock, early 19th century | Unknown artist | [The Metropolitan Museum of Art](https://www.metmuseum.org/art/collection/search/343295) |
| `larch` | Western Larch (Larix occidentalis), 1923 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26546) |
| `jessamine` | Carolina Jessamine (Gelsemium sempervirens), 1926 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=25934) |
| `winterberry` | Winterberry (Ilex verticillata), 1920 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26577) |
| `willow` | Pussy Willow (Salix discolor), 1920 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26246) |
| `alder` | Hazel Alder (Alnus regosa), 1920 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26066) |
| `ardisia` | A plant (Ardisia solanacea): branch with flowers and fruit and separate flowers, fruit and seeds, 1685 | Hendrik van Rheede | [Wellcome Collection](https://wellcomecollection.org/works/ypy84zcw) |
| `nutmeg` | A plant (Myristica malabarica): branch with fruit, kernels, flowers and floral segments, 1683 | Hendrik van Rheede | [Wellcome Collection](https://wellcomecollection.org/works/hxhmzq2r) |
| `apple` | The same sheet as for the stump | Ludwig Pfleger | [The Metropolitan Museum of Art](https://www.metmuseum.org/art/collection/search/388418) |
| `fir` | A branch of Japanese fir (Abies firma), undated | S. Kawano | [Wellcome Collection](https://wellcomecollection.org/works/axjjvpqd) |
| `oak` | Japanese oak (Quercus mongolica), branch with acorns, undated | Unknown artist | [Wellcome Collection](https://wellcomecollection.org/works/sahz47zz) |
| `protium` | Protium serratum, branch with fruit, 1683 | Hendrik van Rheede | [Wellcome Collection](https://wellcomecollection.org/works/k8y9eb2v) |
| `mango` | Mango (Mangifera indica), branch with fruit, 1885 | Pierre Depannemaeker after Berthe Hoola van Nooten | [Wellcome Collection](https://wellcomecollection.org/works/pqrv2yhy) |
| `cacao` | Cacao (Theobroma cacao), branch with fruit and flowers, 1885 | Pierre Depannemaeker after Berthe Hoola van Nooten | [Wellcome Collection](https://wellcomecollection.org/works/y6watkqa) |
| `maple` | Untitled (Autumn Leaves), 1877 | Mary Vaux Walcott | [Smithsonian American Art Museum](https://americanart.si.edu/collections/search/artwork/?id=26507) |
| `kite` | Kite Flying, about 1766 | Suzuki Harunobu | [The Metropolitan Museum of Art](https://www.metmuseum.org/art/collection/search/54541) |
| `balloon` | Luchtballon van de heer Augustin, 1806 | Unknown artist | [Rijksmuseum](https://id.rijksmuseum.nl/200548587) |
| `moon` | Full Moon, 1864 | Lewis M. Rutherfurd | [National Gallery of Art](https://www.nga.gov/artworks/213437) |

The museums have released their scans under CC0 1.0 or marked them with the Public Domain Mark 1.0 (`license` in `decorations.json`). The same is true for the backgrounds.

- **A decoration is a `Bird`** without a head (`Decoration::cutout`), so everything that places, turns and draws birds also works for it. A program adds the cutouts after its birds and calls `decor::spot` and `Arrangement::add` for each. `Bird::is_decoration` tells them apart, because decorations are never counted, named or used to choose a color. They have no border and no shadow. We compared both with several strengths: a border fills the gaps between leaves, and a shadow blurs them.
- **`decor::spot`** finds a place where the decoration belongs and where there is room. Plants stand on the lower edge of the canvas, branches reach in from a side or from above, and what flies is in the sky. Behind birds, at least half of a plant is visible. In front of them, it can only cover the lowest fifth of a bird, and never a head or a bill. This hides feet that are missing because the bird stood in grass or water. Names, the paper of a heart and other decorations stay free, too. If there is no room, a decoration gets smaller, down to 42% of its usual size.
- **The sky:** the moon, the kite and the balloon are in the upper half, and above the place where the sky of the background ends (`Scenery::end_of_sky`). Somebody who names the moon gets it even where there is no sky, as high up as possible.
- **`decor::some`** chooses up to four decorations for `--decorations auto`: something low, something high, and so on, but only one thing in the sky. With more birds, there are fewer. The seed of the collage also changes them.
  - `decor::suiting` scores them by the habitats of the birds in their photos, or by their poses if the habitats are unknown, and by what the background shows, which counts more. What gets at most half of the best score is left out, so one of four birds is not enough to add a pine.
  - The moon is only on the night background or on a plain color. Nothing stands or lies on a background that is all sky or open sea, and no plants are below flying birds if nobody knows where they were. Shells and water lilies are never together. A cactus is never chosen, because the habitats don't tell deserts from meadows.
  - Decorations stay away if there is no room for them (`Spot::has_room`), except for one on the ground, in the water or on a branch.
  - We made these rules by looking at 72 collages in nine layouts, half of them with a background. Then we tested them on 32 collages of other birds and compared them with the first version, which had no horizons and did not leave out what suits only a few birds. An AI judge that didn't know the rules found decorations out of place in 2 of the 32 collages, and in 3 with the first version. The difference is too small to say which one is better. In both of the 2, shells lay on the open sea. Two rules are newer than this test: nothing lies on the open sea, and the kite is in the upper half even if the horizon is low.
- **What makes a good one:** It has a clear shape and few holes, and nothing from the rest of the picture is attached to it. Where the edge of the plate cuts off a branch, the decoration has a place at the edge of the canvas (`Site::Above`), and plants with a soft lower edge stand on it.
- **`Origin`** also has the habitats that a decoration suits, where it belongs (`Site`), how high it really is, and how it moves in a scene (`Motion`) around its `pivot`.
- **Patterns** and the seamless tile of `repeat` have no decorations. Prints do.

## On a branch

`Layout::Branch` (`layouts/branch.rs`) puts two to four birds on a bough, and leaves most of the picture to the plant and the sky. It was made after a film of small birds on a larch twig.

- **Plants with perches:** `bough` in `decorations.json` has the places where birds can sit as lines along the upper edge of the wood, and how the plant looks good on a canvas. Each line also has the mass of the heaviest bird that it holds. The heavier a bird is than that, the more rarely it sits there, but it can, because small differences in size don't disturb in a picture like this. The plants don't have their true sizes, either. An ostrich looks wrong on a twig, so with a bird of more than 700 g, the plant is usually one that stands on the ground. A stump has room for three birds, and is rarely chosen for more. None of this matters for a plant that somebody chooses.
- **There is no score for a good picture,** because the best ones would all look the same. The dice choose the plant, its side, its turn and the perches. The first arrangement is taken in which nothing is wrong: no bird touches another, leaves the canvas or stands on two boughs at once, and nobody sees the cut end of a bough. If nothing like that is found, the birds become smaller.
- **How many birds:** up to seven birds are all there. From more, the layout takes two to four, and the others are in `Arrangement::spare`. Those that somebody asks for with `--main` are always among them. Birds that were photographed on a branch are taken more often than birds in flight.
- **A second plant** is there in one of five pictures, and always with more than five birds. One of the two stands on the ground. It needs at least one bird, because without one it looks forgotten.
- **Feet:** the detector knows where they are (`layouts/foot.rs`). If it doesn't see them, the bird sits on the lowest point on the side of its belly, as on wires, so a tail that hangs down is no foot. Pieces of the perch in the photo that hang in the air are removed (`Bird::without_loose_pieces`).
- **What it looks like:** there are no borders and no shadows (`Finish::of`), because they make stickers of the birds. Birds sit upright and lean a little on a slope. Behind them is a painting with a calm sky (`backdrop::behind_boughs`), unless somebody chooses another background.
- **Programs draw the plants:** the layout only says where they are (`Setting::boughs`), and `Arrangement::plant` adds their cutouts behind the birds. So a program can load the picture of a plant when it needs it.
- **In an animation,** the plants bend in the [wind](scenes.md#wind), and each bird goes along with the twig at its feet ([`Scene::on_paper`](animation.md#a-collage-is-a-scene-on-paper)). A plant is as large as the whole collage, so the usual wind has only 0.6 of its strength in a scene. Then the outer leaves of the ardisia go 20 pixels to and fro on a canvas that is 960 pixels wide, and its trunk one or two. `--wind` of `beaker animate --layout branch` changes the strength. A GIF shows the wind in steps of 0.16 seconds, or it would have 22 MB instead of 10 MB for 12 seconds of this branch. The plants on the page Animation don't move yet.

## In a GUI

- Clones of a `Bird` share its picture, so they are cheap. Keep all birds in one list, send clones of the selected ones to `arrange` in a thread, and then replace each `Place::bird` by the position in your list, because `Motion` recognizes birds by it. Do the same with `left_out` and `flawed`. `reasons` has one entry for each bird that you sent.
- Draw `Setting::draw_below` once, then the birds as textures at the poses from `Motion::step`, then `Setting::draw_above`. Call `Motion::go` for a new arrangement. `Arrangement::scaled` converts an arrangement from the size on the screen to that of the exported picture, and enlarges birds for a print.
- A bird can have several places in `Repeat`, and in `Shape::Text` if there are few birds. `Layout::Flock` has four control points that a person can drag, `Layout::Stare` and `Shape::Bird` the index of a bird, or `None` for a suitable one, and `Shape::Text` any text. `text::missing` returns the letters that it cannot show.
- `arrange`, `Fit::search` and `print` can take a second or more, so call them in a thread or a worker. They report their progress and can be stopped.

## The collage maker of beaker's GUI

The page is one large picture of the user's birds. It is there as soon as Collages opens, and everything else changes it: designs, prints and formats are small live pictures of the same birds, `Shuffle` makes another arrangement, and `Undo` returns to the one before. The first design is a [scene](scenes.md#in-the-gui), and all others can [move](animation.md#collages-that-move-in-the-gui), except for patterns.

| File in `beaker-gui/src/` | Task |
|---|---|
| `collage.rs` | What a person can choose. A `Recipe` (design, paper, print, format, and the `Tuning` of each design) is kept between visits. A `Choice` adds what belongs to these birds: which are chosen, out, moved, turned, flipped, or enlarged. Both become a `Plan`, which the library can draw and which `Plan::command` writes as a command line. `Kind` lists the designs, their names, and the few `Knob`s that each one shows |
| `collage/cutouts.rs` | A cutout and what is known about the bird, as a file for the cache. `Cutout::round` is an oval piece of the photo, for birds that are not cut out yet |
| `collage/studio.rs` | Arranges and draws `Plan`s, natively in a thread and in browsers in a web worker (`web/studio.js`). A new order replaces the one before |
| `view/collages.rs` | The page: the picture, the gestures, the history, and one line of hints |
| `view/collages/decide.rs` | What beaker decides about a collage by itself, and when |
| `view/collages/cast.rs` | The birds that beaker chooses, which are left out and why, and which cutouts are missing |
| `view/collages/choose.rs` | Choosing birds beside the collage, and the other photos of the bird that is touched |
| `view/collages/piece.rs` | The photo that flowers and kaleidoscopes are cut from, on its way to the studio, and the picture on which a person drags the piece |
| `view/collages/backdrops.rs`, `fonts.rs` | The picture behind the birds and the fonts of titles, on their way to the studios |
| `view/collages/decorations.rs` | The tab with the decorations, and their files on their way to the studio |
| `view/collages/library.rs` | The few backgrounds or decorations in a tab, the page with all of them, and the sheet that says where one comes from |
| `view/collages/lettering.rs` | The title, and what can be chosen about its look |
| `view/collages/stage.rs` | Moves and paints the birds, as textures on meshes |
| `view/collages/film.rs` | The small pictures of designs and prints |
| `view/collages/table.rs`, `panels.rs` | The table of all settings, and how they are shown under the picture or beside it |
| `sheets/collage.rs` | Saving |

- **Two studios** run at a time: `live` for the large picture and for files, and `side` for the small ones, with fewer birds and small cutouts. In browsers they start one after the other, because WebKit refuses to import the program for two workers at once.
- **The settings** are one table (`view/collages/table.rs`). Each entry says in which tab a setting is, for which pieces it changes something, how it is shown, and whether it is rare. `panels.rs` draws this table on a phone and on a computer, so both have the same tabs with the same names in the same order: Birds, Place, Movement, Title and Paper. To add a setting, add an entry.
  - **A tab without settings isn't there.** A still collage has no "Movement", a pattern has no "Title", and a print is only offered while nothing moves, because it is a single picture (`Recipe::print_of`).
  - **Nobody has to scroll** up or down, on a laptop or on a phone, because a finger that scrolls would turn the knobs. So a phone shows the rare settings of a tab instead of the others after a touch on "More". A test checks all designs on three screens.
  - **On a phone,** "Design" is the first tab and open at first. A computer has the designs below the picture and "Still" to "Lively" above it, in view all the time.
  - **Another design** keeps the tab that is open. If it doesn't have this tab, the first one is shown until there is one with it again.
- **While a knob turns**, patterns and prints are rough, with half as many pixels from side to side. When it is let go, a sharp one follows. `Order::Show::stays` keeps the arrangement of an earlier picture when birds join it or their cutouts arrive.
- **Beaker decides once and early.** A person looks at the collage while photos are still being analyzed, so nothing that beaker has chosen by itself may change under their eyes. All of these decisions are made in `view/collages/decide.rs` and kept in `Decided`, a part of the `Choice`. What a person has chosen always comes first.

  | Decision | When | Based on |
  |---|---|---|
  | How many birds to expect, and with it the design, the order of the designs, and the number of places | with the first cutout | the birds that were found, and the series among the photos that are still to be analyzed |
  | The color of the paper, and the colors that are offered | with the first cutout | its bird |
  | The special birds of every design (`Kind::which`), for the large picture and the previews | with the fifth cutout, or the last one if there are fewer birds | the first five birds in the order of the photos, or the five with the best photos if all are analyzed already |

  - Nobody should have to wait long for the first picture. So after 4 seconds, three birds are enough. After 8 seconds, beaker chooses among those that are cut out by then, or among round pieces of the photos if there are none. Only in these cases does the speed of the device matter. Otherwise, the decision depends on the order of the photos, and not on which cutout was ready first.
  - Designs with a place for every bird only wait for the paper. All others need the special birds, or a few birds to begin with.
  - A new decision needs a reason: a person touches Shuffle, chooses other birds, or adds many photos, the special bird leaves the collage, or the design turns out to need more birds than there are. A better photo is no reason, but Shuffle then uses it. Undo also brings back the decisions.
- **Later birds land in places that are kept for them** (`Plan::places`). A pale silhouette is there until then. A new bird takes the free place that suits its shape and direction best (`Studio::seated`). First it is a round piece of its photo, which its cutout then replaces where it is. In the Silhouette design, the paper has the shape of a stand-in until its bird has come. Of a series, only the best bird comes, as soon as all photos of the series are analyzed.
- **Designs without such places,** such as Bird of birds, Field guide, and prints, take in the later birds once, when all are cut out. The new picture fades in slowly, and has the same large bird and the same paper. Ribbons, Puzzle and Rosette keep their few birds, and so does a branch. It only has places for later birds if there are seven or fewer in all, because then it shows all of them.
- **Once all photos are analyzed,** no bird moves if every place has a bird and no bird hides the face of another. Otherwise, the birds glide once (`New::Complete`, `Cast::complete`): only as far as they have to, so that no gap is left (`beaker_collage::arrange_near`), but to new places in layouts with rows or pairs. Birds keep their photos. Only if two of them turn out to be the same species, the second one leaves.
- **Nobody leaves early.** Birds are shown as round pieces before beaker knows whether they are whole, because most cutouts come after the analysis, and nobody should wait that long for the first picture. Some of them turn out to lack a part or to have no clear outline. Their round pieces stay where they are until all birds are cut out. Then `Cast::judge` decides about all seats at once, and the birds that are not whole leave together with the change above. So a collage changes at most once, and neither the speed nor the order of the cutouts matters. If no bird at all is whole, their cutouts are shown as they are, but not before that, because the next photo could have a whole one.
- **Someone who opens the collage again** sees the birds arranged together and not one by one. So if all photos are analyzed and the cutouts come from the cache one right after the other, beaker waits for the last one, for at most 4 seconds.
- **A person's changes come first.** A collage that somebody changes during the analysis has no places for birds that are still to come. New ones then wait until the person touches "Add". The sheet for saving holds the picture still, so the file is the picture on the screen.
- **Birds that a person puts in** are arranged at once. The model for cutouts has less than 3 MB, so it is downloaded without asking.
- **A background** is a file of its own on the website. It is downloaded when somebody chooses it, and the previews when the tab "Place" is opened. Until it has arrived, the birds are on its mean color. It stays when more birds join, and a place that is still free has the colors of the picture, a little lighter or darker (`draw_free`). If the download fails, the page says so and tries again every few seconds. The studio decodes it, keeps only as many pixels as the screen needs, and sends it once for each size of the canvas. The pictures that suit the birds come first (`backdrop::suiting`), and their order stays until beaker decides about the paper again. beaker never changes the background by itself.
- **Decorations** have numbers like birds (`Cast::decoration`), so a person moves, turns, enlarges, flips and removes them in the same way. They are not in the list of birds, though, and never have a seat. Their files come like those of the backgrounds, one for each decoration that somebody adds. To tell what a finger touches, the page uses the outline from the preview. The panel first shows those that suit the birds and the background (`decor::suiting`).
  - `Studio::decorate` adds them after the birds have their places, so no bird moves. It keeps their places as long as the birds stay (`Spots`). Only what is in the sky gets a new one if the background gets another horizon.
  - While birds are still to come, decorations wait. Otherwise, every new arrangement would move them.
  - A decoration that a person moves in front of the head of a bird goes behind it (`decor::may_be_in_front`), unless the person has touched "To the front".
  - **"Decorate for me"** chooses with the rules of `--decorations auto`, and the first time it chooses the same. After that, it begins with a plant that it has not chosen yet for this collage (`Choice::tried`), until all have had their turn. Shuffle also chooses others. What a person has added, moved or changed stays, and counts as one of the two to four. Those without room are left out (`Decorated::is_optional`), except for the first one on the ground, in the water or on a branch.
- **The library** is the page with all backgrounds or all decorations (`Step::Library`, `#collages/backgrounds`). The tabs have only seven that suit the birds, what is chosen, and the button that leads to this page, so they stay usable when more pictures come with beaker.
  - The page is in groups (`Origin::group`), and begins with those that suit the birds. Its order is decided when it is opened, and stays while birds are still being found.
  - On a phone, the collage takes much of the page with the decorations, and little of the page with the backgrounds. So the birds are in front of the pictures in the list there (`Stage::paint_small`), unless they would cover more than half of them. Beside a large collage, the pictures are plain.
  - The website downloads a small file for each picture when it comes into sight, and nothing before the page is open. `just small` makes these files, which have 9 kB each for the backgrounds and 14 kB for the decorations on average.
  - Below what is chosen is a line with its author and its license, from its `Credit`, and "About" opens a sheet with the rest.
  - **A photo of one's own** is the first tile of the strip and a button beside the title of the page. It leads to the same list of photos as in a scene (`Step::Background`). `Paper::Photo` has the number of the photo in the collage, and isn't kept with the settings, because the photo isn't there on the next visit. The studio for files gets up to 3000 pixels of it, and the one for previews 1000. Whoever has chosen some sees the last three in the strip.
- **"On a branch"** has its plants under Place (`plant_row` in `panels.rs`): "Auto" and everything with perches, of which a person can choose one or two. The same plants among the decorations are like all others, and nobody sits on them.
  - The layout says which plants it takes (`Arranged::plants`), and the page then downloads their files, which have up to 400 KB each. Until they are there, the collage shows them from the small pictures in `previews.webp`.
  - Feet decide where a bird sits, and the outline doesn't show them well in leaves or grass: for a quarter to a half of such birds, the guess is off by more than 15% of the bird's size. So the page asks for the joints of the birds that are in the collage. If they come later than the picture, the foot of the bird moves to where it held the branch before.
  - A bird that is swapped for another one leaves its place on the branch to it, and nobody else moves if one is taken out. A bird that a person adds is one that must be there (`Choice::stars`).
- **The title** is shown in every font, so that nobody has to know their names. On the website, each font is a file of 13 to 61 KB, which is downloaded when its tile comes into sight. Until the font that a person has chosen is there, for example after the next visit, the title is in the usual one, and saving waits for it. If a font lacks a letter, the whole title is in Noto Sans. Patterns have no title yet. On a phone, the field, the fonts and the other choices just fit into the drawer without scrolling, so a fourth row would be out of sight.
- **Files** are made ahead, so that saving is quick. `Order::Save` has a number and the round of the cutouts, and an answer with an older one is ignored. If a studio breaks twice on the same choice, the page says so and does not try again until something is changed.
- **Birds that are repeated,** as in Word and Gift wrap, or in Heart and Silhouette with the knob "Repeat", cannot be moved, because their places belong to the design. The last bird cannot be taken out.
- **Knobs** that depend on the shape of the picture, such as the rows of Ribbons, get it as `size` in `Recipe::value`. The plan contains the result, so that the screen, the file and the command agree.
- **Which birds:** the selected ones when Collages is opened from there, otherwise the best bird of each species that is shown. With fewer than five species, beaker takes the photo with the best bird of each series, and all birds in it that are good enough, which are those that have a head, don't touch the edge of the photo, were detected with enough confidence, and aren't mostly hidden behind others (`cast::is_good`). Several shots of a series show the same birds, but the birds in one photo are all different. At most 40 are taken, or 24 on a phone. If there are more, each species comes first, then one bird of each series, then the second one of each photo, and so on (`cast::chosen`). While photos are being analyzed, only one bird of each photo joins the collage, and the others get their places when it is certain that there are few species. Birds whose species is not certain are not one species (`Collection::same`). "One of each species" has one of them for each series, after the birds with a species, but none from a series in which beaker knows the species of another shot, because it most likely shows the same bird.
- **Beaker chooses whole birds.** `cast::best_first` puts birds that touch the edge of their photo or show no head after the others. Only the cutout shows what else is missing (`Bird::missing_part`). So if the best bird of a species or series is not whole, beaker cuts out the next one, up to four, one after the other. Until then, the round piece of the first one stays where it is. If none of the four is whole, the species is left out, and one touch under Birds puts it in. If a photo gives several birds, those that are not whole are left out, and another photo of the series is only tried if none of them is whole, because it shows the same birds. If this leaves no bird at all, the best ones are shown as they are. Whoever leaves does so only when all birds are there: see "Nobody leaves early" above.
- **People choose birds, not photos.** "Choose birds" (`#collages/birds`) shows close-ups of all birds by species, best first, beside the collage. One touch puts a bird in or takes it out, and one that is cut off or partly hidden says so. A single bird is not made into a pattern there, because others will follow. Nothing that a person has put in is left out by a rule. Which birds are too small or too blurred depends on the others, so once a person has taken a bird out, those that are shown stay (`Choice::kept`), and those that were left out only come back by a touch. Photos has its own way of selecting, which is about keeping and rejecting.
- **Names** below the birds are those of the GUI, with every correction (`Plan::names`), not those that a cutout had when it was made. The command does not know corrections, so it is not offered then.
- **Seats.** Each bird in the collage has a seat, which is a number, and whatever was done to the bird belongs to its seat. When a bird is touched, the other photos of the same species are offered, or those of the same series if there are few species or if the species is not certain. The new bird takes the seat of the old one (`Choice::replace`), and the studio puts it where the other one was without moving the rest (`with_others`). It always starts from the arrangement before the first swap, because a bird would otherwise get smaller with each photo that somebody tries. Captions with another name, and birds that had no place, need a new arrangement.
- **Moving a bird.** A finger or a mouse that drags a bird moves it, and nothing else changes: `live` gets no orders and its answers wait until the bird is let go. The bird that was changed last is in front (`Hand::raised`), and its name goes with it (`Caption::bird`). "Where I point" works in the same way: a finger or a mouse drags the circle, or any place beside the birds, and only then do the birds turn to follow it.
- **Turning a bird.** The bird that is held has a handle, on a stem outside of its outline. A finger or a mouse that drags the handle around the bird turns it (`Collages::turn_by_handle`), and so do the arrow keys when the handle has the focus. Close to upright, the bird snaps to it. The handle is above the bird, or on another side if there is no room, and it goes around with the bird. Two fingers turn a bird, enlarge it and move it at the same time (`turn_by_fingers`). `Hand::stance` has the turn and the side of a bird that somebody has turned or flipped. Such a bird no longer looks where the others look (`Motion::turned`). If another photo takes its place, the stance is forgotten, because the new bird looks elsewhere in its photo.
- **What a person has arranged stays.** Once a bird was moved, turned, enlarged or flipped, better cutouts and other photos do not move the rest, and a bird that is taken out leaves a gap. Birds that are cut out later wait until the person touches "Add". While a bird is held, the others stay as well, so that nothing slips away from a finger that comes to the handle. Shuffle, another design or another shape arranges all birds anew.
- **Flowers and kaleidoscopes** repeat a piece of a photo, which a person can drag around under Birds while the picture follows. Beaker's piece is only where it starts. `Choice::pieces` has the pieces that a person has chosen, and `Original::found` those that the studio has found, so that a piece stays the same on another paper and with a better cutout. Shuffle and the choice of a bird discard the person's piece. The two knobs "Piece" and "Turn" are not in the recipe, because a piece belongs to one photo.
- **The photo of a piece** is read by the same worker as all other photos, and only parts of it go to the page and to the studios (`work::Excerpt`): what is around the bird with at most 1,400 pixels on the longer side, and if the bird is small, the whole photo with 640. This is enough for dragging. When the piece rests, or before a file is made, `Original::sharpen` asks for the part that the picture shows, with as many pixels as it needs. The studio only has the photo of one bird, and forgets it when another design is drawn. If the photo can't be read, for example because the browser had no room to store it, the bird is shown on a color instead.
- **Photo or cutout:** the piece is cut from the photo, or from the bird on a color, without its photo. "Its photo" is the first color under Place, and each color there puts the bird on it (`Recipe::take_paper`). There is no switch under Birds, because the picker and the knobs already fill it on a phone. "Suits the birds" is a color for these designs, and the command to copy contains it, because the command takes the photo if there is no `--background`.
- **Undo** brings back the places, too. Each choice is remembered with the number and the seats of the picture that showed it (`Shown`), and `stays` names that picture.
- **When photos are added,** the collage keeps its birds. When all photos are other ones, it is a new collage.
- **To add a design,** add a `Kind` with its name, its knobs, and its `Design`. `every_design_has_a_name_and_a_command_that_works` checks the rest. To add a knob for one design, add a `Dial` in `beaker-collage`, use its value there, and give it a short title in `Knob::title`. The GUI, `--adjust` and the command in the save sheet then have it. A dial with a list of words becomes a row of small pictures (`Kind::sorts`). To add a knob for all designs, add a `Knob` and say in `Tuning` what it changes. Look at real birds with the least and the greatest value first, and leave out what makes hardly any difference. If the layout chooses the value itself as long as nobody does, such as the number of wires, it says so in `Setting::dials`, and the knob shows that. If some values don't suit the birds, the layout uses the nearest one that does, and says in `Setting::limits` which ones do, so that the knob has no others. Then add the setting to the table in [reference.md](../guide/reference.md#settings-of-the-layouts-and-patterns).
- **Patterns and prints** are pictures without separate birds, so nobody can touch a bird in them. To make a pattern of one certain bird, touch it under Birds.

What is missing:

- The command to copy has the photos, not the birds. `beaker collage` takes all birds of these photos, chooses again which to leave out, and does not know which ones were moved, turned, flipped or enlarged.
- A bird that comes in the place of another one can overlap its neighbors a little, until Shuffle arranges all of them anew. If species have different sizes, it also keeps the size of the other one until then, and so does a bird whose name was corrected.
- The four control points of a flock, and any other shape than the ones of the library, cannot be drawn by hand.
- A collage is not stored as such. Only the recipe is, so moved birds are forgotten when the GUI is closed.
- A person can drag the piece of a kaleidoscope, enlarge it and turn it, but not choose another symmetry. Shuffle does.
- `Format::size` has the size of the files, about 3,000 pixels. They get smaller if the birds have few pixels. Posters need the command that the page copies.
- Birds behind twigs come out in pieces, because the cutout model removes what is in front of them. The round piece of the photo might look better for these. The model also loses thin legs and claws, or keeps them apart from the bird.
- Collages have no rule of their own for loose pieces. `beaker::cutout` removes those below 0.5% of the bird ([test](../../models/cutout/evaluation/RESULTS.md#small-separate-pieces)). Larger pieces of leaves can remain, and about 1% of the photos have a faint haze next to the bird.
- It has been tested with emulated touches and without a GPU, but never systematically on a real phone.

## How to judge a change

`cargo run --release -p beaker-collage --example collage -- out.jpg LAYOUT 16` draws made-up birds. Instead of the layout, it also takes the name of a pattern. With your own cutouts it needs a directory with `birds.json`, which the example describes. Look at 1, 2, 3, 16, 40 and 100 birds, some of them in flight, seen from behind, cut off, or with a torn outline. `--example speed` measures all layouts.

## Open

- The limits for cut off, torn, blurred and small birds (`flaw.rs`) were set by eye, and [tested later](../../evaluation/collage/RESULTS.md). In ordinary photos, they leave out 7% of the birds that two AI judges want, and keep 31% of those that the judges don't want, mostly blurry birds and birds behind branches or leaves. Other limits looked better, but the test did not confirm it. There is no rule for bad cutouts.
- Collages still show birds with missing parts. In a [second test](../../evaluation/collage/RESULTS.md#choosing-one-bird-of-each-species) with the best bird of each of 213 species, this was the case for 19 of the 169 birds that were not left out. Most of those that the rules miss are hidden behind something, but have a cutout in one piece. Stricter rules (`missing.rs`) reduced this from 8.9% to 6.1% of the species, but the test was too small to rule out chance, so beaker does not use them. Trying up to four birds of each species until one is whole lost fewer species, but did not pass the test either. With today's limits, it even showed slightly more birds with missing parts.
- The classifier does not say in which order species are in a field guide, so `Plate` sorts by size unless `About::order` is set.
- With 300 birds on four slow cores, `Group` needs 5.5 seconds and `Pairs` 10.
- Inks are chosen for all birds together. In a collage of many species, three or four inks cannot show every color. The inks and papers were judged by eye on 20 birds that were not used to choose the rules, not measured.
- The fonts have Latin, Greek and Cyrillic letters only. For a name in another script, the caption shows the scientific name. In `Wires`, birds in flight and swimming ones sit on the wire as well.
