//! Where everything is on the page. All lengths are in millimeters.
//!
//! * [`stage`](Bed::stage): up to seven birds stand on the upper edge of the picture, each with its name above it.
//! * [`ring`](Bed::ring): more birds stand in rows around the picture, and those with similar colors stand together.
//! * [`shelf`](Bed::shelf): plates and paintings lie below the picture.
//! * What doesn't fit goes to further pages.
//!
//! Each of them tries many sizes, and takes the one with the best score. The weights of the scores are a matter of taste: we
//! chose them by looking at pages of 1 to 45 birds.

use super::letters::Block;
use super::words::Sayings;
use super::{Item, Piece, Source};
use crate::bird::Bird;
use crate::geometry::{Dice, Point, Rect};
use crate::ground::lab;
use crate::layouts::foot;
use crate::pose::Pose;

/// The margins at the sides, at the top and at the bottom.
const SIDE: f32 = 14.0;
const TOP: f32 = 12.0;
const BOTTOM: f32 = 10.0;
/// Birds on the upper edge of the picture, at most.
const ON_STAGE: usize = 7;
/// Birds around the picture, at most.
const AROUND: usize = 45;
/// Birds on a page of their own, and plates.
const ON_GRID: usize = 48;
const ON_SHELF: usize = 9;
/// A bird is not enlarged to fewer pixels per inch.
const LEAST_DENSITY: f32 = 150.0;
/// The space between a bird and its name.
const APART: f32 = 2.2;
/// How high birds in flight are above the edge.
const AIR: f32 = 5.0;
/// Plates have at least this height if other things are on the page, too.
const LEAST_SHEET: f32 = 20.0;

/// What is on each page.
pub(super) fn sides(piece: &Piece, words: &Sayings, size: Point) -> Vec<Vec<Item>> {
    // All pages have the same room: that above the longest lower end.
    let end = words.foot(true, Some([1, 1])).height(size.x - 2.0 * SIDE);
    let bed = Bed {
        piece,
        words,
        size,
        width: size.x - 2.0 * SIDE,
        end: size.y - BOTTOM - end,
        feet: piece.birds.iter().map(|one| feet(&one.bird)).collect(),
    };
    let birds = Vec::from_iter(0..piece.birds.len());
    let sheets = Vec::from_iter(0..piece.sheets.len());
    let with = |sheets: &[usize]| {
        let stage = (birds.len() <= ON_STAGE).then(|| bed.stage(&birds, sheets, 1.0));
        stage.flatten().or_else(|| {
            let has_room = (1..=AROUND).contains(&birds.len());
            has_room.then(|| bed.ring(&birds, sheets)).flatten()
        })
    };
    let (mut sides, mut left) = (Vec::new(), &[][..]);
    if let Some(all) = with(&sheets) {
        sides.push(all);
    } else if let Some(first) = with(&[]) {
        sides.push(first);
        left = &sheets;
    } else {
        // Without birds, there is always room for the picture.
        let all = bed.stage(&[], &sheets, 1.0);
        left = if all.is_some() { &[] } else { &sheets };
        let first = all.or_else(|| bed.stage(&[], &[], 1.0));
        sides.push(
            first
                .or_else(|| bed.stage(&[], &[], 0.1))
                .unwrap_or_default(),
        );
        sides.extend(birds.chunks(ON_GRID).map(|birds| bed.grid(birds)));
    }
    sides.extend(left.chunks(ON_SHELF).map(|sheets| bed.wall(sheets)));
    let count = sides.len();
    for (k, side) in sides.iter_mut().enumerate() {
        let is_bird = |item: &Item| matches!(item, Item::Picture(Source::Bird(_), _));
        let has_birds = side.iter().any(is_bird);
        let foot = words.foot(has_birds, (count > 1).then_some([k + 1, count]));
        let top = size.y - BOTTOM - foot.height(bed.width);
        bed.write(side, &foot, size.x / 2.0, top, bed.width);
    }
    sides
}

struct Bed<'a> {
    piece: &'a Piece,
    words: &'a Sayings<'a>,
    size: Point,
    /// Between the margins.
    width: f32,
    /// Where the lowest lines start.
    end: f32,
    /// How far the feet of each bird are below its upper end, as a fraction of its height.
    feet: Vec<f32>,
}

fn feet(bird: &Bird) -> f32 {
    let height = bird.pixels.height() as f32;
    // A bird that swims lies on the edge, and one that the photo cuts off stands on it where it ends.
    if matches!(bird.about.pose, Some(Pose::Flying | Pose::InWater)) || bird.is_cut[3] {
        return 1.0;
    }
    // If one foot is higher, it is in the air.
    let feet = foot::feet(bird).into_iter().map(|foot| foot.y);
    let lowest = feet.fold(f32::NEG_INFINITY, f32::max);
    let lowest = if lowest.is_finite() {
        lowest
    } else {
        foot::foot(bird).y
    };
    ((lowest * bird.unit + bird.middle.y) / height).clamp(0.5, 1.0)
}

/// Plates and paintings in rows.
struct Shelf {
    /// The height of the pictures.
    height: f32,
    total: f32,
    rows: Vec<Row>,
}

struct Row {
    /// For each plate, its number, its width, and the width of its text, which can be larger.
    slots: Vec<(usize, f32, f32)>,
    captions: Vec<Block>,
    caption: f32,
}

/// A bird on the page.
#[derive(Clone, Copy)]
struct Figure {
    size: Point,
    /// How far its feet are below its upper end.
    feet: f32,
}

/// Places for birds around the picture.
struct Ring {
    score: f32,
    columns: usize,
    hole: usize,
    rows: usize,
    high: usize,
    cell: Point,
    picture: Point,
    bird: f32,
    spare: usize,
    font: f32,
}

impl Bed<'_> {
    fn center(&self) -> f32 {
        self.size.x / 2.0
    }

    fn write(&self, items: &mut Vec<Item>, text: &Block, center: f32, top: f32, width: f32) {
        items.extend(text.runs(width).into_iter().map(|mut run| {
            run.at += Point::new(center, top);
            Item::Text(run)
        }));
    }

    fn put(&self, items: &mut Vec<Item>, source: Source, corner: Point, size: Point) {
        let end = corner + size;
        let area = Rect {
            left: corner.x,
            top: corner.y,
            right: end.x,
            bottom: end.y,
        };
        items.push(Item::Picture(source, area));
    }

    /// The size of a bird that should look as large as others with this `extent`, and that has to fit into a box.
    fn figure(&self, k: usize, room: Point, extent: f32, is_lying: bool) -> Figure {
        let bird = &self.piece.birds[k].bird;
        let (width, height) = bird.pixels.dimensions();
        let pixels = Point::new(width as f32, height as f32);
        let feet = if is_lying { 1.0 } else { self.feet[k] };
        let scale = (extent / bird.unit)
            .min(room.x / pixels.x)
            .min(room.y / (pixels.y * feet))
            .min(25.4 / LEAST_DENSITY);
        Figure {
            size: pixels * scale,
            feet: pixels.y * scale * feet,
        }
    }

    /// Draws a bird that stands at a height. The middle of its body is above the middle of its name, as far as its tail has
    /// room in `slot`.
    fn stand(&self, items: &mut Vec<Item>, k: usize, at: Point, figure: Figure, slot: f32) {
        let bird = &self.piece.birds[k].bird;
        let middle = bird.middle.x / bird.pixels.width() as f32;
        let left = at.x - figure.size.x * (middle * 0.7 + 0.15);
        let (least, most) = (at.x - slot / 2.0, at.x + slot / 2.0 - figure.size.x);
        let left = left.min(most).max(least.min(most));
        let corner = Point::new(left, at.y - figure.feet);
        self.put(items, Source::Bird(k), corner, figure.size);
    }

    /// The finished picture with this width.
    fn finished(&self, width: f32) -> Point {
        let (across, down) = self.piece.picture.dimensions();
        Point::new(width, width * down as f32 / across as f32)
    }

    /// Few birds stand on the upper edge of the picture, each with its name above it. `least` is the smallest picture, as a
    /// fraction of the usual one.
    fn stage(&self, birds: &[usize], sheets: &[usize], least: f32) -> Option<Vec<Item>> {
        struct Best {
            score: f32,
            picture: Point,
            title: Block,
            figures: Vec<Figure>,
            /// The heights of the names.
            heights: Vec<f32>,
            above: f32,
            shelf: usize,
            rest: f32,
        }
        let count = birds.len();
        let font = if count > 4 { 8.6 } else { 10.0 };
        let slot = |width: f32| width / count.max(1) as f32;
        let name_width = |width: f32| (slot(width) - 2.0).min(62.0);
        let of_bird = |k: &usize| self.words.bird(&self.piece.birds[*k], font);
        let names = Vec::from_iter(birds.iter().map(of_bird));
        let is_flying = |k: &usize| self.piece.birds[*k].bird.about.pose == Some(Pose::Flying);
        let air = Vec::from_iter(birds.iter().map(|k| if is_flying(k) { AIR } else { 0.0 }));
        let shelves = self.shelves(sheets, LEAST_SHEET, 74.0);
        // One or two birds can be large. With more, this would take too much room from the picture.
        let most = if count < 3 { 58.0 } else { 40.0 };
        let mut best: Option<Best> = None;
        // A tall picture can be narrow, as long as the birds have room on it.
        let narrowest = (24.0 * count as f32).max(34.0).min(0.5 * self.width) * least;
        let widths = (0..).map(|k| self.width - 3.0 * k as f32);
        for width in widths.take_while(|width| *width > narrowest) {
            let sizes = names.iter().map(|name| name.size(name_width(width)));
            let sizes = Vec::from_iter(sizes);
            // A long word is wider than its slot.
            if sizes.iter().any(|[wide, _]| *wide > slot(width) - 1.0) {
                break;
            }
            let heights = Vec::from_iter(sizes.into_iter().map(|[_, high]| high));
            let picture = self.finished(width);
            let title_width = (width + 20.0).clamp(80.0, self.width);
            let title = self.words.label(title_width);
            let title_height = title.height(title_width);
            let highest = if count == 0 { 20 } else { most as u32 + 6 };
            for high in (20..=highest).step_by(2).map(|high| high as f32) {
                let room = Point::new(slot(width) * 1.02 - 2.0, high);
                // No bird is much larger than the one that has the least room.
                let extent = |figure: Figure, k: usize| {
                    let bird = &self.piece.birds[k].bird;
                    bird.unit * figure.size.x / bird.pixels.width() as f32
                };
                let first = birds
                    .iter()
                    .map(|&k| (k, self.figure(k, room, 0.7 * high, false)));
                let smallest = first
                    .map(|(k, figure)| extent(figure, k))
                    .fold(f32::MAX, f32::min);
                let of_bird = |k: &usize| self.figure(*k, room, 1.3 * smallest, false);
                let figures = Vec::from_iter(birds.iter().map(of_bird));
                let above = figures.iter().zip(&heights).zip(&air);
                let above = above.map(|((figure, name), air)| name + APART + figure.feet + air);
                let above = above.fold(0.0, f32::max);
                let rest = self.end - 5.0 - TOP - above - picture.y - 5.0 - title_height - 7.0;
                let shelf = shelves.iter().rposition(|shelf| shelf.total <= rest);
                let (Some(shelf), true) = (shelf, rest >= 0.0) else {
                    continue;
                };
                let look = figures
                    .iter()
                    .map(|figure| (figure.size.x * figure.size.y).sqrt());
                let look = look.sum::<f32>() / count.max(1) as f32;
                let score = 1.15 * (picture.x * picture.y).sqrt() / self.width
                    + 0.9 * look.min(most) / 40.0
                    + 0.8 * shelves[shelf].height.min(50.0) / 50.0;
                if best.as_ref().is_none_or(|best| score > best.score) {
                    best = Some(Best {
                        score,
                        picture,
                        title: title.clone(),
                        figures,
                        heights: heights.clone(),
                        above,
                        shelf,
                        rest,
                    });
                }
            }
        }
        let best = best?;
        let shelf = &shelves[best.shelf];
        let spare = (best.rest - shelf.total).max(0.0) / 4.0;
        let down = if sheets.is_empty() {
            1.6 * spare
        } else {
            spare.min(6.0)
        };
        let (center, top) = (self.center(), TOP + best.above + down);
        let left = center - best.picture.x / 2.0;
        let mut items = Vec::new();
        self.put(
            &mut items,
            Source::Finished,
            Point::new(left, top),
            best.picture,
        );
        let (slot, name_width) = (slot(best.picture.x), name_width(best.picture.x));
        for (k, &bird) in birds.iter().enumerate() {
            let at = Point::new(left + slot * (k as f32 + 0.5), top - air[k]);
            self.stand(&mut items, bird, at, best.figures[k], slot);
            let high = at.y - best.figures[k].feet - APART - best.heights[k];
            self.write(&mut items, &names[k], at.x, high, name_width);
        }
        let below = top + best.picture.y + 5.0 + spare.min(4.0);
        let title_width = (best.picture.x + 20.0).clamp(80.0, self.width);
        self.write(&mut items, &best.title, center, below, title_width);
        let below = below + best.title.height(title_width) + 7.0 + 1.2 * spare;
        self.lay(&mut items, shelf, below.min(self.end - 5.0 - shelf.total));
        Some(items)
    }

    /// All ways to lay plates in rows of the same height, from low to high.
    fn shelves(&self, sheets: &[usize], least: f32, most: f32) -> Vec<Shelf> {
        const GAP: f32 = 7.0;
        const FONT: f32 = 8.8;
        if sheets.is_empty() {
            return vec![Shelf {
                height: 50.0,
                total: 0.0,
                rows: Vec::new(),
            }];
        }
        let captions = sheets
            .iter()
            .map(|&k| (k, self.words.sheet(&self.piece.sheets[k], FONT)));
        let captions = Vec::from_iter(captions);
        let mut shelves = Vec::new();
        for count in 1..=sheets.len().min(4) {
            let groups = Vec::from_iter(captions.chunks(sheets.len().div_ceil(count)));
            if groups.len() < count {
                continue;
            }
            for height in (least as u32..=most as u32).map(|height| height as f32) {
                let row = |group: &&[(usize, Block)]| {
                    let usual = (self.width / group.len() as f32 - GAP).clamp(40.0, 62.0);
                    let slots = group.iter().map(|(k, _)| {
                        let (across, down) = self.piece.sheets[*k].picture.dimensions();
                        let width = height * across as f32 / down as f32;
                        (*k, width, width.max(usual))
                    });
                    let slots = Vec::from_iter(slots);
                    let heights = group.iter().zip(&slots);
                    let heights = heights.map(|((_, text), (.., slot))| text.height(slot + 3.0));
                    Row {
                        caption: heights.fold(0.0, f32::max),
                        slots,
                        captions: group.iter().map(|(_, text)| text.clone()).collect(),
                    }
                };
                let rows = Vec::from_iter(groups.iter().map(row));
                let width = rows.iter().map(|row| row.width(GAP)).fold(0.0, f32::max);
                if width > self.width {
                    break;
                }
                let total = rows
                    .iter()
                    .map(|row| height + 2.5 + row.caption)
                    .sum::<f32>();
                shelves.push(Shelf {
                    height,
                    total: total + 5.0 * (rows.len() - 1) as f32,
                    rows,
                });
            }
        }
        shelves.sort_by(|a, b| {
            a.height
                .total_cmp(&b.height)
                .then(b.total.total_cmp(&a.total))
        });
        shelves
    }

    fn lay(&self, items: &mut Vec<Item>, shelf: &Shelf, top: f32) {
        const GAP: f32 = 7.0;
        let mut y = top;
        for row in &shelf.rows {
            let count = row.slots.len() as f32;
            let free = ((self.width - row.width(GAP)) / count).min(14.0);
            let mut x = self.center() - (row.width(GAP) + free * (count - 1.0)) / 2.0;
            for ((k, width, slot), caption) in row.slots.iter().zip(&row.captions) {
                let center = x + slot / 2.0;
                let corner = Point::new(center - width / 2.0, y);
                self.put(
                    items,
                    Source::Sheet(*k),
                    corner,
                    Point::new(*width, shelf.height),
                );
                self.write(items, caption, center, y + shelf.height + 2.5, slot + 3.0);
                x += slot + GAP + free;
            }
            y += shelf.height + 2.5 + row.caption + 5.0;
        }
    }

    /// Many birds stand in rows around the picture and its title.
    fn ring(&self, birds: &[usize], sheets: &[usize]) -> Option<Vec<Item>> {
        let shelves = self.shelves(sheets, LEAST_SHEET, 50.0);
        let rooms = if sheets.is_empty() {
            &[0.0][..]
        } else {
            &[44.0, 52.0, 60.0, 68.0, 78.0, 90.0]
        };
        let mut best: Option<(Ring, usize)> = None;
        for room in rooms {
            let Some(shelf) = shelves.iter().rposition(|shelf| shelf.total <= *room) else {
                continue;
            };
            let found = self.around(birds, &shelves[shelf]);
            if let Some(found) = found.filter(|ring| {
                best.as_ref()
                    .is_none_or(|(best, _)| ring.score > best.score)
            }) {
                best = Some((found, shelf));
            }
        }
        let (ring, shelf) = best?;
        let (columns, rows, hole) = (ring.columns, ring.rows, ring.hole);
        let first = (rows - ring.high) / 2;
        let left = (columns - hole) / 2;
        let mut cells = Vec::new();
        for row in 0..rows {
            for column in 0..columns {
                let is_hole = (first..first + ring.high).contains(&row)
                    && (left..left + hole).contains(&column);
                if !is_hole {
                    cells.push((row, column as f32 + 0.5));
                }
            }
        }
        // The last row is in the center if it isn't full.
        if ring.spare > 0 {
            let last = cells.iter().filter(|(row, _)| *row == rows - 1).count();
            cells.truncate(cells.len() - last);
            let kept = last - ring.spare;
            let from = (columns - kept) as f32 / 2.0;
            cells.extend((0..kept).map(|k| (rows - 1, from + k as f32 + 0.5)));
        }
        let mut items = Vec::new();
        let title_width = hole as f32 * ring.cell.x - 4.0;
        let title = self.words.label(title_width);
        let top = TOP + first as f32 * ring.cell.y;
        let room =
            ring.high as f32 * ring.cell.y - ring.picture.y - title.height(title_width) - 6.0;
        let corner = Point::new(self.center() - ring.picture.x / 2.0, top + 0.42 * room);
        self.put(&mut items, Source::Finished, corner, ring.picture);
        self.write(
            &mut items,
            &title,
            self.center(),
            corner.y + ring.picture.y + 5.5,
            title_width,
        );
        self.in_cells(&mut items, birds, &cells, ring.cell, ring.bird, ring.font);
        let shelf = &shelves[shelf];
        self.lay(&mut items, shelf, self.end - 5.0 - shelf.total);
        Some(items)
    }

    /// Draws birds in cells, so that those with similar colors are neighbors.
    fn in_cells(
        &self,
        items: &mut Vec<Item>,
        birds: &[usize],
        cells: &[(usize, f32)],
        cell: Point,
        high: f32,
        font: f32,
    ) {
        for (&k, (row, column)) in self.by_color(birds, cells).iter().zip(cells) {
            let at = Point::new(SIDE + column * cell.x, TOP + *row as f32 * cell.y + high);
            let extent = 0.6 * high.min(cell.x).min(48.0);
            let figure = self.figure(k, Point::new(cell.x - 3.0, high), extent, true);
            self.stand(items, k, at, figure, cell.x - 2.0);
            let name = self.words.bird(&self.piece.birds[k], font);
            self.write(items, &name, at.x, at.y + 1.6, cell.x - 2.5);
        }
    }

    /// The font size at which all names fit into columns, and the height of the highest one.
    fn names(&self, birds: &[usize], column: f32) -> Option<(f32, f32)> {
        let usual = if column > 34.0 { 8.6 } else { 7.8 };
        [usual, 7.1, 6.5].into_iter().find_map(|font| {
            let sizes = birds.iter().map(|&k| {
                let text = self.words.bird(&self.piece.birds[k], font);
                text.size(column - 2.5)
            });
            let [width, height] = sizes.fold([0.0_f32; 2], |[width, height], size| {
                [width.max(size[0]), height.max(size[1])]
            });
            (width < column - 0.8).then_some((font, height))
        })
    }

    /// The best way to put birds around the picture, above a shelf.
    fn around(&self, birds: &[usize], shelf: &Shelf) -> Option<Ring> {
        let below = if shelf.total > 0.0 {
            shelf.total + 8.0
        } else {
            0.0
        };
        let height = self.end - 4.0 - TOP - below;
        let full = self.finished(1.0);
        let ratio = full.x / full.y;
        let mut best: Option<Ring> = None;
        for columns in 3..=9_usize {
            let wide = self.width / columns as f32;
            let Some((font, name)) = self.names(birds, wide) else {
                continue;
            };
            for hole in (1..=columns).rev().step_by(2) {
                let title_width = hole as f32 * wide - 4.0;
                let [title_wide, title] = self.words.label(title_width).size(title_width);
                if title_wide > title_width {
                    continue;
                }
                for rows in 2..=14_usize {
                    let cell = Point::new(wide, height / rows as f32);
                    for high in 1..rows + usize::from(hole < columns) {
                        let Some(spare) = (rows * columns - high * hole).checked_sub(birds.len())
                        else {
                            continue;
                        };
                        // Only the last row can have gaps.
                        if spare >= if high == rows { 1 } else { columns } {
                            continue;
                        }
                        let down = (high as f32 * cell.y - title - 10.0)
                            .min((hole as f32 * wide - 6.0) / ratio);
                        let picture = Point::new(down * ratio, down);
                        let bird = cell.y - name - 3.8;
                        if picture.x < (0.34 * self.width).min(110.0 * ratio) || bird < 10.0 {
                            continue;
                        }
                        let (one, two) = (bird.min(42.0), (wide - 3.0).min(42.0));
                        let look = 0.8 * one.min(two) + 0.2 * one.max(two);
                        let score = 1.6 * (picture.x * picture.y).sqrt() / self.width
                            + 3.2 * (look / 40.0).sqrt()
                            - 0.012 * spare as f32
                            + 0.9 * shelf.height.min(50.0) / 50.0;
                        if best.as_ref().is_none_or(|best| score > best.score) {
                            best = Some(Ring {
                                score,
                                columns,
                                hole,
                                rows,
                                high,
                                cell,
                                picture,
                                bird,
                                spare,
                                font,
                            });
                        }
                    }
                }
            }
        }
        best
    }

    /// A page of birds.
    fn grid(&self, birds: &[usize]) -> Vec<Item> {
        let height = self.end - 6.0 - TOP;
        let ways = (3..=8_usize).filter_map(|columns| {
            let rows = birds.len().div_ceil(columns);
            let wide = self.width / columns as f32;
            let (font, name) = self.names(birds, wide)?;
            let cell = Point::new(wide, (height / rows as f32).min(62.0));
            let high = cell.y - name - 3.8;
            Some((high.min(wide), columns, cell, high, font))
        });
        let best = ways.max_by(|a, b| a.0.total_cmp(&b.0));
        let (_, columns, cell, high, font) =
            best.unwrap_or((0.0, 6, Point::new(self.width / 6.0, 34.0), 20.0, 6.5));
        let cells = (0..birds.len()).map(|k| {
            let row = k / columns;
            let in_row = columns.min(birds.len() - row * columns);
            let from = (columns - in_row) as f32 / 2.0;
            (row, from + (k % columns) as f32 + 0.5)
        });
        let mut items = Vec::new();
        self.in_cells(
            &mut items,
            birds,
            &Vec::from_iter(cells),
            cell,
            high.max(5.0),
            font,
        );
        items
    }

    /// A page of plates.
    fn wall(&self, sheets: &[usize]) -> Vec<Item> {
        let room = self.end - 6.0 - TOP;
        let shelves = self.shelves(sheets, 8.0, 120.0);
        let mut items = Vec::new();
        if let Some(shelf) = shelves
            .iter()
            .rfind(|shelf| shelf.total <= room)
            .or(shelves.first())
        {
            self.lay(&mut items, shelf, TOP + 0.4 * (room - shelf.total).max(0.0));
        }
        items
    }

    /// Puts birds into cells so that neighbors have similar colors: swaps two at a time, and keeps what is better. The random
    /// numbers are always the same, and so is the page.
    fn by_color(&self, birds: &[usize], cells: &[(usize, f32)]) -> Vec<usize> {
        const STEPS: usize = 60_000;
        let colors = birds.iter().map(|&k| {
            let color = self.piece.birds[k].bird.color;
            let [light, a, b] = lab(color.map(|value| value.round() as u8));
            // Differences in hue count more than those in lightness.
            [0.0077 * light, 0.0065 * a, 0.0065 * b]
        });
        let colors = Vec::from_iter(colors);
        let far = |a: usize, b: usize| {
            let square =
                (0..3).map(|k| (colors[a][k] - colors[b][k]) * (colors[a][k] - colors[b][k]));
            square.sum::<f32>().sqrt()
        };
        let beside = |one: &(usize, f32)| {
            let near = cells.iter().enumerate().filter_map(|(k, other)| {
                let away = Point::new(one.1 - other.1, one.0 as f32 - other.0 as f32);
                let is_near = away.x.abs() < 1.3 && away.y.abs() < 1.3 && away != Point::default();
                is_near.then(|| (k, 1.0 / away.length()))
            });
            Vec::from_iter(near)
        };
        let beside = Vec::from_iter(cells.iter().map(beside));
        let mut order = Vec::from_iter(0..birds.len());
        let cost = |order: &[usize], k: usize| {
            let all = beside[k].iter().filter(|(other, _)| *other < order.len());
            all.map(|(other, weight)| weight * far(order[k], order[*other]))
                .sum::<f32>()
        };
        let mut dice = Dice::new(7);
        for step in 0..if birds.len() > 2 { STEPS } else { 0 } {
            let (a, b) = (dice.below(birds.len()), dice.below(birds.len()));
            if a == b {
                continue;
            }
            let before = cost(&order, a) + cost(&order, b);
            order.swap(a, b);
            let worse = cost(&order, a) + cost(&order, b) - before;
            let left = 1.0 - step as f32 / STEPS as f32;
            if worse > 0.0 && dice.roll() > libm::expf(-worse / (0.12 * left * left + 1e-9)) {
                order.swap(a, b);
            }
        }
        order.into_iter().map(|k| birds[k]).collect()
    }
}

impl Row {
    fn width(&self, gap: f32) -> f32 {
        let slots = self.slots.iter().map(|(.., slot)| slot).sum::<f32>();
        slots + gap * (self.slots.len() - 1) as f32
    }
}
