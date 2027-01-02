//! Each bird by itself with its name, like a page of a field guide.
//!
//! The birds are in rows, sorted by their order in the field guide if that is known, and otherwise by
//! size. The breaks between rows are chosen so that all rows are filled about equally.

use anyhow::Result;

use super::{Arranged, Task};
use crate::bird::Bird;
use crate::geometry::{Point, Rect};
use crate::place::Place;
use crate::setting::{Caption, Lettering, Setting};
use crate::text::{captions, Line};
use crate::traits::drawn_sizes;
use crate::typeface::Typeface;
use crate::{Dial, Dials, Look};

/// How much heads count for the sizes of the birds.
const HEADS: f32 = 0.55;
/// Birds with long tails or open wings get smaller, so that none is larger than this, in sizes. Width
/// matters a little less than height. With true sizes, this is for a bird of the usual size, and an eagle can be larger.
const LONGEST: f32 = 1.75;
const WIDE: f32 = 0.8;
/// The space at the edges, as a fraction of the shorter side of the canvas.
const MARGIN: f32 = 0.05;
/// The height of the letters, as a fraction of the side of the square that each bird has on average, and
/// the least and the most, as fractions of the shorter side of the canvas.
const TEXT: f32 = 0.062;
const TEXTS: [f32; 2] = [0.011, 0.03];
const LEADING: f32 = 1.15;
/// If letters of the least height are larger than this, as a multiple of what suits the birds, there is no room for
/// a second name.
const CRAMPED: f32 = 1.4;
/// Scientific names are smaller.
const SMALLER: f32 = 0.86;
/// A name that is wider than this gets a second line, in sides of that square.
const LONG: f32 = 0.72;
/// The space between a bird and its name, and between a name and the next row, in heights of letters.
const ABOVE: f32 = 0.4;
const BELOW: f32 = 0.9;
/// The most rows.
const ROWS: usize = 16;
/// In a number of rows that somebody has chosen, birds have at least this fraction of their usual size, and names at least
/// this distance, in heights of letters.
const KEPT: f32 = 0.5;
const APART: f32 = 1.0;

/// A bird with its caption.
struct Cell {
    place: Place,
    /// The box around the bird, whose size is 1, from its middle.
    bounds: Rect,
    /// Lines, and whether they are the scientific name.
    lines: Vec<(String, bool)>,
    /// The width of the caption in pixels.
    width: f32,
}

pub(crate) fn arrange(task: &Task) -> Result<Arranged> {
    let canvas = task.canvas;
    let short = canvas.x.min(canvas.y);
    let count = task.birds.len();
    let square = (canvas.x * canvas.y / count.max(1) as f32).sqrt();
    let text = (TEXT * square).clamp(TEXTS[0] * short, TEXTS[1] * short);
    let longest = match task.style.dials.is_on(Dial::Sizes) {
        Some(true) => drawn_sizes(&task.birds),
        _ => vec![1.0; count],
    };
    let longest = longest.iter().map(|size| LONGEST * size);
    let cells = longest.enumerate();
    let cells = cells.map(|(k, longest)| cell(task, k, longest, text, LONG * square));
    let mut cells = Vec::from_iter(cells);
    cells.sort_by(|a, b| {
        let order = |cell: &Cell| task.birds[cell.place.bird].about.order.unwrap_or(u32::MAX);
        let size = |cell: &Cell| cell.bounds.side() * cell.place.size;
        order(a).cmp(&order(b)).then(size(b).total_cmp(&size(a)))
    });
    let margin = MARGIN * short;
    let room = canvas - Point::new(margin, margin) * 2.0;
    let gap = task.style.spacing.max(0.0);

    // If the rows have room at this size, and names this distance, where they end.
    let fits = |rows: usize, size: f32, apart: f32| {
        let widths = Vec::from_iter(cells.iter().map(|cell| cell.wide(size, apart)));
        let ends = breaks(&widths, rows, room.x, gap * size)?;
        let heights = heights(&cells, &ends, size, text);
        let needed = heights.iter().map(|(bird, names)| bird + names);
        (needed.sum::<f32>() <= room.y).then_some(ends)
    };
    // The largest size at which they do, if that is more than `low`.
    let largest = |rows: usize, mut low: f32, apart: f32| {
        let (mut best, mut high) = (None, short);
        for _ in 0..16 {
            let size = (low + high) / 2.0;
            if let Some(ends) = fits(rows, size, apart) {
                low = size;
                best = Some((size, ends));
            } else {
                high = size;
            }
        }
        best
    };
    let mut best: Option<(f32, Vec<usize>)> = None;
    let most = ROWS.min(count);
    for rows in 1..=most {
        (task.progress)(rows as f32 / (ROWS + 1) as f32)?;
        let low = best.as_ref().map_or(0.0, |(size, _)| *size);
        best = largest(rows, low, 0.0).or(best);
    }
    let (mut limits, mut apart) = (Vec::new(), 0.0);
    if let Some((size, ends)) = &mut best {
        // Somebody can choose another number of rows, unless the birds get much smaller or names touch each other.
        let (usual, smallest, distance) = (ends.len(), KEPT * *size, APART * text);
        let is_fine = |rows: &usize| fits(*rows, smallest, distance).is_some();
        let least = (1..usual).rev().take_while(is_fine).last();
        let most = (usual + 1..=most).take_while(is_fine).last();
        let (least, most) = (least.unwrap_or(usual), most.unwrap_or(usual));
        limits.push((Dial::Rows, [least, most].map(|rows| rows as f32)));
        let own = task.style.dials.count(Dial::Rows);
        let own = own.map(|own| own.clamp(least, most));
        let own = own.filter(|own| *own != usual);
        if let Some(other) = own.and_then(|own| largest(own, smallest, distance)) {
            (*size, *ends) = other;
            apart = distance;
        }
    }
    // Even very small birds may not have room, for example below long names on a narrow canvas.
    let (size, ends) = best.unwrap_or_else(|| {
        let ends = (1..=count).collect();
        (0.02 * room.y / count.max(1) as f32, ends)
    });

    let heights = heights(&cells, &ends, size, text);
    let needed = heights
        .iter()
        .map(|(bird, names)| bird + names)
        .sum::<f32>();
    let spare = ((room.y - needed) / ends.len().max(1) as f32).max(0.0);
    let mut setting = Setting {
        dials: Dials::from_iter([(Dial::Rows, ends.len() as f32)]),
        limits,
        ..Setting::default()
    };
    let mut places = Vec::new();
    let mut y = margin + 0.5 * spare;
    let mut first = 0;
    for (&end, (height, names)) in ends.iter().zip(heights) {
        let row = &cells[first..end];
        first = end;
        // Half of the space above the birds belongs to the names there.
        let above = if setting.rows.is_empty() {
            margin
        } else {
            BELOW * text
        };
        setting
            .rows
            .push([y - (above + 0.5 * spare) / 2.0, y + height]);
        let used = row.iter().map(|cell| cell.wide(size, apart)).sum::<f32>();
        let gap = (room.x - used) / row.len() as f32;
        let mut x = margin + gap / 2.0;
        for cell in row {
            let wide = cell.wide(size, apart);
            let middle = x + wide / 2.0;
            x += wide + gap;
            // Birds stand on a line. Those in flight are above it.
            let bird = task.birds[cell.place.bird];
            let bounds = cell.bounds.map(|p| p * size);
            let up = if bird.about.is_flying() {
                (height - bounds.size().y) / 2.0
            } else {
                0.0
            };
            places.push(Place {
                at: Point::new(middle - bounds.center().x, y + height - up - bounds.bottom),
                size: cell.place.size * size,
                ..cell.place
            });
            let mut line = y + height + (ABOVE + LEADING * 0.8) * text;
            for (words, is_scientific) in &cell.lines {
                setting.captions.push(Caption {
                    text: words.clone(),
                    at: Point::new(middle, line),
                    size: text * if *is_scientific { SMALLER } else { 1.0 },
                    is_scientific: *is_scientific,
                    bird: Some(cell.place.bird),
                    look: Lettering::default(),
                });
                line += LEADING * text;
            }
        }
        y += height + names + spare;
    }
    if setting.captions.is_empty() {
        setting.rows.clear();
    }
    Ok(Arranged {
        center: canvas / 2.0,
        looks: vec![Some(sideways(task)); places.len()],
        places,
        setting,
        ..Arranged::default()
    })
}

impl Cell {
    /// `apart` is the distance to the name beside it.
    fn wide(&self, size: f32, apart: f32) -> f32 {
        (self.bounds.size().x * size).max(self.width + apart)
    }
}

/// All look the same way, as nobody has a place yet.
fn sideways(task: &Task) -> Look {
    match task.look(task.canvas / 2.0, 180.0) {
        Look::At(_) | Look::AwayFrom(_) => Look::Toward(180.0),
        look => look,
    }
}

/// A bird with its caption, which is broken where it would be wider than `long`. The bird isn't longer than `longest`.
fn cell(task: &Task, k: usize, longest: f32, text: f32, long: f32) -> Cell {
    let bird: &Bird = task.birds[k];
    let place = Place::new(k, Point::default(), task.even(HEADS)[k]);
    let aimed = (task.style.aiming()).aim(bird, place, sideways(task), 0.0);
    let mut place = aimed.place;
    let size = place.bounds(bird).size();
    place.size *= (longest / (WIDE * size.x).max(size.y)).min(1.0);

    let names = bird.about.names.as_ref().filter(|_| task.style.has_names);
    let mut names = names.map(captions).unwrap_or_default();
    if text > CRAMPED * TEXT / LONG * long {
        names.truncate(1);
    }
    let scientific = bird.about.names.as_ref().map(|names| &names.scientific);
    let width = |line: &str| Line::new(line, Typeface::Book).width * text;
    let mut lines = Vec::new();
    for name in names {
        let is_scientific = scientific.is_some_and(|scientific| scientific == name);
        let halves = if width(name) > long {
            halves(name)
        } else {
            vec![name]
        };
        lines.extend(
            halves
                .into_iter()
                .map(|half| (half.to_string(), is_scientific)),
        );
    }
    Cell {
        bounds: place.bounds(bird),
        place,
        width: lines
            .iter()
            .map(|(line, _)| width(line))
            .fold(0.0, f32::max),
        lines,
    }
}

/// Breaks a name at the space or hyphen nearest to its middle.
fn halves(name: &str) -> Vec<&str> {
    let ends = name
        .char_indices()
        .filter(|(_, letter)| [' ', '-'].contains(letter));
    let ends = ends.map(|(at, letter)| at + letter.len_utf8());
    let end = ends.min_by_key(|end| end.abs_diff(name.len() - end));
    end.map_or(vec![name], |end| {
        vec![name[..end].trim(), name[end..].trim()]
    })
}

/// The end of each row, so that the rows are filled evenly with things of these widths. `None` if there is no room.
fn breaks(widths: &[f32], rows: usize, room: f32, gap: f32) -> Option<Vec<usize>> {
    let count = widths.len();
    // For each row and each end of it, the least cost and where the row starts.
    let mut least = vec![vec![(f32::INFINITY, 0); count + 1]; rows + 1];
    least[0][0].0 = 0.0;
    for row in 1..=rows {
        for end in 1..=count {
            let mut used = -gap;
            for start in (0..end).rev() {
                used += widths[start] + gap;
                if used > room {
                    break;
                }
                let empty = (room - used) / room;
                let cost = least[row - 1][start].0 + empty * empty;
                if cost < least[row][end].0 {
                    least[row][end] = (cost, start);
                }
            }
        }
    }
    let mut ends = Vec::new();
    let mut end = count;
    for row in (1..=rows).rev() {
        let (cost, start) = least[row][end];
        if cost.is_infinite() {
            return None;
        }
        ends.push(end);
        end = start;
    }
    ends.reverse();
    Some(ends)
}

/// The heights of the birds and of the names in each row.
fn heights(cells: &[Cell], ends: &[usize], size: f32, text: f32) -> Vec<(f32, f32)> {
    let mut first = 0;
    let height = |end: &usize| {
        let row = &cells[first..*end];
        first = *end;
        let birds = row.iter().map(|cell| cell.bounds.size().y * size);
        let lines = row.iter().map(|cell| cell.lines.len()).max().unwrap_or(0) as f32;
        let names = if lines > 0.0 {
            ABOVE + lines * LEADING
        } else {
            0.0
        };
        (birds.fold(0.0, f32::max), (names + BELOW) * text)
    };
    ends.iter().map(height).collect()
}

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};

    use super::*;
    use crate::bird::{About, Names, Part};
    use crate::geometry::Dice;
    use crate::pose::Pose;
    use crate::{arrange, Arrangement, Style};

    /// Two crossed bars, as long and as wide as the dice say, with a head at one end of the first.
    fn odd_bird(dice: &mut Dice) -> Bird {
        let [width, height] = [0, 1].map(|_| dice.between(20.0, 300.0));
        let mut bar = || {
            let line = [0, 1].map(|_| Point::new(dice.roll() * width, dice.roll() * height));
            (line, dice.between(1.0, 40.0))
        };
        let bars = [bar(), bar()];
        let is_in = |p: Point| {
            bars.iter().any(|([a, b], thick)| {
                let line = *b - *a;
                let along = ((p - *a).dot(line) / line.dot(line).max(1e-6)).clamp(0.0, 1.0);
                (p - *a - line * along).length() < *thick
            })
        };
        let pixels = RgbaImage::from_fn(width as u32 + 1, height as u32 + 1, |x, y| {
            let is_in = is_in(Point::new(x as f32, y as f32));
            Rgba([90, 130, 170, if is_in { 255 } else { 0 }])
        });
        let part = |center: Point, radius: f32| Part {
            area: Rect::around([-radius, radius].map(|by| center + Point::new(by, by))),
            confidence: 0.9,
        };
        let head = bars[0].0[0];
        let angle = dice.between(-180.0, 180.0);
        let word = |dice: &mut Dice| "Snowy Plover-".repeat(1 + dice.below(4));
        let about = About {
            head: Some(part(head, 12.0)),
            bill: Some(part(head + Point::toward(angle) * 10.0, 3.0)),
            head_angle: Some(angle),
            pose: (dice.roll() < 0.3).then_some(Pose::Flying),
            names: (dice.roll() < 0.9).then(|| Names {
                english: (dice.roll() < 0.9).then(|| word(dice)),
                scientific: word(dice),
                ..Names::default()
            }),
            ..About::default()
        };
        Bird::new(pixels, about).unwrap()
    }

    /// How deep a bird reaches into a name, in heights of letters.
    fn covered(birds: &[Bird], found: &Arrangement) -> f32 {
        let mut most = 0.0_f32;
        for caption in &found.setting.captions {
            let line = Line::new(&caption.text, Typeface::Book);
            let left = caption.at - Point::new(line.width * caption.size / 2.0, 0.0);
            let name = line.bounds().map(|p| left + p * caption.size);
            for place in &found.places {
                let bird = place.bounds(&birds[place.bird]);
                let across = bird.right.min(name.right) - bird.left.max(name.left);
                let down = bird.bottom.min(name.bottom) - bird.top.max(name.top);
                most = most.max(across.min(down) / caption.size);
            }
        }
        most
    }

    #[test]
    fn no_bird_covers_a_name() {
        let mut dice = Dice::new(3);
        let (mut still, mut turned) = (Vec::new(), Vec::new());
        for round in 0..100 {
            let count = [1, 2, 3, 5, 8, 24][round % 6];
            let birds = Vec::from_iter((0..count).map(|_| odd_bird(&mut dice)));
            let size = [0, 1].map(|_| dice.between(300.0, 2500.0) as u32);
            let style = Style {
                max_turn: [0.0, 8.0, 40.0, 180.0][dice.below(4)],
                spacing: dice.between(-1.0, 1.0),
                may_mirror: dice.roll() < 0.7,
                ..Style::of(crate::Layout::Plate)
            };
            let mut found = arrange(&birds, size, &style, &|_| true).unwrap();
            still.push(covered(&birds, &found));
            let [width, height] = found.size.map(|side| side as f32);
            let at = Point::new(dice.roll() * width, dice.roll() * height);
            found.look(&birds, Look::At(at), &style.aiming());
            turned.push(covered(&birds, &found));
        }
        let most = |all: &[f32]| all.iter().copied().fold(0.0, f32::max);
        assert_eq!([most(&still), most(&turned)], [0.0; 2]);
    }

    #[test]
    fn only_useful_numbers_of_rows_can_be_chosen() {
        let mut dice = Dice::new(11);
        for count in [1, 2, 6, 16, 40] {
            let birds = Vec::from_iter((0..count).map(|_| odd_bird(&mut dice)));
            let with = |rows: Option<usize>| {
                let dials = rows.map(|rows| (Dial::Rows, rows as f32));
                let style = Style {
                    dials: dials.into_iter().collect(),
                    ..Style::of(crate::Layout::Plate)
                };
                arrange(&birds, [1200, 900], &style, &|_| true).unwrap()
            };
            let usual = with(None);
            let number = |found: &Arrangement| found.setting.dials.count(Dial::Rows).unwrap();
            let [(Dial::Rows, limits)] = usual.setting.limits[..] else {
                panic!("the limits are missing");
            };
            let [least, most] = limits.map(|rows| rows as usize);
            assert!((least..=most).contains(&number(&usual)) && most <= count);
            assert_eq!(with(Some(number(&usual))).places, usual.places);
            for rows in 1..=16 {
                let found = with(Some(rows));
                assert_eq!(number(&found), rows.clamp(least, most));
                assert_eq!(found.setting.limits, usual.setting.limits);
                if number(&found) == number(&usual) {
                    continue;
                }
                for (place, other) in birds_of(&found).into_iter().zip(birds_of(&usual)) {
                    assert!(
                        place > 0.499 * other,
                        "a bird shrinks from {other} to {place}"
                    );
                }
                let names = Vec::from_iter(found.setting.captions.iter().map(|name| {
                    let wide = Line::new(&name.text, Typeface::Book).width * name.size;
                    (name, name.at.x - wide / 2.0, name.at.x + wide / 2.0)
                }));
                for (one, _, right) in &names {
                    for (other, left, _) in &names {
                        let is_beside = one.at.y == other.at.y && one.at.x < other.at.x;
                        assert!(!is_beside || left - right > 0.9 * one.size, "names touch");
                    }
                }
            }
        }
    }

    /// The sizes of the birds by their numbers.
    fn birds_of(found: &Arrangement) -> Vec<f32> {
        let mut places = Vec::from_iter(found.places.iter().map(|place| (place.bird, place.size)));
        places.sort_by_key(|(bird, _)| *bird);
        places.into_iter().map(|(_, size)| size).collect()
    }

    #[test]
    fn long_names_are_broken_near_the_middle() {
        assert_eq!(
            halves("Northern Red-billed Hornbill"),
            ["Northern Red-", "billed Hornbill"]
        );
        assert_eq!(halves("Motmot"), ["Motmot"]);
    }
}
