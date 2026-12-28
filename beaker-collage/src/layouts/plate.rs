//! Each bird by itself with its name, like a page of a field guide.
//!
//! The birds are in rows, sorted by their order in the field guide if that is known, and otherwise by
//! size. The breaks between rows are chosen so that all rows are filled about equally.

use anyhow::Result;

use super::{Arranged, Task};
use crate::bird::Bird;
use crate::geometry::{Point, Rect};
use crate::place::Place;
use crate::setting::{Caption, Setting};
use crate::text::{captions, Line, Weight};
use crate::Look;

/// How much heads count for the sizes of the birds.
const HEADS: f32 = 0.55;
/// Birds with long tails or open wings get smaller, so that none is larger than this, in sizes. Width
/// matters a little less than height.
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
    let mut cells = Vec::from_iter((0..count).map(|k| cell(task, k, text, LONG * square)));
    cells.sort_by(|a, b| {
        let order = |cell: &Cell| task.birds[cell.place.bird].about.order.unwrap_or(u32::MAX);
        let size = |cell: &Cell| cell.bounds.side() * cell.place.size;
        order(a).cmp(&order(b)).then(size(b).total_cmp(&size(a)))
    });
    let margin = MARGIN * short;
    let room = canvas - Point::new(margin, margin) * 2.0;
    let gap = task.style.spacing.max(0.0);

    // For each number of rows the largest size at which they have room.
    let mut best: Option<(f32, Vec<usize>)> = None;
    for rows in 1..=ROWS.min(count) {
        (task.progress)(rows as f32 / (ROWS + 1) as f32)?;
        let (mut low, mut high) = (best.as_ref().map_or(0.0, |(size, _)| *size), short);
        for _ in 0..16 {
            let size = (low + high) / 2.0;
            let ends = breaks(&cells, rows, size, room.x, gap);
            let ends = ends.filter(|ends| {
                heights(&cells, ends, size, text)
                    .iter()
                    .map(|(bird, names)| bird + names)
                    .sum::<f32>()
                    <= room.y
            });
            if let Some(ends) = ends {
                low = size;
                best = Some((size, ends));
            } else {
                high = size;
            }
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
    let mut setting = Setting::default();
    let mut places = Vec::new();
    let mut y = margin + 0.5 * spare;
    let mut first = 0;
    for (&end, (height, names)) in ends.iter().zip(heights) {
        let row = &cells[first..end];
        first = end;
        let used = row.iter().map(|cell| cell.wide(size)).sum::<f32>();
        let gap = (room.x - used) / row.len() as f32;
        let mut x = margin + gap / 2.0;
        for cell in row {
            let wide = cell.wide(size);
            let middle = x + wide / 2.0;
            x += wide + gap;
            // Birds stand on a line. Those in flight are above it.
            let bird = task.birds[cell.place.bird];
            let bounds = cell.bounds.map(|p| p * size);
            let is_flying = bird.about.is_flying == Some(true);
            let up = if is_flying {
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
                });
                line += LEADING * text;
            }
        }
        y += height + names + spare;
    }
    Ok((places, canvas / 2.0, setting))
}

impl Cell {
    fn wide(&self, size: f32) -> f32 {
        (self.bounds.size().x * size).max(self.width)
    }
}

/// A bird with its caption, which is broken where it would be wider than `long`.
fn cell(task: &Task, k: usize, text: f32, long: f32) -> Cell {
    let bird: &Bird = task.birds[k];
    let place = Place::new(k, Point::default(), task.even(HEADS)[k]);
    let look = match task.look(task.canvas / 2.0, 180.0) {
        // All look the same way, as nobody has a place yet.
        Look::At(_) | Look::AwayFrom(_) => Look::Toward(180.0),
        look => look,
    };
    let mut place = task.style.aiming().aim(bird, place, look, 0.0).place;
    let size = place.bounds(bird).size();
    place.size *= (LONGEST / (WIDE * size.x).max(size.y)).min(1.0);

    let names = bird.about.names.as_ref().filter(|_| task.style.has_names);
    let mut names = names.map(captions).unwrap_or_default();
    if text > CRAMPED * TEXT / LONG * long {
        names.truncate(1);
    }
    let scientific = bird.about.names.as_ref().map(|names| &names.scientific);
    let width = |line: &str| Line::new(line, Weight::Caption).width * text;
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

/// The end of each row, so that the rows are filled evenly at this size. `None` if there is no room.
fn breaks(cells: &[Cell], rows: usize, size: f32, room: f32, gap: f32) -> Option<Vec<usize>> {
    let count = cells.len();
    let widths = Vec::from_iter(cells.iter().map(|cell| cell.wide(size)));
    // For each row and each end of it, the least cost and where the row starts.
    let mut least = vec![vec![(f32::INFINITY, 0); count + 1]; rows + 1];
    least[0][0].0 = 0.0;
    for row in 1..=rows {
        for end in 1..=count {
            let mut used = -gap * size;
            for start in (0..end).rev() {
                used += widths[start] + gap * size;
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
    use super::*;

    #[test]
    fn long_names_are_broken_near_the_middle() {
        assert_eq!(
            halves("Northern Red-billed Hornbill"),
            ["Northern Red-", "billed Hornbill"]
        );
        assert_eq!(halves("Motmot"), ["Motmot"]);
    }
}
