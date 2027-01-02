//! Birds in rows, like a school class in a photo, with their names on the mat below.
//!
//! The heads are on a lattice. Who goes where is an assignment problem, and then those whose faces are
//! hidden rise until they can be seen.

use anyhow::Result;

use super::crowd::{Front, Stamp};
use super::{Arranged, Task};
use crate::aim::Look;
use crate::bird::Bird;
use crate::geometry::{median, Dice, Point, Rect};
use crate::place::Place;
use crate::reason::{Reason, Source};
use crate::seats::assign;
use crate::setting::{Caption, Lettering, Setting};
use crate::text::{captions, Line};
use crate::typeface::Typeface;
use crate::{Dial, Dials, Gaze};

/// How much heads count for the sizes of the birds, and their size, as a fraction of the distance
/// between two heads in a row.
const HEADS: f32 = 0.8;
const FILLED: f32 = 0.7;
/// The most that a bird is wide, in distances between two heads.
const WIDEST: f32 = 2.4;
/// The space above the heads of the last row and below those of the first, and that between two rows, in
/// distances between two heads in a row.
const ABOVE: f32 = 0.72;
const BELOW: f32 = 0.55;
const RISE: f32 = 0.8;
/// Cells per distance between two heads.
const CELLS: f32 = 26.0;
/// Up to how much of a face may be hidden, and how far a bird may rise, in distances between heads.
const HIDDEN: f32 = 0.02;
const RAISED: f32 = 0.5;
/// The space above a head that would be cut off without it, in sizes of the head.
const ABOVE_HEAD: f32 = 0.3;
/// In a number of rows that somebody has chosen, birds have at least this fraction of their usual size.
const KEPT: f32 = 0.5;
/// And they take up at least this fraction of the width of the photo.
const NARROWEST: f32 = 0.22;

/// The mat at the sides and at the top, as fractions of the width and the height of the canvas.
const MAT: [f32; 2] = [0.05, 0.06];
/// The height of the letters, as a fraction of the shorter side of the canvas, for few and for many
/// birds, and the distance between two lines.
const TEXT: [f32; 2] = [0.0225, 0.0165];
const LEADING: f32 = 1.35;
/// The most of the canvas's width that a line takes up, and the most of its height for all.
const WIDTH: f32 = 0.86;
const LONGEST: f32 = 0.4;
const NOBODY: &str = "unidentified";

pub(crate) fn arrange(task: &Task) -> Result<Arranged> {
    let canvas = task.canvas;
    let count = task.birds.len();
    let has_names = task.style.has_names && task.birds.iter().any(|bird| name(bird).is_some());
    let whole = Rect {
        left: 0.0,
        top: 0.0,
        right: canvas.x,
        bottom: canvas.y,
    };
    // The names need about as much room wherever everybody stands, and the photo gets the rest.
    let many = ((count as f32 - 16.0) / 24.0).clamp(0.0, 1.0);
    let largest = (TEXT[0] + (TEXT[1] - TEXT[0]) * many) * canvas.x.min(canvas.y);
    let anybody = Vec::from_iter(0..count);
    let framed = |rows: &[usize]| {
        let mut size = largest;
        loop {
            let lines = caption(task, rows, &anybody, size).len() as f32;
            let needed = (lines + 1.5) * LEADING * size;
            if needed < LONGEST * canvas.y || size < 1.0 {
                let photo = Rect {
                    left: MAT[0] * canvas.x,
                    top: MAT[1] * canvas.y,
                    right: (1.0 - MAT[0]) * canvas.x,
                    bottom: canvas.y - needed,
                };
                return (photo, size);
            }
            size *= 0.9;
        }
    };
    let (mut photo, mut size) = (whole, 0.0);
    let mut rows = rows(count, photo.size(), None);
    if has_names {
        (photo, size) = framed(&rows);
        rows = self::rows(count, photo.size(), None);
    }
    // Somebody can choose another number of rows, unless the birds get much smaller or stand in a narrow tower. A single row
    // is a picture of its own.
    let usual = rows.len();
    let least = KEPT * step(&rows, photo.size());
    let is_fine = |number: &usize| {
        let rows = self::rows(count, photo.size(), Some(*number));
        let step = step(&rows, photo.size());
        let widest = rows.iter().copied().max().unwrap_or(1) as f32;
        step >= least && widest * step >= NARROWEST * photo.size().x
    };
    let most = (usual + 1..=count).take_while(is_fine).last();
    let most = most.unwrap_or(usual);
    let limits = vec![(Dial::Rows, [1.0, most as f32])];
    let own = task.style.dials.count(Dial::Rows);
    let own = own.map(|own| own.clamp(1, most));
    if let Some(own) = own.filter(|own| *own != usual) {
        rows = self::rows(count, photo.size(), Some(own));
        if has_names {
            (photo, size) = framed(&rows);
        }
    }
    let highest = photo.top;
    if has_names {
        // A few birds need less height.
        let Point { x: wide, y: high } = photo.size();
        let step = wide / (rows[0] as f32 + 0.35);
        let needed = step * (ABOVE + BELOW + RISE * (rows.len() - 1) as f32) * 1.1;
        let empty = (high - needed).max(0.0);
        photo.top += 0.45 * empty;
        photo.bottom -= 0.55 * empty;
    }
    let Seated {
        mut places,
        seats,
        looks,
        reasons,
    } = seated(task, &rows, photo)?;
    whole_heads(task, &mut places, &mut photo, highest);
    let mut setting = Setting {
        dials: Dials::from_iter([(Dial::Rows, rows.len() as f32)]),
        limits,
        ..Setting::default()
    };
    if has_names {
        setting.mat = Some(photo);
        // Now that everybody has a seat, the lines may break elsewhere.
        let room = canvas.y - photo.bottom;
        let mut lines = caption(task, &rows, &seats, size);
        while (lines.len() as f32 + 1.4) * LEADING * size > room && size > 1.0 {
            size *= 0.97;
            lines = caption(task, &rows, &seats, size);
        }
        let first = photo.bottom + (1.6 * LEADING - 0.4) * size;
        setting
            .captions
            .extend(lines.into_iter().enumerate().map(|(k, text)| Caption {
                text,
                at: Point::new(canvas.x / 2.0, first + k as f32 * LEADING * size),
                size,
                is_scientific: false,
                bird: None,
                look: Lettering::default(),
            }));
    }
    Ok(Arranged {
        places,
        center: photo.center(),
        setting,
        looks,
        reasons,
    })
}

/// How many birds stand in each row, from the back, for a photo of this size. Rows differ by one bird if
/// possible, so that the heads of one are between those of the next.
fn rows(count: usize, photo: Point, own: Option<usize>) -> Vec<usize> {
    let shape = |rows: &usize| {
        let step = photo.x / count.div_ceil(*rows) as f32;
        let needed = step * (ABOVE + BELOW + RISE * (rows - 1) as f32);
        (photo.y / needed).max(needed / photo.y)
    };
    let best = |a: &usize, b: &usize| shape(a).total_cmp(&shape(b));
    let best = (1..=count.max(1)).min_by(best).unwrap_or(1);
    let rows = own.map_or(best, |own| own.clamp(1, count.max(1)));
    let mut counts = vec![count / rows; rows];
    // First those between the others get one more, the second row from the front first.
    let order = (0..rows).rev().skip(1).step_by(2);
    let order = order.chain((0..rows).rev().step_by(2));
    order.take(count % rows).for_each(|row| counts[row] += 1);
    counts
}

/// The distance between two heads in a row, for rows with so many birds in a photo of this size.
fn step(rows: &[usize], photo: Point) -> f32 {
    let widest = rows.iter().copied().max().unwrap_or(1) as f32;
    let behind = (rows.len() - 1) as f32;
    (photo.x / (widest + 0.35)).min(photo.y / (ABOVE + BELOW + 0.5 * behind))
}

/// Who has risen to be seen may be too high for the photo. It gets higher, up to `highest`, and if that is not enough,
/// everybody gets smaller, so that no head is cut off.
fn whole_heads(task: &Task, places: &mut [Place], photo: &mut Rect, highest: f32) {
    // The top of each head, and the same with some space above it.
    let tops = places.iter().map(|place| {
        let (bird, frame) = (task.birds[place.bird], place.frame());
        let face = bird.face.iter().map(|p| frame.to_canvas(*p).y);
        let top = face.reduce(f32::min);
        let top = top.unwrap_or_else(|| place.bounds(bird).top);
        let head = bird.head.map_or(0.0, |(_, size)| size * place.size);
        [top, top - ABOVE_HEAD * head]
    });
    let tops = tops.reduce(|a, b| [0, 1].map(|k| a[k].min(b[k])));
    let Some([_, needed]) = tops.filter(|[top, _]| *top < photo.top) else {
        return;
    };
    photo.top = needed.max(highest);
    let foot = Point::new(photo.center().x, photo.bottom);
    let smaller = (photo.bottom - photo.top) / (photo.bottom - needed);
    if smaller < 1.0 {
        for place in places {
            place.at = foot + (place.at - foot) * smaller;
            place.size *= smaller;
        }
    }
}

struct Seated {
    /// From back to front, and where the birds there should look.
    places: Vec<Place>,
    looks: Vec<Option<Look>>,
    /// The bird in each seat, row by row from the back.
    seats: Vec<usize>,
    /// Why some of them have their seats.
    reasons: Vec<(usize, Reason)>,
}

/// Why a bird has its seat, for what counts in the costs of [`seated`]. `row` is counted from the back, of so many, and `aside` is 0
/// in the middle and 1 at the sides.
fn why_there(bird: &Bird, row: usize, rows: usize, aside: f32) -> Option<Reason> {
    /// How much of the length of its body one sees in its height.
    const UPRIGHT: f32 = 0.8;
    const LEVEL: f32 = 0.5;
    const MIDDLE: f32 = 0.35;
    let (is_back, is_front) = (rows > 1 && row == 0, row + 1 == rows);
    if bird.looks_at_us() && is_front && (rows > 1 || aside < MIDDLE) {
        let so = match (aside < MIDDLE, rows) {
            (true, 1) => "In the middle",
            (true, _) => "In the middle of the front row",
            (false, _) => "In the front row",
        };
        let reason = Reason::new("Looks at the camera", Source::Photo, so);
        return Some(reason.because("it looks at the camera in your photo"));
    }
    let upright = Point::toward(bird.about.body_angle?).y.abs();
    if is_back && upright > UPRIGHT {
        let reason = Reason::new("Holds its body upright", Source::Photo, "In the back row");
        return Some(reason.because("it holds its body upright"));
    }
    (is_front && rows > 1 && upright < LEVEL).then(|| {
        let reason = Reason::new("Holds its body level", Source::Photo, "In the front row");
        reason.because("it holds its body level, and others would hide it")
    })
}

fn seated(task: &Task, rows: &[usize], photo: Rect) -> Result<Seated> {
    let behind = (rows.len() - 1) as f32;
    let Point { x: wide, y: high } = photo.size();
    let step = step(rows, photo.size());
    let rise = if behind > 0.0 {
        ((high - (ABOVE + BELOW) * step) / behind).min(1.3 * step)
    } else {
        0.0
    };
    let middle = photo.center().x;
    let mut seats = Vec::new();
    for (row, &count) in rows.iter().enumerate() {
        // Rows with equally many birds are shifted, so that nobody stands right behind another.
        let evens = rows[row..].windows(2).take_while(|pair| pair[0] == pair[1]);
        let is_odd = (rows.len() - row) % 2 == 1;
        let shift = if evens.count() == 0 && (row == 0 || rows[row - 1] != count) {
            0.0
        } else if is_odd {
            0.25
        } else {
            -0.25
        };
        let y = photo.bottom - BELOW * step - (rows.len() - 1 - row) as f32 * rise;
        for k in 0..count {
            let aside = k as f32 - (count as f32 - 1.0) / 2.0 + shift;
            seats.push((row, Point::new(middle + aside * step, y)));
        }
    }

    let mut even = task.even(HEADS);
    let head = |k: usize| task.birds[k].head.map_or(0.5, |(_, size)| size) * even[k];
    let usual = median((0..even.len()).map(head)).unwrap_or(1.0);
    let size = FILLED * step / usual;
    // Open wings and long tails would hide the others.
    for (even, bird) in even.iter_mut().zip(&task.birds) {
        let bounds = Rect::around(bird.outline.extremes.iter().copied());
        *even = even.min(WIDEST * step / (bounds.size().x * size));
    }
    let aiming = task.style.aiming();
    let toward = |x: f32| match task.style.gaze {
        Gaze::AsPhotographed => None,
        Gaze::In | Gaze::Around => Some(if x > middle { 180.0 } else { 0.0 }),
        Gaze::Out => Some(if x > middle { 0.0 } else { 180.0 }),
        Gaze::Left => Some(180.0),
        Gaze::Right | Gaze::OneWay => Some(0.0),
        Gaze::At(p) => Some(if x > p.x * task.canvas.x { 180.0 } else { 0.0 }),
    };
    let mut dice = Dice::new(task.style.seed);
    let cost = |&(row, at): &(usize, Point)| {
        let front = row as f32 / behind.max(1.0);
        let aside = 2.0 * (at.x - middle).abs() / wide;
        let mut cost = |(k, bird): (usize, &&Bird)| {
            let bounds = Rect::around(bird.outline.extremes.iter().map(|p| *p * (even[k] * size)));
            let below = bounds.bottom - bird.head.map_or(0.0, |(head, _)| head.y * even[k] * size);
            let mut cost = dice.between(0.0, 0.15);
            cost += toward(at.x).map_or(0.0, |to| aiming.misfit(bird, to).sqrt() / 45.0);
            // Who looks at us belongs in the middle of the first row, upright birds at the back, and long
            // ones in front.
            if bird.looks_at_us() {
                cost += 2.0 * aside + 1.0 - front;
            } else if bird.hides_face() {
                cost += 0.5 * front;
            }
            let body = bird.about.body_angle.unwrap_or(-45.0);
            let upright = Point::toward(body).y.abs();
            cost += 0.72 * upright * front + (1.0 - upright) * (1.0 - front);
            cost += 0.5 * (bounds.size().x / step - 1.8).max(0.0) * (1.0 - front);
            // The row in front has to hide the feet.
            if row + 1 < rows.len() {
                cost += 0.8 * ((rise - below) / step + 0.3).max(0.0);
            } else if bird.is_cut[3] {
                cost += 2.0 * ((photo.bottom - at.y - below) / step).max(0.0);
            }
            cost
        };
        Vec::from_iter(task.birds.iter().enumerate().map(&mut cost))
    };
    let costs = Vec::from_iter(seats.iter().map(cost));
    let seated = assign(&costs);

    // From the front to the back. In a row, those at the sides cover the tails of their neighbors if they
    // look inward.
    let mut order = Vec::from_iter(0..seats.len());
    let outward = |seat: usize| (seats[seat].1.x - middle).abs();
    let is_in = matches!(task.style.gaze, Gaze::In | Gaze::At(_) | Gaze::Around);
    order.sort_by(|&a, &b| {
        let aside = outward(b).total_cmp(&outward(a));
        let aside = if is_in { aside } else { aside.reverse() };
        seats[b].0.cmp(&seats[a].0).then(aside)
    });
    let cell = step / CELLS;
    let origin = Point::new(middle, photo.bottom);
    let mut front = Front::new(0.7 * wide / cell, 1.3 * high / cell);
    let (mut places, mut looks, mut reasons) = (Vec::new(), Vec::new(), Vec::new());
    for (done, &seat) in order.iter().enumerate() {
        (task.progress)(done as f32 / order.len() as f32)?;
        let (k, at) = (seated[seat], seats[seat].1);
        let bird = task.birds[k];
        let mut place = Place::new(k, Point::default(), even[k] * size);
        let look = toward(at.x).map(Look::Toward);
        if let Some(look) = look {
            place = aiming.aim(bird, place, look, 0.0).place;
        }
        looks.push(look);
        let aside = 2.0 * (at.x - middle).abs() / wide;
        let why = why_there(bird, seats[seat].0, rows.len(), aside);
        reasons.extend(why.map(|why| (k, why)));
        let small = Place {
            size: place.size / cell,
            ..place
        };
        let stamp = Stamp::new(bird, small);
        let from = (at - origin) / cell - stamp.head.0;
        let from = [from.x.round() as i32, from.y.round() as i32];
        let mut best = (f32::INFINITY, from);
        for up in 0..=(RAISED * CELLS) as i32 {
            for aside in [0, -up / 2, up / 2] {
                let at = [from[0] + aside, from[1] - up];
                let hidden = front.hidden(&stamp.face, at);
                let cost = 6.0 * hidden + 0.8 * up as f32 / CELLS;
                if cost < best.0 - 1e-6 {
                    best = (cost, at);
                }
            }
            if best.0 < 6.0 * HIDDEN + 0.8 * up as f32 / CELLS {
                break;
            }
        }
        let (_, at) = best;
        front.cover(&stamp, at);
        place.at = origin + Point::new(at[0] as f32, at[1] as f32) * cell;
        places.push(place);
    }
    places.reverse();
    looks.reverse();
    Ok(Seated {
        places,
        looks,
        seats: seated,
        reasons,
    })
}

/// The lines that name everybody, row by row. `seats` has the birds row by row from the back.
fn caption(task: &Task, rows: &[usize], seats: &[usize], size: f32) -> Vec<String> {
    let widest = WIDTH * task.canvas.x / size;
    let name_of = |k: &usize| name(task.birds[*k]).unwrap_or(NOBODY);
    // Names of groups, such as "Gulls, Terns, and Skimmers", have commas.
    let has_commas = seats.iter().any(|k| name_of(k).contains(','));
    let between = if has_commas { "; " } else { ", " };
    let mut lines = Vec::new();
    let mut seats = seats.iter();
    for (k, count) in rows.iter().enumerate() {
        let names = seats.by_ref().take(*count).map(name_of);
        let names = Vec::from_iter(names).join(between);
        let text = match row_name(rows.len() - 1 - k, rows.len()) {
            Some(row) => format!("{row}, from left: {names}."),
            None => format!("From left: {names}."),
        };
        lines.extend(wrapped(&text, widest));
    }
    lines
}

/// The name of a row, counted from the front.
fn row_name(number: usize, rows: usize) -> Option<String> {
    Some(match number {
        _ if rows == 1 => return None,
        0 => "Front row".to_string(),
        k if k + 1 == rows => "Back row".to_string(),
        1 if rows == 3 => "Middle row".to_string(),
        1 => "Second row".to_string(),
        2 => "Third row".to_string(),
        k => format!("Row {}", k + 1),
    })
}

fn name(bird: &Bird) -> Option<&str> {
    let names = bird.about.names.as_ref()?;
    captions(names).first().copied()
}

/// Breaks a text between words into lines that are at most this wide, in heights of the letters.
fn wrapped(text: &str, widest: f32) -> Vec<String> {
    let mut lines = vec![String::new()];
    for word in text.split_whitespace() {
        let line = lines.last_mut().expect("there is a line");
        let longer = if line.is_empty() {
            word.to_string()
        } else {
            format!("{line} {word}")
        };
        if line.is_empty() || Line::new(&longer, Typeface::Book).width <= widest {
            *line = longer;
        } else {
            lines.push(word.to_string());
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bird::Names;
    use crate::{arrange, made_up, Layout, Style};

    #[test]
    fn no_number_of_rows_cuts_off_a_head() {
        let mut birds = made_up::birds(60);
        for (k, bird) in birds.iter_mut().enumerate() {
            bird.about.names = Some(Names {
                english: Some(format!("{} Plover", "Red-capped ".repeat(k % 3))),
                ..Names::default()
            });
        }
        for (count, size, has_names) in [
            (2, [900, 600], false),
            (16, [900, 675], true),
            (16, [600, 900], false),
            (60, [900, 600], false),
            (60, [1200, 500], false),
        ] {
            for number in 0..=16 {
                let dials = [(Dial::Rows, number as f32)];
                let style = Style {
                    dials: dials.into_iter().filter(|_| number > 0).collect(),
                    has_names,
                    ..Style::of(Layout::Class)
                };
                let found = arrange(&birds[..count], size, &style, &|_| true).unwrap();
                let top = found.setting.mat.map_or(0.0, |mat| mat.top);
                for place in &found.places {
                    let frame = place.frame();
                    let face = birds[place.bird].face.iter();
                    let highest = face.map(|p| frame.to_canvas(*p).y).fold(f32::MAX, f32::min);
                    let what = format!("{count} birds in {number} rows at {size:?}");
                    assert!(highest >= top, "{what}: {highest} is above {top}");
                }
            }
        }
    }

    #[test]
    fn rows_are_filled_evenly() {
        let photo = Point::new(1620.0, 830.0);
        assert_eq!(rows(1, photo, None), [1]);
        assert_eq!(rows(16, photo, None), [5, 6, 5]);
        assert_eq!(rows(16, photo, Some(2)), [8, 8]);
        assert_eq!(rows(3, photo, Some(9)), [1, 1, 1]);
        for count in 1..120 {
            let rows = rows(count, photo, None);
            assert_eq!(rows.iter().sum::<usize>(), count);
            let (least, most) = (rows.iter().min(), rows.iter().max());
            assert!(most.unwrap() - least.unwrap() <= 1, "{rows:?}");
        }
    }

    #[test]
    fn long_captions_are_broken_between_words() {
        let lines = wrapped("Great Tit, Blue Tit, Coal Tit", 6.0);
        assert!(lines.len() > 1);
        assert_eq!(lines.join(" "), "Great Tit, Blue Tit, Coal Tit");
        assert_eq!(wrapped("Supercalifragilistic", 1.0).len(), 1);
    }
}
