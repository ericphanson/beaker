//! Lines as vector graphics.

use std::fmt::Write;

use super::lines::corners;
use super::{Line, Printed, Technique};
use crate::geometry::Point;

pub(super) fn svg(printed: &Printed) -> String {
    let (width, height) = printed.picture.dimensions();
    let mut text = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {width} {height}\" \
         width=\"{width}\" height=\"{height}\">\n<rect width=\"{width}\" height=\"{height}\" \
         fill=\"{}\"/>\n",
        hex(printed.paper)
    );
    for line in &printed.lines {
        let color = hex(line.color);
        text += &match printed.technique {
            Technique::Lines => {
                let width = line.points.first().map_or(0.0, |(_, radius)| 2.0 * radius);
                format!(
                    "<path fill=\"none\" stroke=\"{color}\" stroke-width=\"{width:.2}\" \
                     stroke-linejoin=\"round\" stroke-linecap=\"round\" d=\"{}\"/>\n",
                    stroke(line)
                )
            }
            // Inks are transparent, so that their colors mix where lines overlap.
            _ => format!(
                "<path style=\"mix-blend-mode:multiply\" fill=\"{color}\" d=\"{}\"/>\n",
                outline(line)
            ),
        };
    }
    text + "</svg>\n"
}

pub(crate) fn hex([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}

fn add(path: &mut String, command: &str, points: &[Point]) {
    *path += command;
    for (k, Point { x, y }) in points.iter().enumerate() {
        let space = if k == 0 { "" } else { " " };
        write!(path, "{space}{x:.1} {y:.1}").expect("a string takes everything");
    }
}

/// The middle of a line of even width, with round corners.
fn stroke(line: &Line) -> String {
    let mut path = String::new();
    if let (Some((first, _)), Some((last, _))) = (line.points.first(), line.points.last()) {
        add(&mut path, "M", &[*first]);
        for [start, corner, end] in corners(&line.points) {
            add(&mut path, "L", &[start]);
            add(&mut path, "Q", &[corner, end]);
        }
        add(&mut path, "L", &[*last]);
    }
    path
}

/// Both sides of a line whose width changes.
fn outline(line: &Line) -> String {
    /// Steps of the line between two points of the outline.
    const EVERY: usize = 3;
    let points = Vec::from_iter(line.points.iter().step_by(EVERY));
    let side = |k: usize, side: f32| {
        let (before, _) = points[k.saturating_sub(1)];
        let (after, _) = points[(k + 1).min(points.len() - 1)];
        let along = (*after - *before).unit();
        let (at, radius) = points[k];
        *at + Point::new(-along.y, along.x) * (side * radius)
    };
    let mut path = String::new();
    let there = (0..points.len()).map(|k| (k, 1.0));
    let back = (0..points.len()).rev().map(|k| (k, -1.0));
    for (k, (point, way)) in there.chain(back).enumerate() {
        add(
            &mut path,
            if k == 0 { "M" } else { "L" },
            &[side(point, way)],
        );
    }
    path + "Z"
}
