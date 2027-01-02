//! Birds that are drawn instead of photographed, for tests, for measuring speed, for trying a layout
//! without photos, and as silhouettes of birds that are still to come.

use image::{Rgba, RgbaImage};

use crate::bird::{About, Bird, Part};
use crate::geometry::{Dice, Point, Rect};

/// Longest side of the pictures. Birds from photos have about as many pixels on a large canvas.
const SIDE: u32 = 400;
/// The same for a bird of which only the outline matters.
const SMALL: u32 = 120;

/// Different birds with a round body, a head with an eye and a bill, a tail and thin legs. They look
/// up and down like birds in photos, mostly a little down. Every eighth looks into the camera.
pub fn birds(count: usize) -> Vec<Bird> {
    (0..count).map(|number| bird(number, SIDE)).collect()
}

/// The same birds as species of these masses in grams, one after the other. For a mass of 0, nothing is known about the species.
#[cfg(test)]
pub fn of_masses(mut birds: Vec<Bird>, masses: &[f32]) -> Vec<Bird> {
    use crate::traits::{Flight, Gait, Life, Traits};
    let traits = |mass: f32| Traits {
        mass,
        wing: 100.0,
        company: 0.0,
        life: Life::Percher,
        gait: Gait::Hops,
        flight: Flight::Flaps,
        is_nocturnal: false,
        diet: None,
        foraging: None,
        habitat: None,
        migration: None,
    };
    for (bird, mass) in birds.iter_mut().zip(masses.iter().cycle()) {
        bird.about.names = Some(crate::bird::Names {
            scientific: "Avis".into(),
            traits: (*mass > 0.0).then(|| traits(*mass)),
            ..Default::default()
        });
    }
    birds
}

/// One of these birds for the place of one that is still to come. It has few pixels, so it is made quickly.
pub fn stand_in(number: u32) -> Bird {
    let mut bird = bird(number as usize, SMALL);
    bird.is_stand_in = true;
    bird
}

fn bird(number: usize, pixels: u32) -> Bird {
    let mut dice = Dice::new(number as u64);
    let side = pixels as f32;
    let scaled = |x: f32, y: f32| Point::new(x, y) * side;
    let looks_right = dice.roll() < 0.5;
    // In fractions of the side, for a bird that looks right. Up is negative.
    let body = scaled(0.5, 0.55);
    let (long, thick) = (dice.between(0.2, 0.28), dice.between(0.13, 0.18));
    let lean = dice.between(-50.0, 10.0);
    let along = Point::toward(lean);
    let neck = body + along * (long * side);
    let head_radius = dice.between(0.09, 0.13) * side;
    let head = neck + Point::toward(lean - 20.0) * (head_radius * 0.6);
    let angle = dice.between(-35.0, 70.0);
    let bill_length = dice.between(0.05, 0.14) * side;
    let tip = head + Point::toward(angle) * (head_radius + bill_length);
    let tail = body - along * (dice.between(0.35, 0.55) * side);
    let sees_us = number % 8 == 5;

    let plumage = [0, 1, 2].map(|_| dice.between(40.0, 230.0));
    let distance_to_line = |p: Point, a: Point, b: Point| {
        let line = b - a;
        let along = ((p - a).dot(line) / line.dot(line)).clamp(0.0, 1.0);
        ((p - a - line * along).length(), along)
    };
    let color_at = |p: Point| -> Option<[f32; 3]> {
        let shade = |times: f32| plumage.map(|value| (value * times).min(255.0));
        let from_head = (p - head).length();
        let eyes = if sees_us { [-0.4, 0.4] } else { [0.25, 0.25] };
        let is_eye = |x: &f32| {
            let eye = head + Point::new(x * head_radius, -0.2 * head_radius);
            (p - eye).length() < 0.16 * head_radius
        };
        if from_head < head_radius && eyes.iter().any(is_eye) {
            return Some([15.0; 3]);
        }
        let (off, part) = distance_to_line(p, head, tip);
        if !sees_us && from_head > head_radius * 0.9 && off < 0.35 * head_radius * (1.0 - part) {
            return Some([240.0, 170.0, 60.0]);
        }
        if from_head < head_radius {
            return Some(shade(1.15));
        }
        let from_body = p - body;
        let across = Point::new(-along.y, along.x);
        let oval = Point::new(
            from_body.dot(along) / long / side,
            from_body.dot(across) / thick / side,
        );
        if oval.length() < 1.0 {
            return Some(shade(1.0 - 0.3 * from_body.y / thick / side));
        }
        if distance_to_line(p, body, tail).0 < 0.035 * side {
            return Some(shade(0.7));
        }
        let legs = [-0.03, 0.05].map(|x| body + scaled(x, 0.0));
        let is_leg = |hip: &Point| {
            let foot = *hip + Point::new(0.0, thick * side + 0.12 * side);
            distance_to_line(p, *hip, foot).0 < 0.008 * side
        };
        (legs.iter().any(is_leg)).then_some([90.0, 70.0, 60.0])
    };
    let mirrored = |p: Point| {
        if looks_right {
            p
        } else {
            Point::new(side - p.x, p.y)
        }
    };
    let pixels = RgbaImage::from_fn(pixels, pixels, |x, y| {
        // Four samples per pixel give soft edges.
        let samples = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];
        let color = |(dx, dy)| color_at(mirrored(Point::new(x as f32 + dx, y as f32 + dy)));
        let seen = Vec::from_iter(samples.into_iter().filter_map(color));
        let mean = |k: usize| seen.iter().map(|c| c[k]).sum::<f32>() / seen.len().max(1) as f32;
        Rgba([mean(0), mean(1), mean(2), seen.len() as f32 * 63.75].map(|v| v as u8))
    });

    let part = |center: Point, radius: f32| Part {
        area: Rect {
            left: center.x - radius,
            top: center.y - radius,
            right: center.x + radius,
            bottom: center.y + radius,
        },
        confidence: 0.9,
    };
    let eye = |x: f32| {
        let eye = head + Point::new(x * head_radius, -0.2 * head_radius);
        part(mirrored(eye), 0.16 * head_radius)
    };
    let bill = head + Point::toward(angle) * (head_radius + bill_length / 2.0);
    let turned = |angle: f32| if looks_right { angle } else { 180.0 - angle };
    let about = About {
        head: Some(part(mirrored(head), head_radius)),
        eyes: if sees_us {
            vec![eye(-0.4), eye(0.4)]
        } else {
            vec![eye(0.25)]
        },
        bill: (!sees_us).then(|| part(mirrored(bill), bill_length / 2.0)),
        head_angle: Some(turned(angle)),
        body_angle: Some(turned(lean)),
        ..About::default()
    };
    Bird::new(pixels, about).expect("a drawn bird is visible")
}

/// A disc without a head.
pub fn disc(radius: f32) -> Bird {
    let side = 2.0 * radius + 4.0;
    let pixels = RgbaImage::from_fn(side as u32, side as u32, |x, y| {
        let from_center = Point::new(x as f32 + 0.5, y as f32 + 0.5) - Point::new(side, side) / 2.0;
        let is_in = from_center.length() < radius;
        Rgba([90, 130, 170, if is_in { 255 } else { 0 }])
    });
    Bird::new(pixels, About::default()).expect("a disc is visible")
}
