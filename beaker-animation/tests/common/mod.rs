//! Birds that are drawn, with joints at known places.

use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::{Rgba, RgbaImage};
use beaker_collage::joints::{Joints, Mark};
use beaker_collage::{About, Bird, Part};

pub fn mark(x: f32, y: f32) -> Mark {
    Mark {
        at: Point::new(x, y),
        seen: 1.0,
        sure: 0.9,
    }
}

/// The bird with joints at these places of its picture.
pub fn with_joints(bird: &Bird, change: impl Fn(&mut Joints)) -> Bird {
    let mut bird = bird.clone();
    let mut joints = Joints::default();
    change(&mut joints);
    bird.about.joints = Some(joints);
    bird
}

/// A wader on two long legs.
pub fn wader() -> (Bird, Joints) {
    let is_in = |x: f32, y: f32| {
        let body = ((x - 200.0) / 110.0).powi(2) + ((y - 120.0) / 60.0).powi(2) < 1.0;
        let head = (x - 320.0).powi(2) + (y - 60.0).powi(2) < 30.0 * 30.0;
        let tail = (40.0..110.0).contains(&x) && (110.0..135.0).contains(&y);
        let legs = [180.0, 230.0].map(|leg| (x - leg).abs() < 7.0 && (120.0..350.0).contains(&y));
        body || head || tail || legs.contains(&true)
    };
    let color = |x, y| Rgba([90, 80, 70, if is_in(x as f32, y as f32) { 255 } else { 0 }]);
    let part = |left, top, right, bottom| Part {
        area: Rect {
            left,
            top,
            right,
            bottom,
        },
        confidence: 0.9,
    };
    let about = About {
        head: Some(part(290.0, 30.0, 350.0, 90.0)),
        eyes: vec![part(323.0, 50.0, 331.0, 58.0)],
        head_angle: Some(0.0),
        body_angle: Some(-10.0),
        joints: Some(Joints {
            bill: mark(350.0, 60.0),
            neck: mark(290.0, 90.0),
            tail_base: mark(105.0, 122.0),
            tail: mark(42.0, 122.0),
            legs: [180.0, 230.0].map(|x| [180.0, 260.0, 345.0].map(|y| mark(x, y))),
            wings: Default::default(),
        }),
        ..About::default()
    };
    let bird = Bird::new(RgbaImage::from_fn(400, 360, color), about).unwrap();
    let joints = bird.about.joints.unwrap();
    (bird, joints)
}

pub fn flier() -> Bird {
    let is_in = |x: f32, y: f32| {
        let body = ((x - 300.0) / 40.0).powi(2) + ((y - 150.0) / 45.0).powi(2) < 1.0;
        let wings = (y - 140.0).abs() < 22.0 * (1.0 - ((x - 300.0) / 290.0).powi(4));
        body || wings
    };
    let color = |x, y| Rgba([90, 80, 70, if is_in(x as f32, y as f32) { 255 } else { 0 }]);
    let part = Part {
        area: Rect {
            left: 280.0,
            top: 100.0,
            right: 320.0,
            bottom: 140.0,
        },
        confidence: 0.9,
    };
    let wing = |side: f32| [40.0, 150.0, 280.0].map(|x| mark(300.0 + side * x, 140.0));
    let about = About {
        head: Some(part),
        body_angle: Some(-90.0),
        pose: Some(beaker_collage::pose::Pose::Flying),
        joints: Some(Joints {
            neck: mark(300.0, 135.0),
            tail_base: mark(300.0, 170.0),
            tail: mark(300.0, 192.0),
            wings: [wing(-1.0), wing(1.0)],
            ..Joints::default()
        }),
        ..About::default()
    };
    Bird::new(RgbaImage::from_fn(600, 260, color), about).unwrap()
}
