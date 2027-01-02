use super::common;
use crate::scene::{flock::*, Light, Stage};
use beaker_collage::{Bird, Point, Shape};
use image::{Rgb, RgbImage, Rgba, RgbaImage};

fn flier() -> Bird {
    let mut bird = common::flier();
    bird.gaze = Some(-90.);
    bird.about.joints.as_mut().unwrap().neck.sure = 0.;
    bird
}

#[test]
fn both_wings_must_come_from_a_whole_bird_in_flight() {
    let mut bird = flier();
    let choice = Choice {
        size: [96, 64],
        seed: 0,
        count: 1,
        seconds: 10.,
        light: 1.,
        shape: None,
    };
    let invalid = |bird: &Bird| Fliers::new(&choice).add(bird).is_err();
    bird.about.pose = Some(beaker_collage::pose::Pose::OnGround);
    assert!(invalid(&bird));
    bird.about.pose = Some(beaker_collage::pose::Pose::Flying);
    bird.is_cut[0] = true;
    assert!(invalid(&bird));
    bird.is_cut[0] = false;
    bird.about.joints.as_mut().unwrap().wings[1] = Default::default();
    assert!(invalid(&bird));
}

#[test]
fn the_same_birds_cross_an_empty_sky_and_leave_it_empty() {
    let choice = Choice {
        size: [168, 112],
        seed: 18,
        count: 32,
        seconds: 10.,
        light: 1.,
        shape: Some(Shape::Text("GO".into())),
    };
    let make = || {
        let stage = Stage::by_hand(Some(1.), None, None, 1.5, Vec::new());
        let bird = flier();
        let mut fliers = Fliers::new(&choice);
        fliers.add(&bird).unwrap();
        fliers
            .film(&stage, RgbImage::from_pixel(168, 112, Rgb([255; 3])))
            .unwrap()
    };
    let (mut a, mut b) = (make(), make());
    let mut seen = false;
    for i in 0..=30 {
        let time = i as f32 / 30.;
        let list = a.frame(time);
        let frame = a.sky.paint(&list);
        let same = b.frame(time);
        assert_eq!(frame, b.sky.paint(&same));
        for f in &list {
            assert!(f.key < u32::from(choice.count));
            assert!(f.picture < a.sky.pictures.len());
        }
        if i == 0 || i == 30 {
            assert!(list.is_empty());
            assert_eq!(frame, a.sky.background);
        }
        seen |= frame != a.sky.background;
    }
    assert!(seen);
}

#[test]
fn the_foreground_covers_even_overlapping_birds() {
    let mut stage = Stage::by_hand(Some(1.), None, None, 1.5, Vec::new());
    stage.cover = Some(super::super::stage::Cover {
        ridge: vec![0.25, 0.75],
        across: [0., 1.],
        feet: 0.9,
    });
    let choice = Choice {
        size: [96, 64],
        seed: 0,
        count: 1,
        seconds: 10.,
        light: 1.,
        shape: None,
    };
    let bird = flier();
    let mut fliers = Fliers::new(&choice);
    fliers.add(&bird).unwrap();
    let mut sky = fliers.film(&stage, RgbImage::new(96, 64)).unwrap().sky;
    let white = Rgba([255; 4]);
    sky.pictures = vec![RgbaImage::from_pixel(4, 4, white)];
    let f = Flight {
        key: 0,
        center: Point::new(48., 32.),
        body: Point::new(96., 0.),
        wings: [Point::new(0., -32.), Point::new(0., 32.)],
        picture: 0,
        light: Light::default(),
    };
    let frame = sky.paint(&[f.clone(), f]);
    for (x, y, pixel) in frame.enumerate_pixels() {
        if y >= 16 + x / 3 {
            assert_eq!(pixel, sky.background.get_pixel(x, y));
        } else {
            assert_eq!(*pixel, white);
        }
    }
}
