//! Prints how long each step takes for 10, 40 and 100 made-up birds, as the median of several runs.
//!
//! cargo run --release -p beaker-collage --example speed
//!
//! With RAYON_NUM_THREADS=1 it runs on one thread, as in a browser.

use std::hint::black_box;
use std::time::Instant;

use anyhow::Result;
use beaker_collage::image::{Rgba, RgbaImage};
use beaker_collage::motion::Motion;
use beaker_collage::{arrange, draw, geometry, made_up, Finish, Gaze, Layout, Look, Point, Style};

const RUNS: u64 = 7;
const SIZE: [u32; 2] = [1800, 1200];
const FRAMES: u32 = 60;

fn main() -> Result<()> {
    println!("milliseconds on {} x {} pixels\n", SIZE[0], SIZE[1]);
    println!("birds  packed  packed, in  packed, overlapping   ring  look  frame   draw");
    for count in [10, 40, 100] {
        let birds = made_up::birds(count);
        let packed = Style::of(Layout::Packed);
        let styles = [
            packed,
            Style {
                gaze: Gaze::In,
                ..packed
            },
            Style {
                spacing: -0.12,
                ..packed
            },
            Style::of(Layout::Ring),
        ];
        let mut times = Vec::new();
        for style in styles {
            times.push(median(|seed| {
                let style = Style { seed, ..style };
                arrange(&birds, SIZE, &style, &|_| true).map(drop)
            })?);
        }

        // The pointer goes around the middle of the canvas, and all birds follow it.
        let mut packed = arrange(&birds, SIZE, &packed, &|_| true)?;
        let aiming = Style::of(Layout::Packed).aiming();
        let middle = Point::new(SIZE[0] as f32, SIZE[1] as f32) * 0.5;
        let pointer = |frame: u32| Look::At(middle + Point::toward(6.0 * frame as f32) * 300.0);
        let mut moving = Motion::new(&packed.places);
        times.push(median(|run| {
            packed.look(&birds, pointer(run as u32), &aiming);
            Ok(())
        })?);
        times.push(
            median(|_| {
                for frame in 0..FRAMES {
                    black_box(moving.step(&birds, Some((pointer(frame), aiming)), 1.0 / 60.0));
                }
                Ok(())
            })? / FRAMES as f32,
        );
        times.push(median(|_| {
            let mut canvas = RgbaImage::from_pixel(SIZE[0], SIZE[1], Rgba([255; 4]));
            draw(&mut canvas, &birds, &packed.places, &Finish::default());
            black_box(canvas);
            Ok(())
        })?);
        let [plain, inward, overlapping, ring, look, frame, draw] = times[..] else {
            unreachable!("there are seven steps");
        };
        println!(
            "{count:5}  {plain:6.0}  {inward:10.0}  {overlapping:19.0}  {ring:5.0}  {look:4.1}  {frame:5.2}  {draw:5.0}"
        );
    }
    Ok(())
}

/// The median time in milliseconds.
fn median(mut run: impl FnMut(u64) -> Result<()>) -> Result<f32> {
    let mut times = Vec::new();
    for number in 0..RUNS {
        let start = Instant::now();
        run(number)?;
        times.push(start.elapsed().as_secs_f32() * 1e3);
    }
    Ok(geometry::median(times).unwrap_or_default())
}
