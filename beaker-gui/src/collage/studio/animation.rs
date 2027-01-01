//! Birds that move. For the screen, the studio finds the joints of a bird and makes the mesh that follows them, and the page
//! bends it. For a GIF, it draws everything, a frame at a time, so that other orders are heard in between.

use std::collections::VecDeque;

use anyhow::Result;
use beaker::collage::{ground, Bird, Finish, Place, Rect};
use beaker_animation::clip::Made;
use beaker_animation::draw::Puppet;
use beaker_animation::{Clip, Fix, Moves, Rig, Skin};
use image::{Rgba, RgbaImage};
use serde::{Deserialize, Serialize};

use super::{finish, Plan, Studio, Told};
use crate::collage::animation::{act, Motion, SECONDS};

/// The longer side of a GIF in pixels, and its frames per second. More would make the file too large to send.
const LONGEST: f32 = 800.0;
const FRAMES: f32 = 25.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Order {
    /// The mesh over a picture of a bird that shows this area: left, top, width and height in units of the bird. It
    /// replaces another order for the same bird.
    Skin {
        bird: u32,
        area: [f32; 4],
        fix: Fix,
    },
    /// It replaces the last one.
    Gif {
        number: u64,
        plan: Box<Plan>,
        fixes: Vec<(u32, Fix)>,
        moves: Moves,
    },
    NoGif,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Answer {
    /// The mesh with these corrections. Its lists come beside it, see `Skin::lists`.
    Skin {
        bird: u32,
        fix: Fix,
        skin: Box<Skin>,
    },
    /// How much of a GIF is done.
    Share { number: u64, share: f32 },
    /// The finished GIF comes beside it, or there is a problem.
    Gif {
        number: u64,
        result: Result<(), String>,
    },
}

/// What is left to do.
#[derive(Default)]
pub struct Work {
    skins: VecDeque<(u32, [f32; 4], Fix)>,
    gif: Option<Gif>,
}

struct Gif {
    number: u64,
    plan: Plan,
    fixes: Vec<(u32, Fix)>,
    moves: Moves,
    clip: Option<Clip>,
    /// The birds that are not in `clip` yet, from back to front.
    birds: VecDeque<(u32, Bird, Place)>,
    /// The size of a typical bird, for the borders.
    typical: f32,
    finish: Finish,
    /// How many birds there are.
    count: usize,
}

impl Work {
    pub fn take(&mut self, order: Order) {
        match order {
            Order::Skin { bird, area, fix } => {
                self.skins.retain(|(other, ..)| *other != bird);
                self.skins.push_back((bird, area, fix));
            }
            Order::Gif {
                number,
                plan,
                fixes,
                moves,
            } => {
                self.gif = Some(Gif {
                    number,
                    plan: *plan,
                    fixes,
                    moves,
                    clip: None,
                    birds: VecDeque::new(),
                    typical: 1.0,
                    finish: Finish::default(),
                    count: 0,
                });
            }
            Order::NoGif => self.gif = None,
        }
    }
}

/// How much of a GIF is done. To make a bird ready counts as much as to draw a frame.
fn share(birds: usize, count: usize, frames: f32) -> f32 {
    let all = SECONDS * FRAMES;
    (birds as f32 + frames * all) / (count as f32 + all)
}

impl Studio {
    /// Does one piece of work, if there is any.
    pub(super) fn animate(&mut self, is_wanted: &(dyn Fn() -> bool + Sync)) -> Option<Vec<Told>> {
        let told = |answer, bytes| Some(vec![(super::Answer::Animation(answer), bytes)]);
        if let Some((bird, [left, top, width, height], fix)) = self.animation.skins.pop_front() {
            // A bird that has left in the meantime is no problem.
            let Some(member) = self.birds.get(&bird) else {
                return Some(Vec::new());
            };
            let area = Rect {
                left,
                top,
                right: left + width,
                bottom: top + height,
            };
            let rig = Rig::corrected(&member.bird, &fix);
            let skin = Skin::new(&member.bird, rig, &area);
            let lists = skin.lists();
            let skin = Box::new(skin);
            return told(Answer::Skin { bird, fix, skin }, Some(lists));
        }
        let mut gif = self.animation.gif.take()?;
        let number = gif.number;
        match self.film(&mut gif, is_wanted) {
            Ok(Made::Share(share)) => {
                self.animation.gif = Some(gif);
                told(Answer::Share { number, share }, None)
            }
            Ok(Made::All(bytes)) => {
                let result = Ok(());
                told(Answer::Gif { number, result }, Some(bytes))
            }
            Err(error) => {
                let result = Err(format!("{error:#}"));
                told(Answer::Gif { number, result }, None)
            }
        }
    }

    /// The next step of a GIF.
    fn film(&mut self, gif: &mut Gif, is_wanted: &(dyn Fn() -> bool + Sync)) -> Result<Made> {
        let Some(clip) = &mut gif.clip else {
            // As on the screen, although better cutouts may have come since.
            let stays = self.pictures.back().map(|(number, _)| (*number, false));
            let found = self.arranged(&gif.plan, 0, stays, is_wanted)?;
            let [width, height] = found.arrangement.size;
            let times = (LONGEST / width.max(height) as f32).min(1.0);
            let scene = found.arrangement.clone().scaled(times);
            let shown = found.shown();
            let finish = finish(&gif.plan, &shown);
            let [width, height] = scene.size;
            let mut below = match self.canvas(gif.plan.paper, scene.size, false)? {
                Some(picture) => picture,
                // A GIF has no half-transparent pixels, so it needs a background.
                None => {
                    let [r, g, b] = finish.ground.unwrap_or_else(|| ground::pale(&shown));
                    RgbaImage::from_pixel(width, height, Rgba([r, g, b, 255]))
                }
            };
            scene.setting.draw_below(&mut below, &finish);
            let mut above = RgbaImage::new(width, height);
            scene.setting.draw_above(&mut above, &finish);
            let places = scene.places.iter();
            let of_birds = places.filter(|place| !found.birds[place.bird].is_decoration);
            let mut sizes = Vec::from_iter(of_birds.map(|place| place.size));
            sizes.sort_by(f32::total_cmp);
            gif.typical = sizes.get(sizes.len() / 2).copied().unwrap_or(1.0);
            let bird = |place: &Place| {
                let bird = found.birds[place.bird].clone();
                (found.numbers[place.bird], bird, *place)
            };
            gif.birds = scene.places.iter().map(bird).collect();
            (gif.count, gif.finish) = (gif.birds.len(), finish);
            gif.clip = Some(Clip::new(below, Some(above), SECONDS, FRAMES));
            return Ok(Made::Share(0.0));
        };
        if let Some((number, bird, place)) = gif.birds.pop_front() {
            let fix = gif.fixes.iter().find(|(known, _)| *known == number);
            let fix = fix.map_or_else(Fix::default, |(_, fix)| fix.clone());
            let rig = Rig::corrected(&bird, &fix);
            // Plants and the moon stand still.
            let moves = match bird.is_decoration {
                true => Motion {
                    amount: 0.0,
                    ..Motion::default()
                }
                .moves(),
                false => gif.moves,
            };
            let act = act(&rig, moves, number);
            clip.add(
                Puppet::new(&bird, rig, place, gif.typical, &gif.finish),
                act,
            );
            let done = gif.count - gif.birds.len();
            return Ok(Made::Share(share(done, gif.count, 0.0)));
        }
        Ok(match clip.step()? {
            Made::Share(frames) => Made::Share(share(gif.count, gif.count, frames)),
            all => all,
        })
    }
}

#[cfg(test)]
mod tests {
    use beaker::collage::{made_up, Scenery};

    use super::*;
    use crate::collage::{Choice, Kind, Paper};

    #[test]
    fn a_gif_has_the_picture_behind_the_birds() {
        let mut studio = Studio::default();
        for (number, bird) in made_up::birds(4).into_iter().enumerate() {
            studio.add(number as u32, bird);
        }
        studio.hang(Scenery::Sunset, Scenery::Sunset.file().to_vec());
        let mut choice = Choice::default();
        choice.recipe.paper = Paper::Picture(Scenery::Sunset);
        let seats = Vec::from_iter((0..4).map(|bird| (bird, bird)));
        let plan = choice.plan(Kind::Page, &seats, [300, 200]);
        studio.take(super::super::Order::Animation(Order::Gif {
            number: 1,
            plan: plan.into(),
            fixes: Vec::new(),
            moves: Moves::default(),
        }));
        let told = std::iter::from_fn(|| studio.step(&|| true)).flatten();
        let (_, bytes) = told.last().unwrap();
        let bytes = bytes.unwrap();
        let mut options = gif::DecodeOptions::new();
        options.set_color_output(gif::ColorOutput::RGBA);
        let mut file = options.read_info(&bytes[..]).unwrap();
        // The first frame shows everything.
        let first = file.read_next_frame().unwrap().unwrap();
        let (width, height) = (first.width.into(), first.height.into());
        let gif = RgbaImage::from_raw(width, height, first.buffer.to_vec()).unwrap();
        let picture = crate::examples::picture(Scenery::Sunset.file()).unwrap();
        let backdrop = Scenery::Sunset.backdrop(picture.into_rgb8());
        let canvas = backdrop.canvas(gif.dimensions().into());
        // The palette changes each pixel a little, and birds cover the middle.
        let mean = |picture: &RgbaImage, top: u32| {
            let all = (0..12).flat_map(|x| (top..top + 12).map(move |y| (x, y)));
            all.fold([0.0; 3], |sum: [f32; 3], (x, y)| {
                let pixel = picture.get_pixel(x, y);
                [0, 1, 2].map(|k| sum[k] + f32::from(pixel[k]) / 144.0)
            })
        };
        for top in [0, gif.height() - 12] {
            let [is, should] = [&gif, &canvas].map(|picture| mean(picture, top));
            for (is, should) in is.iter().zip(should) {
                assert!((is - should).abs() < 12.0, "{is} instead of {should}");
            }
        }
    }
}
