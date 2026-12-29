//! The birds that welcome somebody. They are cutouts of the examples, arranged by `beaker-collage`, and all of them look
//! at the button that adds photos, or at the pointer or the finger while it moves. While the page scrolls, they rest:
//! a finger that scrolls does not point at anything, and the frames belong to the page.

use std::cell::RefCell;

use beaker::collage::motion::{Motion, Pose};
use beaker::collage::{from_cutout, Aiming, Bird, Look, Place, Point};
use egui::epaint::{Mesh, Vertex};
use egui::{pos2, vec2, Color32, Pos2, Rect, Sense, TextureHandle, TextureOptions, Ui, WidgetInfo};
use serde::{Deserialize, Serialize};

// On the website, the program is there before the cutouts, which are files of their own.
#[cfg(target_arch = "wasm32")]
use crate::web::cutout as file;

macro_rules! birds {
    ($($name:literal),* $(,)?) => {
        const BIRDS: &[&str] = &[$($name),*];

        #[cfg(not(target_arch = "wasm32"))]
        fn file(name: &str) -> Option<Vec<u8>> {
            match name {
                $($name => Some(include_bytes!(concat!("../examples/cutouts/", $name)).to_vec()),)*
                _ => None,
            }
        }
    };
}
birds![
    "black-necked-woodpecker-316563191.webp",
    "green-backed-kingfisher-477467504.webp",
    "javan-banded-pitta-740805620.webp",
    "little-lorikeet-671956215.webp",
    "madagascar-jacana-452184974.webp",
    "pale-yellow-robin-458573194.webp",
    "red-breasted-nuthatch-738809291.webp",
    "red-capped-cardinal-86951171.webp",
];

/// How far a bird turns to look at something, in degrees.
const TURN: f32 = 13.0;
/// How long the birds go on looking at a pointer that rests, and at the place that a finger has left, in seconds.
const RESTS: f64 = 2.5;
const LEFT: f64 = 0.9;
/// How long they rest after the page has moved, and how long a finger has to stay before they look at it. Until then it
/// may begin to scroll.
const CALM: f64 = 0.3;
const TOUCH: f64 = 0.15;

/// Where the birds are on a canvas of this size. `arrange` takes too long for the first moment on a phone, so the test
/// below writes the places to a file.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Canvas {
    size: [u32; 2],
    places: Vec<Place>,
}

/// The birds that are decoded, in the order of `BIRDS`.
#[derive(Default)]
struct Ready {
    birds: Vec<Bird>,
    pictures: Vec<TextureHandle>,
}

thread_local! {
    // The start and the opening of the website show the same birds.
    static READY: RefCell<Ready> = RefCell::default();
}

#[derive(Default)]
pub struct Flock {
    /// The canvas for which the birds move, and their positions on it.
    motion: Option<(usize, Motion)>,
    /// What moved last, and when.
    seen: Option<(Pos2, f64)>,
    time: f64,
    /// Where the birds were in the last frame, and until when they rest because this has changed.
    corner: Pos2,
    rests: f64,
    poses: Vec<Pose>,
    /// How far the birds are to the side of the middle of the canvas, once they look at the button.
    aside: f32,
}

/// The corners of the picture of a bird on the canvas.
fn corners(bird: &Bird, pose: &Pose) -> [(Pos2, Point); 4] {
    let (width, height) = bird.pixels.dimensions();
    let frame = pose.place.frame();
    [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].map(|(x, y)| {
        let mut own = bird.to_units(Point::new(x * width as f32, y * height as f32));
        own.x *= pose.width;
        (pos2(x, y), frame.to_canvas(own))
    })
}

/// Paints one of the birds in the middle of `rect`: the one that was cut out of this photo, if it is among them.
pub fn one(ui: &Ui, rect: Rect, photo: &str) {
    READY.with_borrow_mut(|ready| {
        if !ready.decode_next(ui.ctx()) {
            return;
        }
        let bird = BIRDS.iter().position(|name| *name == photo);
        let picture = &ready.pictures[bird.unwrap_or(2)];
        let size = picture.resolution_vec2();
        let size = size * (rect.size() / size).min_elem();
        let place = Rect::from_center_size(rect.center(), size);
        let whole = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
        ui.painter()
            .image(picture.id(), place, whole, Color32::WHITE);
    });
}

impl Flock {
    /// Shows the birds in the middle of `rect`. Unless something else moves, they look at `goal`.
    pub fn show(&mut self, ui: &mut Ui, rect: Rect, goal: Pos2) {
        if !ui.is_rect_visible(rect) {
            return;
        }
        let response = ui.interact(rect, ui.scope_id().with("flock"), Sense::hover());
        let name = "Eight birds that were cut out of the example photos";
        response.widget_info(|| WidgetInfo::labeled(egui::Role::Image, true, name));
        READY.with_borrow_mut(|ready| {
            if ready.decode_next(ui.ctx()) {
                self.paint(ui, rect, goal, ready);
            }
        });
    }

    fn paint(&mut self, ui: &Ui, rect: Rect, goal: Pos2, ready: &Ready) {
        let canvases = canvases();
        let shape = |canvas: &Canvas| canvas.size[0] as f32 / canvas.size[1] as f32;
        let off = |k: &usize| (shape(&canvases[*k]) / rect.aspect_ratio()).ln().abs();
        let nearest = (0..canvases.len()).min_by(|a, b| off(a).total_cmp(&off(b)));
        let nearest = nearest.expect("there are some");
        let canvas = &canvases[nearest];
        let size = vec2(canvas.size[0] as f32, canvas.size[1] as f32);
        let scale = (rect.size() / size).min_elem();
        let corner = |aside: f32| rect.center() - size * scale / 2.0 - vec2(aside * scale, 0.0);
        let mut place = corner(self.aside);

        let (time, target) = self.target(ui, goal);
        let target = (target - place) / scale;
        let look = Look::At(Point::new(target.x, target.y));
        let aiming = Aiming {
            max_turn: TURN,
            may_mirror: true,
            slack: 0.0,
        };
        let seconds = (time - self.time).clamp(0.0, 0.1) as f32;
        self.time = time;
        let is_new = self.motion.as_ref().is_none_or(|(k, _)| *k != nearest);
        if is_new {
            self.motion = Some((nearest, Motion::new(&canvas.places)));
        }
        let (_, motion) = self.motion.as_mut().expect("it was just made");
        let target = Some((look, aiming));
        let moves = !is_new && place != self.corner;
        if moves {
            (self.rests, self.seen) = (time + CALM, None);
        }
        if is_new || time >= self.rests {
            if is_new || crate::is_calm() {
                // They look there already, or get there without turning.
                for _ in 0..4 {
                    motion.step(&ready.birds, target, 1.0);
                }
            }
            self.poses = motion.step(&ready.birds, target, seconds);
            if is_new {
                let poses = self.poses.iter();
                let all = poses.flat_map(|pose| corners(&ready.birds[pose.place.bird], pose));
                let all = all.map(|(_, at)| at.x);
                let (left, right) =
                    all.fold((f32::MAX, f32::MIN), |(a, b), x| (a.min(x), b.max(x)));
                self.aside = (left + right - size.x) / 2.0;
                place = corner(self.aside);
            }
            if !motion.is_still() {
                ui.ctx().request_repaint();
            }
        } else {
            let left = std::time::Duration::from_secs_f64(self.rests - time + 0.01);
            ui.ctx().request_repaint_after(left);
        }
        self.corner = place;
        for pose in &self.poses {
            let mut mesh = Mesh::with_texture(ready.pictures[pose.place.bird].id());
            for (uv, at) in corners(&ready.birds[pose.place.bird], pose) {
                mesh.vertices.push(Vertex {
                    pos: place + vec2(at.x, at.y) * scale,
                    uv,
                    color: Color32::WHITE,
                });
            }
            mesh.indices.extend([0, 1, 2, 0, 2, 3]);
            ui.painter().add(mesh);
        }
    }

    /// The time, and what the birds look at.
    fn target(&mut self, ui: &Ui, goal: Pos2) -> (f64, Pos2) {
        let (time, pointer, has_moved, touched) = ui.input(|input| {
            let pointer = &input.pointer;
            let has_moved = pointer.is_moving() || pointer.any_down();
            let since = pointer.press_start_time().unwrap_or(input.time);
            let touched = input.any_touches().then_some(input.time - since);
            (input.time, pointer.latest_pos(), has_moved, touched)
        });
        if touched.is_some_and(|touched| touched < TOUCH) {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_secs_f64(TOUCH));
        } else if let Some(pointer) = pointer.filter(|_| has_moved || touched.is_some()) {
            self.seen = Some((pointer, time));
        }
        let rests = if pointer.is_some() { RESTS } else { LEFT };
        let seen = self.seen.filter(|(_, when)| time - when < rests);
        if let Some((_, when)) = seen {
            let left = std::time::Duration::from_secs_f64(when + rests - time + 0.01);
            ui.ctx().request_repaint_after(left);
        }
        (time, seen.map_or(goal, |(at, _)| at))
    }
}

impl Ready {
    /// Decodes one more bird, unless all of them are there, which it returns. Decoding all at once would delay the first
    /// frame, on an old phone by more than a second.
    fn decode_next(&mut self, ctx: &egui::Context) -> bool {
        let Some(name) = BIRDS.get(self.birds.len()) else {
            return true;
        };
        if self.birds.is_empty() {
            BIRDS.iter().map(|name| file(name)).for_each(drop); // The website loads all of them at once
        }
        let Some(bird) = file(name).and_then(|bytes| bird(name, &bytes)) else {
            return false; // There is another frame when it has arrived
        };
        ctx.request_repaint();
        let options = TextureOptions {
            mipmap_mode: Some(egui::TextureFilter::Linear),
            ..TextureOptions::LINEAR
        };
        let size = [bird.pixels.width() as usize, bird.pixels.height() as usize];
        let image = egui::ColorImage::from_rgba_unmultiplied(size, &bird.pixels);
        self.pictures.push(ctx.load_texture("bird", image, options));
        self.birds.push(bird);
        false
    }
}

fn bird(name: &str, bytes: &[u8]) -> Option<Bird> {
    let known = crate::examples::birds();
    let (_, bounds, bird) = known.iter().find(|(file, ..)| *file == name)?;
    let pixels = image::load_from_memory(bytes).ok()?.into_rgba8();
    from_cutout(pixels, bounds, crate::examples::SIDE, bird)
}

fn canvases() -> &'static [Canvas] {
    static CANVASES: std::sync::OnceLock<Vec<Canvas>> = std::sync::OnceLock::new();
    CANVASES.get_or_init(|| {
        let text = include_str!("../examples/flock.json");
        serde_json::from_str(text).expect("the file is part of beaker")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use beaker::collage::{arrange, Finish, Gaze, Layout, Style};

    fn birds() -> Vec<Bird> {
        let birds = BIRDS.iter().map(|name| bird(name, &file(name)?));
        birds.collect::<Option<_>>().expect("all are there")
    }

    #[test]
    fn every_bird_is_in_every_canvas() {
        assert_eq!(birds().len(), BIRDS.len());
        for canvas in canvases() {
            let mut birds = Vec::from_iter(canvas.places.iter().map(|place| place.bird));
            birds.sort();
            assert_eq!(birds, Vec::from_iter(0..BIRDS.len()));
        }
    }

    /// With `BEAKER_WRITE_EXAMPLES=1` it writes the places, and with `PICTURES` also pictures of other arrangements to
    /// choose from. Otherwise it does nothing, because the places differ a little between computers.
    #[test]
    #[ignore = "writes a file"]
    fn arrange_the_flock() {
        if std::env::var_os("BEAKER_WRITE_EXAMPLES").is_none() {
            return;
        }
        let birds = birds();
        // The size, where the button is, and which arrangement looked best.
        let kinds = [
            ([1800, 940], Point::new(-0.2, 0.8), 8),
            ([1170, 760], Point::new(0.5, 1.6), 2),
        ];
        let folder = std::env::var_os("PICTURES").map(std::path::PathBuf::from);
        let mut all = Vec::new();
        for (size, button, best) in kinds {
            for seed in 0..if folder.is_some() { 12 } else { best + 1 } {
                let style = Style {
                    gaze: Gaze::At(button),
                    max_turn: TURN,
                    seed,
                    spacing: 0.045,
                    ..Style::of(Layout::Packed)
                };
                let arranged = arrange(&birds, size, &style, &|_| true).unwrap();
                if let Some(folder) = &folder {
                    let finish = Finish {
                        ground: Some([250; 3]),
                        ..Finish::PLAIN
                    };
                    let picture = image::DynamicImage::from(arranged.picture(&birds, &finish));
                    let file = folder.join(format!("{}-{seed:02}.jpg", size[0]));
                    picture.into_rgb8().save(file).unwrap();
                }
                if seed == best {
                    let places = arranged.places;
                    all.push(Canvas { size, places });
                }
            }
        }
        let text = serde_json::to_string(&all).unwrap().replace("},{", "},\n{");
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/flock.json");
        std::fs::write(file, text + "\n").unwrap();
    }
}
