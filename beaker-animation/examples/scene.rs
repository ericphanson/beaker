//! Lets cutouts move through a scene: a GIF, and a contact sheet with some of its frames.
//!
//! cargo run --profile fast -p beaker-animation --example scene -- OUT BIRDS [OPTION=VALUE ...]
//!
//! OUT is the name of the GIF. The sheet gets the same name with `.jpg`. BIRDS is the `birds.json` of the example `birds` of
//! `beaker`. Options: `which=0,3,5` for some of the birds, `stage=sea`, `plot=rest`, `size=840x560`, `seconds=12`, `fps=25`,
//! `seed=1`, `every=1.0`, `from=4` and `to=6` for the seconds between the frames of the sheet and for a part of the loop, and
//! `gif=0` for only the sheet.
//!
//! With `photos=STAGES.json`, `stage` is the `name` of one of the photos in that file, which is a list of [`Stage`]s with the path
//! of the `photo`. `own=BIRDS.json` has the cutouts of the birds in these photos, also from the example `birds`. Then other birds
//! can go behind them. `explain=1` shows what the scene knows: the bones of the birds, why each one does what it does, where the
//! water and the ground are, and the routes.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use ab_glyph::{point, Font, FontRef, PxScale, ScaleFont, VariableFont};
use anyhow::{Context, Result};
use beaker_animation::draw::draw_bones;
use beaker_animation::gif::{Colors, Film};
use beaker_animation::scene::explain::Tags;
use beaker_animation::scene::paint::{front, skin, Stickers};
use beaker_animation::scene::{Choice, Plot, Scene, Stage};
use beaker_animation::{Moves, Reason, Skin, Source};
use beaker_collage::geometry::{Point, Rect};
use beaker_collage::image::imageops::{overlay, resize, FilterType};
use beaker_collage::image::{self, DynamicImage, RgbImage, Rgba, RgbaImage};
use beaker_collage::{About, Backdrop, Bird, Scenery};
use rayon::prelude::*;
use serde_json::Value;

struct Options(BTreeMap<String, String>);

impl Options {
    fn get<T: std::str::FromStr>(&self, name: &str, otherwise: T) -> T {
        let text = self.0.get(name).and_then(|text| text.parse().ok());
        text.unwrap_or(otherwise)
    }
}

fn main() -> Result<()> {
    let args = Vec::from_iter(std::env::args().skip(1));
    let [out, birds, rest @ ..] = &args[..] else {
        anyhow::bail!("usage: scene OUT BIRDS [OPTION=VALUE ...]");
    };
    let pairs = rest.iter().filter_map(|pair| pair.split_once('='));
    let options = Options(pairs.map(|(a, b)| (a.to_owned(), b.to_owned())).collect());
    // The delays of a GIF are hundredths of a second.
    let delay = (100.0 / options.get("fps", 25.0_f32)).round();
    let (frames, colors) = film(birds, &options, delay)?;
    let part = [("from", 0.0), ("to", f32::MAX)].map(|(name, otherwise)| {
        (options.get(name, otherwise) * 100.0 / delay).min(frames.len() as f32) as usize
    });
    let shown = &frames[part[0].min(frames.len() - 1)..part[1].max(part[0] + 1)];
    sheet(shown, options.get("every", 1.0) * 100.0 / delay)
        .save(Path::new(out).with_extension("jpg"))?;
    if options.get("gif", 1) == 1 {
        let size = [frames[0].width(), frames[0].height()];
        let mut film = Film::new(Vec::new(), size, delay as u16, colors)?;
        for frame in &frames {
            film.add(frame)?;
        }
        let gif = film.finish()?;
        println!("{out}: {} kB", gif.len() / 1000);
        std::fs::write(out, gif)?;
    }
    Ok(())
}

/// A stage with its picture and the cutouts of its birds.
struct Set {
    stage: Stage,
    picture: RgbImage,
    own: Vec<Option<RgbaImage>>,
}

fn scenery(wanted: &str) -> Result<Stage> {
    let name = |scenery: &Scenery| format!("{scenery:?}").to_lowercase();
    let found = Scenery::ALL.iter().find(|one| name(one) == wanted);
    let found = found.with_context(|| format!("there is no stage `{wanted}`"))?;
    Ok(Stage::of(*found))
}

fn photo(file: &str, wanted: &str, own: Option<&String>) -> Result<Set> {
    let all: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(file)?)?;
    let found = all.into_iter().find(|one| one["name"] == wanted);
    let found = found.with_context(|| format!("there is no photo `{wanted}`"))?;
    let path = Path::new(found["photo"].as_str().context("a stage has no photo")?);
    let picture = image::open(path)?.into_rgb8();
    let mut stage: Stage = serde_json::from_value(found.clone())?;
    let mut cutouts = vec![None; stage.birds.len()];
    let Some(own) = own.map(Path::new) else {
        return Ok(Set {
            stage,
            picture,
            own: cutouts,
        });
    };
    let prefix = format!("{}-", path.file_stem().unwrap_or_default().display());
    let all: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(own)?)?;
    stage.traits = vec![None; stage.birds.len()];
    for bird in all {
        let name = bird["file"].as_str().unwrap_or_default();
        let about: About = serde_json::from_value(bird.clone())?;
        let (true, Some(part)) = (name.starts_with(&prefix), about.part) else {
            continue;
        };
        // Its place is in widths of the photo.
        let cut = [part.left, part.top, part.right, part.bottom];
        let cut: [f32; 4] = std::array::from_fn(|k| cut[k] * [1.0, stage.ratio][k % 2]);
        let area = |[left, top, right, bottom]: [f32; 4]| {
            (right - left).max(0.0) * (bottom - top).max(0.0)
        };
        let shared = |[left, top, right, bottom]: [f32; 4]| {
            area([
                left.max(cut[0]),
                top.max(cut[1]),
                right.min(cut[2]),
                bottom.min(cut[3]),
            ])
        };
        let is_it = |own: &[f32; 4]| shared(*own) > 0.4 * area(*own).max(area(cut));
        if let Some(k) = stage.birds.iter().position(is_it) {
            stage.birds[k] = cut;
            stage.traits[k] = about.names.and_then(|names| names.traits);
            cutouts[k] = Some(image::open(own.with_file_name(name))?.into_rgba8());
        }
    }
    Ok(Set {
        stage,
        picture,
        own: cutouts,
    })
}

/// All frames of a scene, and the palette.
fn film(birds: &str, options: &Options, delay: f32) -> Result<(Vec<RgbaImage>, Colors)> {
    let birds = read(Path::new(birds), options)?;
    let skins: Vec<Skin> = birds.par_iter().map(skin).collect();
    let wanted = options.0.get("stage");
    let photo = match (options.0.get("photos"), wanted) {
        (Some(file), Some(wanted)) => Some(photo(file, wanted, options.0.get("own"))?),
        _ => None,
    };
    let stage = match (&photo, wanted) {
        (Some(photo), _) => Some(photo.stage.clone()),
        (None, Some(wanted)) => Some(scenery(wanted)?),
        _ => None,
    };
    let size: String = options.get("size", "840x560".into());
    let (width, height) = size.split_once('x').context("a size is like 840x560")?;
    let size = [width.parse()?, height.parse()?];
    let choice = Choice {
        stage,
        size,
        seconds: options.get("seconds", 12.0),
        seed: options.get("seed", 1),
        moves: Moves::default(),
        plot: match options.0.get("plot").map(String::as_str) {
            Some("rest") => Plot::Rest,
            _ => Plot::Roam,
        },
    };
    let start = Instant::now();
    let scene = Scene::new(&birds, &skins, &choice);
    let planned = start.elapsed();
    let mut stickers = Stickers::new(&scene, &birds, &skins);
    let picture = match photo {
        Some(photo) => {
            stickers = stickers.with_own(&scene, &photo.own);
            photo.picture
        }
        None => {
            let scenery = scene.stage.scenery.context("the photo is missing")?;
            image::load_from_memory(scenery.file())?.into_rgb8()
        }
    };
    // The focus isn't used for a part.
    let mut background = Backdrop::new(picture, Point::default()).part(scene.part, scene.size);
    stickers.paint(&mut background, &[scene.wires()], &skins, None);
    let front = front(&scene, &background);
    let explains = options.get("explain", 0) == 1;
    let text = Text::new(size[1] as f32 / 600.0)?;
    let tags = Tags::new(&scene, &skins, |tag| text.size(tag));
    if explains {
        stickers.paint(&mut background, &scene.marks(&skins), &skins, None);
        if let Some(why) = scene.reasons.iter().find(|why| why.from == Source::Photo) {
            // Why it is this picture.
            let size = text.size(&why.known);
            let corner = Point::new(0.5 * size.y, scene.size[1] as f32 - 1.5 * size.y);
            let area = Rect::around([corner, corner + size]);
            text.tag(&mut background, &why.known, &area, 1.0);
        }
        for word in scene.words() {
            let high = text.size(word.text).y;
            let up = if word.is_above { high } else { 0.0 };
            text.word(&mut background, word.text, word.at - Point::new(0.0, up));
        }
    }

    let count = (choice.seconds * 100.0 / delay).round() as usize;
    let time = |k: usize| choice.seconds * k as f32 / count as f32;
    let start = Instant::now();
    let layers = Vec::from_iter((0..count).map(|k| scene.layers(time(k), &skins)));
    let meshes = start.elapsed().as_secs_f32() * 1e3 / count as f32;
    let start = Instant::now();
    let frame = |(k, layers): (usize, &Vec<_>)| {
        let mut frame = background.clone();
        stickers.paint(&mut frame, layers, &skins, front.as_ref());
        if explains {
            for shown in scene.at(time(k), &skins) {
                let bones = skins[shown.bird].bones(&shown.pose);
                // Thin on small birds.
                let width = (shown.size / 40.0).clamp(1.1, 2.0);
                draw_bones(&mut frame, &bones, |p| shown.to_canvas(p), width);
            }
            for tag in tags.at(time(k)) {
                text.tag(&mut frame, &tag.text, &tag.area, tag.opacity);
            }
        }
        frame
    };
    let frames: Vec<RgbaImage> = layers.par_iter().enumerate().map(frame).collect();
    let painted = start.elapsed().as_secs_f32() * 1e3 / count as f32;
    let roles = Vec::from_iter(scene.actors.iter().map(|actor| (actor.bird, actor.role)));
    println!(
        "{} with {roles:?}, without {:?}: {planned:.0?} for the plan, {meshes:.2} ms for the meshes of a frame, \
         {painted:.1} ms for painting it here",
        wanted.map_or_else(|| format!("{:?}", scene.stage.scenery), String::clone),
        Vec::from_iter(scene.left_out.iter().map(|(bird, _)| bird)),
    );
    if explains {
        say("The scene", &scene.reasons);
        for actor in &scene.actors {
            let title = format!("Bird {}: {}", actor.bird, actor.tag());
            say(&title, &actor.reasons);
        }
        for (bird, why) in &scene.left_out {
            say(&format!("Bird {bird}"), std::slice::from_ref(why));
        }
    }

    // As many pixels with the colors of the birds as with those of the scene.
    const SAMPLES: usize = 4;
    let some = frames.iter().step_by(frames.len().div_ceil(SAMPLES));
    let mut samples = Vec::from_iter(some.cloned());
    let count = samples.iter().map(|frame| frame.pixels().len()).sum();
    samples.push(stickers.colors(count));
    Ok((frames, Colors::of(&samples)))
}

fn say(title: &str, reasons: &[Reason]) {
    println!("  {title}");
    for reason in reasons {
        let Reason { known, from, .. } = reason;
        let sure = reason
            .sure
            .map(|sure| format!(", {:.0}%", (100.0 * sure).min(99.0)));
        println!(
            "    {known} ({from:?}{}): {}",
            sure.unwrap_or_default(),
            reason.so
        );
    }
}

/// Texts in the font of the GUI.
struct Text {
    font: FontRef<'static>,
    scale: PxScale,
}

impl Text {
    const MARGIN: Point = Point::new(7.0, 3.0);
    const DARK: [u8; 3] = [16, 24, 32];

    /// `scale` is the height of the canvas, in units of 600 pixels.
    fn new(scale: f32) -> Result<Self> {
        let bytes = include_bytes!("../../beaker-gui/fonts/latin/SourceSans3.ttf");
        let mut font = FontRef::try_from_slice(bytes)?;
        font.set_variation(b"wght", 600.0);
        let scale = PxScale::from(21.0 * scale.max(0.8));
        Ok(Self { font, scale })
    }

    /// The box around a text, with some room.
    fn size(&self, text: &str) -> Point {
        let font = self.font.as_scaled(self.scale);
        let letters = text
            .chars()
            .map(|letter| font.h_advance(font.glyph_id(letter)));
        Point::new(letters.sum(), 0.86 * font.height()) + Self::MARGIN * 2.0
    }

    /// `corner` is the upper left one of the box.
    fn write(
        &self,
        canvas: &mut RgbaImage,
        text: &str,
        corner: Point,
        color: [u8; 3],
        opacity: f32,
    ) {
        let font = self.font.as_scaled(self.scale);
        let mut at = corner + Self::MARGIN + Point::new(0.0, 0.93 * font.ascent());
        for letter in text.chars() {
            let id = font.glyph_id(letter);
            let glyph = id.with_scale_and_position(self.scale, point(at.x, at.y));
            at.x += font.h_advance(id);
            let Some(outline) = self.font.outline_glyph(glyph) else {
                continue;
            };
            let first = outline.px_bounds().min;
            outline.draw(|x, y, covered| {
                let at = Point::new(first.x + x as f32, first.y + y as f32);
                blend(canvas, at, color, covered.min(1.0) * opacity);
            });
        }
    }

    /// White with a soft dark edge, so that it is legible on every picture.
    fn word(&self, canvas: &mut RgbaImage, text: &str, corner: Point) {
        for (x, y) in [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            self.write(canvas, text, corner + Point::new(x, y), Self::DARK, 0.35);
        }
        self.write(canvas, text, corner, [255; 3], 0.95);
    }

    /// On a dark plate with round ends.
    fn tag(&self, canvas: &mut RgbaImage, text: &str, area: &Rect, opacity: f32) {
        let (half, middle) = (area.size() / 2.0, area.center());
        for y in area.top.floor() as i32..=area.bottom.ceil() as i32 {
            for x in area.left.floor() as i32..=area.right.ceil() as i32 {
                let at = Point::new(x as f32, y as f32);
                let off = at + Point::new(0.5, 0.5) - middle;
                let beyond = (off.x.abs() - (half.x - half.y)).max(0.0);
                let inside = half.y - Point::new(beyond, off.y).length();
                let opacity = 0.66 * opacity * (inside + 0.5).clamp(0.0, 1.0);
                blend(canvas, at, Self::DARK, opacity);
            }
        }
        let corner = Point::new(area.left, area.top);
        self.write(canvas, text, corner, [255; 3], opacity);
    }
}

/// Mixes a color into the pixel at this place, if there is one.
fn blend(canvas: &mut RgbaImage, at: Point, color: [u8; 3], opacity: f32) {
    if at.x < 0.0 || at.y < 0.0 {
        return;
    }
    if let Some(pixel) = canvas.get_pixel_mut_checked(at.x as u32, at.y as u32) {
        for (below, above) in pixel.0.iter_mut().zip(color) {
            let mixed = f32::from(*below) + (f32::from(above) - f32::from(*below)) * opacity;
            *below = mixed.round() as u8;
        }
    }
}

fn read(file: &Path, options: &Options) -> Result<Vec<Bird>> {
    let all: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(file)?)?;
    let numbers: Vec<usize> = match options.0.get("which") {
        Some(which) => which.split(',').map(str::parse).collect::<Result<_, _>>()?,
        None => (0..all.len()).collect(),
    };
    let directory = file.parent().unwrap_or(Path::new("."));
    let read = |number: &usize| {
        let bird = all.get(*number).context("there is no such bird")?;
        let file = bird["file"].as_str().context("a bird has no file")?;
        let pixels = image::open(directory.join(file))?.into_rgba8();
        let about: About = serde_json::from_value(bird.clone())?;
        Bird::new(pixels, about).with_context(|| format!("nothing can be seen in {file}"))
    };
    numbers.iter().map(read).collect()
}

/// Some frames side by side, with the first one again at the end.
fn sheet(frames: &[RgbaImage], every: f32) -> DynamicImage {
    const COLUMNS: u32 = 4;
    const GAP: u32 = 6;
    let count = (frames.len() as f32 / every).ceil().max(1.0) as u32;
    let (width, height) = (frames[0].width() / 2, frames[0].height() / 2);
    let rows = count.div_ceil(COLUMNS);
    let mut sheet = RgbaImage::from_pixel(
        COLUMNS * (width + GAP),
        rows * (height + GAP),
        Rgba([255; 4]),
    );
    for k in 0..count {
        let frame = &frames[((k as f32 * every) as usize).min(frames.len() - 1)];
        let small = resize(frame, width, height, FilterType::Triangle);
        let (x, y) = (k % COLUMNS * (width + GAP), k / COLUMNS * (height + GAP));
        overlay(&mut sheet, &small, x.into(), y.into());
    }
    DynamicImage::ImageRgba8(sheet).into_rgb8().into()
}
