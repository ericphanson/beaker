//! A collage as vector graphics (SVG), in which each bird is an object that people can move, resize or remove in a drawing
//! program.
//!
//! A bird is a group with the name of its species. It has the shadow, the white edge as a path, and the cutout. All of them
//! are in pixels of the cutout, and the `transform` of the group puts them on the canvas. Shadows are pictures with few
//! pixels, because not every program has the filters of SVG, and cutouts are PNG files, because Illustrator and Inkscape
//! cannot be relied on to read WebP.

use std::collections::BTreeMap;
use std::fmt::Write;

use base64::prelude::{Engine, BASE64_STANDARD};
use image::codecs::jpeg::JpegEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::imageops::{self, interpolate_bilinear, resize};
use image::{DynamicImage, GrayImage, ImageEncoder, Rgba, RgbaImage};
use rayon::prelude::*;

use crate::backdrop::Backdrop;
use crate::bird::Bird;
use crate::contour::{contours, simplified};
use crate::credit::Credit;
use crate::draw::{typical, Finish, Sticker, SHADOW};
use crate::geometry::{Point, Rect};
use crate::ground::{ink, HEART, MAT};
use crate::pattern::{Around, Layer};
use crate::place::Place;
use crate::print::svg::hex;
use crate::setting::{below_paper, each_pixel, halo, Below, Setting, Soft, SOFT};
use crate::Arrangement;

/// The quality of pictures without transparent parts.
const QUALITY: u8 = 92;
/// Edges and shadows are made from a bird whose longer side has this many pixels.
const FINE: f32 = 1000.0;
/// How far a path may be from the edge, in these pixels.
const EXACT: f32 = 0.1;
/// Pixels of a soft picture for the width of its blur. Programs smooth what is between them.
const SMOOTH: f32 = 1.5;
/// The blur of the narrower shadow, in sizes of the bird, see [`Sticker`].
const NARROW: f32 = 0.01;
/// The points along the longer side of a bird at which it is decided whether another one hides it.
const CLIP: f32 = 500.0;
/// What is as opaque as this hides everything below it.
const OPAQUE: f32 = 250.0;

/// What a file contains besides birds.
#[derive(Debug, Clone, Copy, Default)]
pub struct Sheet<'a> {
    pub title: Option<&'a str>,
    /// Where the parts come from, for the metadata.
    pub credits: &'a [Credit],
    /// What is behind everything.
    pub backdrop: Option<&'a Backdrop>,
}

impl Arrangement {
    /// The same as [`Arrangement::picture_on`] with the picture of the sheet.
    pub fn svg(&self, birds: &[Bird], finish: &Finish, sheet: &Sheet) -> String {
        let mut file = File::new(self.size, birds, sheet);
        file.ground(finish, sheet);
        file.below(&self.setting, finish);
        file.layer("Birds", |file| {
            file.birds(birds, &self.places, finish, None);
        });
        file.above(&self.setting, finish);
        file.text()
    }
}

/// A pattern whose birds are objects, see [`Drawn::layers`](crate::pattern::Drawn::layers).
pub fn pattern(
    size: [u32; 2],
    birds: &[Bird],
    layers: &[Layer],
    finish: &Finish,
    sheet: &Sheet,
) -> String {
    let mut file = File::new(size, birds, sheet);
    file.ground(finish, sheet);
    file.layer("Bands", |file| {
        for (area, color) in layers.iter().filter_map(|layer| layer.ground) {
            file.area("Band", &area, color);
        }
    });
    file.layer("Birds", |file| {
        for layer in layers {
            file.birds(birds, &layer.places, finish, layer.ring.as_ref());
        }
    });
    file.text()
}

/// A file with one picture, for everything that does not consist of objects.
pub fn one_picture(picture: &DynamicImage, sheet: &Sheet) -> String {
    let picture = picture.to_rgba8();
    let mut file = File::new(picture.dimensions().into(), &[], sheet);
    let all = file.all();
    let (id, label) = file.name("Picture");
    file.body += &embedded(&picture, &all, &about(&id, &label));
    file.text()
}

struct File<'a> {
    size: [u32; 2],
    title: Option<&'a str>,
    credits: &'a [Credit],
    /// What the objects refer to.
    shared: String,
    body: String,
    /// How many objects have each name.
    names: BTreeMap<String, usize>,
    /// The name of each cutout that several objects show.
    repeated: BTreeMap<usize, String>,
    labels: Vec<String>,
}

impl<'a> File<'a> {
    fn new(size: [u32; 2], birds: &[Bird], sheet: &Sheet<'a>) -> Self {
        Self {
            size,
            title: sheet.title,
            credits: sheet.credits,
            shared: String::new(),
            body: String::new(),
            names: BTreeMap::new(),
            repeated: BTreeMap::new(),
            labels: birds.iter().map(label).collect(),
        }
    }

    fn all(&self) -> Rect {
        let [right, bottom] = self.size.map(|side| side as f32);
        Rect {
            left: 0.0,
            top: 0.0,
            right,
            bottom,
        }
    }

    /// An `id` that no other object has, and the name for people. The second wren is `wren-2` and `Wren 2`.
    fn name(&mut self, label: &str) -> (String, String) {
        let letter = |c: char| c.is_ascii_alphanumeric() || (c > '\u{bf}' && c.is_alphabetic());
        let words = label.split(|c| !letter(c)).filter(|word| !word.is_empty());
        let mut id = Vec::from_iter(words).join("-").to_lowercase();
        if !id.starts_with(char::is_alphabetic) {
            id = format!("object-{id}");
        }
        loop {
            let count = self.names.entry(id.clone()).or_default();
            *count += 1;
            let own = match *count {
                1 => id.clone(),
                count => format!("{id}-{count}"),
            };
            let label = match *count {
                1 => label.to_string(),
                count => format!("{label} {count}"),
            };
            if own == id || !self.names.contains_key(&own) {
                self.names.entry(own.clone()).or_insert(1);
                return (own, label);
            }
        }
    }

    /// A layer of Inkscape, which is a group everywhere else. An empty one is left out.
    fn layer(&mut self, label: &str, fill: impl FnOnce(&mut Self)) {
        let (id, label) = self.name(label);
        let before = self.body.len();
        fill(self);
        if self.body.len() > before {
            let start = format!("<g inkscape:groupmode=\"layer\"{}>\n", about(&id, &label));
            self.body.insert_str(before, &start);
            self.body += "</g>\n";
        }
    }

    fn area(&mut self, label: &str, area: &Rect, color: [u8; 3]) {
        let (id, label) = self.name(label);
        let (about, bounds) = (about(&id, &label), bounds(area));
        self.body += &format!("<rect{about}{bounds} fill=\"{}\"/>\n", hex(color));
    }

    fn path(&mut self, label: &str, path: &str, look: &str) {
        let (id, label) = self.name(label);
        let about = about(&id, &label);
        self.body += &format!("<path{about} {look} d=\"{path}\"/>\n");
    }

    fn picture(&mut self, label: &str, picture: &RgbaImage, area: &Rect) {
        let (id, label) = self.name(label);
        self.body += &embedded(picture, area, &about(&id, &label));
    }

    /// One color, or a picture.
    fn ground(&mut self, finish: &Finish, sheet: &Sheet) {
        let all = self.all();
        self.layer("Background", |file| match (sheet.backdrop, finish.ground) {
            (Some(backdrop), _) => {
                file.picture("Picture", &backdrop.seen(file.size), &all);
            }
            (_, Some(color)) => file.area("Color", &all, color),
            _ => {}
        });
    }

    /// Paper and wires.
    fn below(&mut self, setting: &Setting, finish: &Finish) {
        let size = self.size.map(|side| side as f32);
        let short = size[0].min(size[1]);
        self.layer("Setting", |file| {
            if let Some(paper) = &setting.paper {
                let step = SOFT * short / (4.0 * SMOOTH);
                let [width, height] = size.map(|side| (side / step).ceil().max(1.0));
                let mut shadow = RgbaImage::new(width as u32, height as u32);
                each_pixel(&mut shadow, |p, _| {
                    below_paper(paper, p * step, short, finish)
                });
                let area = Rect {
                    left: 0.0,
                    top: 0.0,
                    right: width * step,
                    bottom: height * step,
                };
                file.picture("Shadow of the paper", &shadow, &area);
                let color = hex(finish.paper.unwrap_or(HEART));
                let look = format!("fill=\"{color}\" fill-rule=\"evenodd\"");
                file.path("Paper", &closed(&paper.edges(), |p| p), &look);
            }
            let ink = hex(ink(finish.on()));
            for wire in &setting.wires {
                let [a, b, c] = wire.0.map(point);
                let look = format!(
                    "fill=\"none\" stroke=\"{ink}\" stroke-width=\"{}\"",
                    digits(wire.1)
                );
                file.path("Wire", &format!("M{a}Q{b} {c}"), &look);
            }
        });
    }

    /// A mat, names and a title.
    fn above(&mut self, setting: &Setting, finish: &Finish) {
        if let Some(mat) = setting.mat {
            let edges = [self.all(), mat].map(|area| area.corners().to_vec());
            let color = hex(finish.paper.unwrap_or(MAT));
            let look = format!("fill=\"{color}\" fill-rule=\"evenodd\"");
            self.path("Mat", &closed(&edges, |p| p), &look);
        }
        for (layer, is_title) in [("Names", false), ("Title", true)] {
            self.layer(layer, |file| {
                let captions = setting.captions.iter();
                for caption in captions.filter(|caption| caption.bird.is_none() == is_title) {
                    let written = setting.written(caption, finish);
                    let path = curves(&written.line.curves);
                    match &written.below {
                        Below::Nothing => {}
                        Below::Line { color, width } => {
                            let color = hex(*color);
                            let look = format!(
                                "fill=\"{color}\" stroke=\"{color}\" stroke-width=\"{:.2}\" \
                                 stroke-linejoin=\"round\"",
                                2.0 * width
                            );
                            file.path(&format!("Edge of {}", caption.text), &path, &look);
                        }
                        Below::Soft(soft) => {
                            if let Some((picture, area)) = light(&written.line.edges, soft) {
                                let label = format!("Shade of {}", caption.text);
                                file.picture(&label, &picture, &area);
                            }
                        }
                    }
                    let mut look = format!("fill=\"{}\"", hex(written.color));
                    if written.opacity < 1.0 {
                        look += &format!(" fill-opacity=\"{}\"", written.opacity);
                    }
                    file.path(&caption.text, &path, &look);
                }
            });
        }
    }

    /// Birds from back to front, unless they are in a ring.
    fn birds(&mut self, birds: &[Bird], places: &[Place], finish: &Finish, ring: Option<&Around>) {
        let typical = typical(birds, places);
        // A cutout that several objects show is in the file once.
        let mut counts = BTreeMap::new();
        for place in places {
            *counts.entry(place.bird).or_insert(0) += 1;
        }
        counts.retain(|bird, count| *count > 1 && !self.repeated.contains_key(bird));
        for bird in counts.into_keys() {
            let (id, _) = self.name(&format!("{} cutout", self.labels[bird]));
            self.shared += &cutout(&birds[bird], &format!(" id=\"{id}\""));
            self.repeated.insert(bird, id);
        }
        let mut order = Vec::from_iter(0..places.len());
        if ring.is_some_and(|ring| ring.is_under) {
            order.reverse();
        }
        let label = |k: &usize| self.labels[places[*k].bird].clone();
        let labels = Vec::from_iter(order.iter().map(label));
        let names = Vec::from_iter(labels.iter().map(|label| self.name(label)));
        let object = |(k, (id, label)): (usize, &(String, String))| {
            let place = &places[order[k]];
            let bird = &birds[place.bird];
            let shown = match self.repeated.get(&place.bird) {
                Some(cutout) => format!("<use xlink:href=\"#{cutout}\"/>\n"),
                None => cutout(bird, " inkscape:label=\"Picture\""),
            };
            let mut content = around(bird, place, typical, finish) + &shown;
            let mut clip = String::new();
            let hidden = ring.and_then(|ring| hidden(birds, places, ring, &order[..=k]));
            if let Some(path) = hidden {
                clip = format!(
                    "<clipPath id=\"{id}-clip\"><path clip-rule=\"evenodd\" d=\"{path}\"/></clipPath>\n"
                );
                content = format!("<g clip-path=\"url(#{id}-clip)\">\n{content}</g>\n");
            }
            let (about, turned) = (about(id, label), transform(bird, place));
            let title = title(bird, label);
            let object = format!("<g{about} transform=\"{turned}\">\n{title}{content}</g>\n");
            (clip, object)
        };
        let objects = names.par_iter().enumerate().map(object);
        for (clip, object) in Vec::from_par_iter(objects) {
            self.shared += &clip;
            self.body += &object;
        }
    }

    fn text(self) -> String {
        let [width, height] = self.size;
        let title = escaped(self.title.unwrap_or("Collage"));
        let about = metadata(&title, self.credits);
        let shared = match self.shared.as_str() {
            "" => String::new(),
            shared => format!("<defs>\n{shared}</defs>\n"),
        };
        // `beaker::outputs::save_svg` adds something after the first line.
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:xlink=\"http://www.w3.org/1999/xlink\" \
             xmlns:inkscape=\"http://www.inkscape.org/namespaces/inkscape\" \
             width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\">\n\
             <title>{title}</title>\n{about}{shared}{}</svg>\n",
            self.body
        )
    }
}

/// The name of a bird in a list of objects.
fn label(bird: &Bird) -> String {
    let names = bird.about.names.as_ref();
    let name = names.map(|names| names.english.as_deref().unwrap_or(&names.scientific));
    let name = name.filter(|name| !name.trim().is_empty());
    let mut letters = name.unwrap_or("bird").chars();
    let first = letters.next().into_iter().flat_map(char::to_uppercase);
    first.collect::<String>() + letters.as_str()
}

/// What browsers show if the pointer rests on a bird.
fn title(bird: &Bird, label: &str) -> String {
    let names = bird
        .about
        .names
        .as_ref()
        .filter(|names| names.english.is_some() && !names.scientific.is_empty());
    let scientific = names.map(|names| format!(" ({})", names.scientific));
    let text = escaped(&format!("{label}{}", scientific.unwrap_or_default()));
    format!("<title>{text}</title>\n")
}

/// Text for XML. Characters that XML does not allow are left out.
fn escaped(text: &str) -> String {
    let mut safe = String::new();
    for c in text.chars() {
        match c {
            '&' => safe += "&amp;",
            '<' => safe += "&lt;",
            '>' => safe += "&gt;",
            '"' => safe += "&quot;",
            '\t' | '\n' | '\r' => safe.push(' '),
            '\u{fffe}' | '\u{ffff}' => {}
            c if c < ' ' => {}
            c => safe.push(c),
        }
    }
    safe
}

fn about(id: &str, label: &str) -> String {
    format!(" id=\"{id}\" inkscape:label=\"{}\"", escaped(label))
}

/// With two digits after the point, and without zeros at the end.
fn digits(number: f32) -> String {
    let text = format!("{number:.2}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" { "0" } else { text }.to_string()
}

fn point(p: Point) -> String {
    format!("{} {}", digits(p.x), digits(p.y))
}

fn bounds(area: &Rect) -> String {
    let size = area.size();
    let [x, y, width, height] = [area.left, area.top, size.x, size.y].map(digits);
    format!(" x=\"{x}\" y=\"{y}\" width=\"{width}\" height=\"{height}\"")
}

/// Closed lines as one path.
fn closed(lines: &[Vec<Point>], to: impl Fn(Point) -> Point) -> String {
    let mut path = String::new();
    for line in lines {
        for (k, p) in line.iter().enumerate() {
            path += if k == 0 { "M" } else { "L" };
            path += &point(to(*p));
        }
        path += "Z";
    }
    path
}

/// Letters as one path. Each curve starts where the one before it ends, or begins a new line.
fn curves(curves: &[Vec<Point>]) -> String {
    let mut path = String::new();
    let mut at = None;
    for curve in curves {
        let [first, others @ ..] = &curve[..] else {
            continue;
        };
        if at != Some(*first) {
            path += if at.is_some() { "ZM" } else { "M" };
            path += &point(*first);
        }
        path += ["L", "Q", "C"][others.len().clamp(1, 3) - 1];
        path += &Vec::from_iter(others.iter().map(|p| point(*p))).join(" ");
        at = others.last().copied();
    }
    if at.is_some() {
        path += "Z";
    }
    path
}

/// Brings a cutout, whose middle is at 0, to its place.
fn transform(bird: &Bird, place: &Place) -> String {
    let scale = place.size / bird.unit;
    let mut text = format!("translate({},{})", digits(place.at.x), digits(place.at.y));
    if place.turn != 0.0 {
        text += &format!(" rotate({})", digits(place.turn));
    }
    let across = if place.is_mirrored { -scale } else { scale };
    write!(text, " scale({across:.5},{scale:.5})").expect("a string takes everything");
    text
}

/// An `<image>` with the picture in it.
fn embedded(picture: &RgbaImage, area: &Rect, about: &str) -> String {
    let mut bytes = Vec::new();
    let (width, height) = picture.dimensions();
    let is_opaque = picture.pixels().all(|pixel| pixel.0[3] == 255);
    let encoded = if is_opaque {
        let encoder = JpegEncoder::new_with_quality(&mut bytes, QUALITY);
        let flat = DynamicImage::from(picture.clone()).into_rgb8();
        flat.write_with_encoder(encoder)
    } else {
        let mut picture = picture.clone();
        // What nobody sees would take as much room as the bird.
        let hidden = picture.pixels_mut().filter(|pixel| pixel.0[3] == 0);
        hidden.for_each(|pixel| *pixel = Rgba([0; 4]));
        let (how, filter) = (CompressionType::Default, FilterType::Adaptive);
        let encoder = PngEncoder::new_with_quality(&mut bytes, how, filter);
        encoder.write_image(&picture, width, height, image::ExtendedColorType::Rgba8)
    };
    encoded.expect("a canvas is small enough for both formats");
    let kind = if is_opaque { "jpeg" } else { "png" };
    let bounds = bounds(area);
    let data = BASE64_STANDARD.encode(bytes);
    format!(
        "<image{about}{bounds} preserveAspectRatio=\"none\" \
         xlink:href=\"data:image/{kind};base64,{data}\"/>\n"
    )
}

fn cutout(bird: &Bird, about: &str) -> String {
    let (width, height) = bird.pixels.dimensions();
    let area = Rect {
        left: -bird.middle.x,
        top: -bird.middle.y,
        right: width as f32 - bird.middle.x,
        bottom: height as f32 - bird.middle.y,
    };
    embedded(&bird.pixels, &area, about)
}

/// What a clip leaves of the last of these birds in a ring, in pixels of its cutout: all except for the parts on which the birds
/// before it lie at that point of the ring. `None` if it is whole.
fn hidden(birds: &[Bird], places: &[Place], ring: &Around, drawn: &[usize]) -> Option<String> {
    let (own, before) = drawn.split_last()?;
    let place = &places[*own];
    let bird = &birds[place.bird];
    let bounds = place.bounds(bird).grown(1.0);
    let step = bounds.size().x.max(bounds.size().y) / CLIP;
    let [columns, rows] = [bounds.size().x, bounds.size().y].map(|side| (side / step) as usize + 1);
    let corner = Point::new(bounds.left, bounds.top);
    let to_canvas = |p: Point| corner + p * step;
    let frames = Vec::from_iter(places.iter().map(Place::frame));
    // How far a bird is from hiding what is below it at a point.
    let clear = |k: usize, p: Point| {
        let bird = &birds[places[k].bird];
        let pixel = frames[k].to_bird(p) * bird.unit + bird.middle - Point::new(0.5, 0.5);
        let pixel = interpolate_bilinear(&*bird.pixels, pixel.x, pixel.y);
        OPAQUE - pixel.map_or(0.0, |pixel| f32::from(pixel.0[3]))
    };
    let values = (0..columns * rows).map(|k| {
        let p = Point::new((k % columns) as f32 + 0.5, (k / columns) as f32 + 0.5);
        let p = to_canvas(p);
        let above = ring.order(p).skip_while(|k| k != own).skip(1);
        let above = above.filter(|k| before.contains(k));
        above.map(|k| clear(k, p)).fold(OPAQUE, f32::min)
    });
    let edges = contours(&Vec::from_iter(values), columns).into_iter();
    let edges = Vec::from_iter(edges.map(|line| simplified(&line, EXACT)));
    let far = 4 * bird.pixels.width().max(bird.pixels.height());
    let to_bird = |p: Point| frames[*own].to_bird(to_canvas(p)) * bird.unit;
    let path = closed(&edges, to_bird);
    (!path.is_empty()).then(|| format!("M-{far} -{far}H{far}V{far}H-{far}Z{path}"))
}

/// The shadow and the border of a bird, in pixels of its cutout.
fn around(bird: &Bird, place: &Place, typical: f32, finish: &Finish) -> String {
    let has_any = finish.border > 0.0 || finish.shadow > 0.0;
    if bird.is_decoration || !has_any {
        return String::new();
    }
    let sides = [bird.pixels.width(), bird.pixels.height()].map(|side| side as f32);
    let scale = FINE / sides[0].max(sides[1]);
    let upright = Place::new(place.bird, bird.middle * scale, bird.unit * scale);
    let typical = typical * upright.size / place.size;
    let (sticker, border) = Sticker::in_light(bird, &upright, typical, finish, place.stance());
    let own = sides.map(|side| side / (side * scale).round().max(1.0));
    let corner = Point::new(sticker.corner[0] as f32, sticker.corner[1] as f32);
    let to_bird = |p: Point| {
        let p = p + corner;
        Point::new(p.x * own[0], p.y * own[1]) - bird.middle
    };
    let mut text = String::new();
    if let Some(shadow) = &sticker.shadow {
        let end = Point::new(shadow.width() as f32, shadow.height() as f32);
        let (first, last) = (to_bird(Point::default()), to_bird(end));
        let area = Rect {
            left: first.x,
            top: first.y,
            right: last.x,
            bottom: last.y,
        };
        let soft = reduced(shadow, SMOOTH / (NARROW * upright.size));
        text += &embedded(&soft, &area, " inkscape:label=\"Shadow\"");
    }
    if let Some(border) = border {
        let level = Vec::from_iter(border.iter().map(|opacity| 127.5 - f32::from(*opacity)));
        let lines = contours(&level, sticker.pixels.width() as usize).into_iter();
        let lines = Vec::from_iter(lines.map(|line| simplified(&line, EXACT)));
        let (path, color) = (closed(&lines, to_bird), hex(finish.border_color));
        text += &format!(
            "<path inkscape:label=\"Edge\" fill=\"{color}\" fill-rule=\"evenodd\" d=\"{path}\"/>\n"
        );
    }
    text
}

/// A shadow with fewer pixels.
fn reduced(shadow: &GrayImage, times: f32) -> RgbaImage {
    let sides = [shadow.width(), shadow.height()];
    let [width, height] = sides.map(|side| (side as f32 * times.min(1.0)).ceil() as u32);
    let small = resize(shadow, width, height, imageops::FilterType::Triangle);
    let [r, g, b] = SHADOW;
    RgbaImage::from_fn(width, height, |x, y| {
        Rgba([r, g, b, small.get_pixel(x, y).0[0]])
    })
}

/// What is soft around letters, and where it is.
fn light(edges: &[[Point; 2]], soft: &Soft) -> Option<(RgbaImage, Rect)> {
    let letters = Rect::around(edges.iter().flatten().copied());
    let area = letters.grown(3.0 * soft.width + soft.by.length());
    // Its edge is sharper than that of a shadow.
    let scale = (2.0 * SMOOTH / soft.width).min(1.0);
    let size = area.size() * scale;
    if !(size.x >= 1.0 && size.y >= 1.0) {
        return None;
    }
    let mut picture = RgbaImage::new(size.x.ceil() as u32, size.y.ceil() as u32);
    let corner = Point::new(area.left, area.top);
    let edges = Vec::from_iter(edges.iter().map(|edge| edge.map(|p| (p - corner) * scale)));
    let soft = Soft {
        width: soft.width * scale,
        by: soft.by * scale,
        ..*soft
    };
    halo(&mut picture, &edges, &soft);
    let size = Point::new(picture.width() as f32, picture.height() as f32) * (1.0 / scale);
    let area = Rect {
        right: area.left + size.x,
        bottom: area.top + size.y,
        ..area
    };
    Some((picture, area))
}

/// The title and the origin of all parts, which Inkscape shows under Document Properties. `title` is escaped.
fn metadata(title: &str, credits: &[Credit]) -> String {
    let known = credits
        .iter()
        .filter(|credit| !credit.by().is_empty() || credit.title.is_some());
    let known = Vec::from_iter(known);
    let all = known.iter().map(|credit| escaped(&credit.to_string()));
    let all = match &Vec::from_iter(all)[..] {
        [] => String::new(),
        all => format!("<dc:description>{}</dc:description>\n", all.join("; ")),
    };
    let parts = known.iter().map(|credit| {
        let element = |name: &str, text: Option<&str>| {
            let text = text.map(|text| format!("<dc:{name}>{}</dc:{name}>", escaped(text)));
            text.unwrap_or_default()
        };
        let name = credit.title.as_deref().unwrap_or(&credit.name);
        // A photo without a title is called like its file, which is nobody's business.
        let name = (!credit.is_photo() || credit.title.is_some()).then_some(name);
        let author = credit.author.as_deref().map(|author| {
            let author = escaped(author);
            format!("<dc:creator><cc:Agent><dc:title>{author}</dc:title></cc:Agent></dc:creator>")
        });
        let license = credit.license_page();
        let license =
            license.map(|page| format!("<cc:license rdf:resource=\"{}\"/>", escaped(&page)));
        format!(
            "<dc:relation><cc:Work>{}{}{}{}{}{}</cc:Work></dc:relation>\n",
            element("title", name),
            author.unwrap_or_default(),
            element("date", credit.year.as_deref()),
            element("rights", credit.terms()),
            element("source", credit.source.as_deref()),
            license.unwrap_or_default()
        )
    });
    let parts = String::from_iter(parts);
    format!(
        "<metadata>\n<rdf:RDF xmlns:rdf=\"http://www.w3.org/1999/02/22-rdf-syntax-ns#\" \
         xmlns:dc=\"http://purl.org/dc/elements/1.1/\" xmlns:cc=\"http://creativecommons.org/ns#\">\n\
         <cc:Work rdf:about=\"\">\n<dc:format>image/svg+xml</dc:format>\n\
         <dc:title>{title}</dc:title>\n{all}{parts}</cc:Work>\n</rdf:RDF>\n</metadata>\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bird::Names;
    use crate::credit::{Kind, Role};
    use crate::title::Title;
    use crate::{arrange, made_up, Layout, Style};
    use roxmltree::{Document, Node};

    const SIZE: [u32; 2] = [300, 200];

    fn named(count: u32, name: &str) -> Vec<Bird> {
        let mut birds = made_up::birds(count as usize);
        for bird in &mut birds {
            bird.about.names = Some(Names {
                english: Some(name.into()),
                scientific: "Troglodytes troglodytes".into(),
                ..Names::default()
            });
        }
        birds
    }

    fn with_id<'a>(file: &'a Document, id: &str) -> Node<'a, 'a> {
        let mut nodes = file.descendants();
        let found = nodes.find(|node| node.attribute("id") == Some(id));
        found.unwrap_or_else(|| panic!("no {id}"))
    }

    #[test]
    fn each_bird_is_an_object_with_its_name() {
        let birds = named(3, "Rock & <Roll> Wren");
        let title = Title {
            text: "Birds & \"Bees\"".into(),
            ..Title::default()
        };
        let style = Style::of(Layout::Packed);
        let arranged = arrange(&birds, SIZE, &style, &|_| true).unwrap();
        let arranged = arranged.titled(&title, SIZE);
        let credit = Credit {
            kind: Some(Kind::Photo),
            author: Some("A <b>".into()),
            license: Some("CC BY 4.0".into()),
            ..Credit::of(Role::Photo, "secret.jpg")
        };
        let sheet = Sheet {
            title: Some(&title.text),
            credits: &[credit, Credit::of(Role::Background, "hidden.jpg")],
            ..Sheet::default()
        };
        let text = arranged.svg(&birds, &Finish::default(), &sheet);
        let file = Document::parse(&text).unwrap();
        assert!(!text.contains(".jpg"), "the name of a file");
        assert!(text.contains("licenses/by/4.0/"));
        for (k, place) in arranged.places.iter().enumerate() {
            let id = "rock-roll-wren".to_string();
            let id = if k == 0 {
                id
            } else {
                format!("{id}-{}", k + 1)
            };
            let bird = with_id(&file, &id);
            let kinds = bird.children().filter(Node::is_element);
            let kinds = Vec::from_iter(kinds.map(|node| node.tag_name().name()));
            assert_eq!(kinds, ["title", "image", "path", "image"]);
            let told = bird.first_element_child().unwrap().text().unwrap();
            assert!(told.starts_with("Rock & <Roll> Wren"), "{told}");
            assert!(told.ends_with("(Troglodytes troglodytes)"), "{told}");
            let turned = bird.attribute("transform").unwrap();
            assert_eq!(turned.contains("scale(-"), place.is_mirrored, "{turned}");
        }
        let color = with_id(&file, "color").attribute("fill");
        assert_eq!(color, Some("#f3ecdf"));
        let letters = with_id(&file, "birds-bees").attribute("d").unwrap();
        assert!(
            letters.starts_with('M') && letters.contains('Q'),
            "{letters}"
        );
    }

    #[test]
    fn a_ring_shows_one_cutout_many_times_and_closes() {
        let birds = named(1, "Wren");
        let pattern = crate::Pattern::Rosette;
        let drawn = pattern.picture(&birds, [200, 200], &Default::default(), &|_| true);
        let drawn = drawn.unwrap();
        let text = super::pattern(
            [200, 200],
            &birds,
            &drawn.layers,
            &drawn.finish,
            &Sheet::default(),
        );
        let file = Document::parse(&text).unwrap();
        let count = |name| {
            let nodes = file.descendants();
            nodes.filter(|node| node.has_tag_name(name)).count()
        };
        let places = drawn.layers.iter().map(|layer| layer.places.len());
        let svg = "http://www.w3.org/2000/svg";
        assert_eq!(count((svg, "use")), places.sum::<usize>());
        assert_eq!(count((svg, "image")), 1);
        // Birds that come later are not on top of all others everywhere.
        assert!(count((svg, "clipPath")) > 0);
    }

    #[test]
    fn other_designs_are_one_picture() {
        let picture = RgbaImage::from_pixel(30, 20, Rgba([1, 2, 3, 255]));
        let text = one_picture(&picture.into(), &Sheet::default());
        let file = Document::parse(&text).unwrap();
        let data = with_id(&file, "picture").attribute(("http://www.w3.org/1999/xlink", "href"));
        assert!(data.unwrap().starts_with("data:image/jpeg;base64,"));
    }
}
