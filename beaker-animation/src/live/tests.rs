//! The opposite of what writes a file, in the same steps as `player.js`, so that the tests see what a browser gets.

use std::collections::BTreeMap;
use std::sync::Arc;

use beaker_collage::bough::{self, Planted};
use beaker_collage::image::{Rgb, RgbImage, Rgba, RgbaImage};
use beaker_collage::pose::Pose::{Flying, InVegetation, InWater, OnGround};
use beaker_collage::{arrange, made_up, Decoration, Layout, Scenery, Sizes, Style};

use super::curves::between;
use super::*;
use crate::scene::air::Air;
use crate::scene::paint::skin;
use crate::scene::{Choice, Home, Paper, Plant, Plot, Scene, Stage};
use crate::{Lively, Rig, Skin, Wish};

struct Reader<'a> {
    bytes: &'a [u8],
    range: u64,
    code: u64,
    sets: Vec<(Vec<u64>, [usize; 2], usize)>,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        let code = (bytes[1..5].iter()).fold(0, |code, byte| code << 8 | u64::from(*byte));
        Self {
            bytes: &bytes[5..],
            range: u64::from(u32::MAX),
            code,
            sets: vec![(vec![2048; 195 + 576], [0; 2], 0); 5],
        }
    }

    fn bit(&mut self, set: usize, at: usize) -> bool {
        let chance = &mut self.sets[set].0[at];
        let bound = (self.range >> 12) * *chance;
        let is = self.code >= bound;
        if is {
            (self.code, self.range) = (self.code - bound, self.range - bound);
            *chance -= *chance >> 5;
        } else {
            self.range = bound;
            *chance += (4096 - *chance) >> 5;
        }
        while self.range < 1 << 24 {
            let (next, rest) = self.bytes.split_first().unwrap_or((&0, &[]));
            (self.code, self.range) = (self.code << 8 | u64::from(*next), self.range << 8);
            self.bytes = rest;
        }
        is
    }

    fn number(&mut self, sort: Sort) -> i32 {
        let set = sort as usize;
        let (_, last, sign) = self.sets[set];
        let near = 24 * (last[0] + last[1]).div_ceil(2).min(7);
        let long = (0..).find(|k| !self.bit(set, near + k)).unwrap();
        self.sets[set].1 = [long, last[0]];
        if long == 0 {
            return 0;
        }
        let bits = (0..long - 1).rev();
        let size = bits.fold(1, |size, k| {
            2 * size + i32::from(self.bit(set, 195 + 24 * long + k))
        });
        let is_negative = self.bit(set, 192 + sign);
        self.sets[set].2 = if is_negative { 2 } else { 1 };
        if is_negative {
            -size
        } else {
            size
        }
    }

    fn count(&mut self) -> usize {
        self.number(Sort::Counts).try_into().unwrap()
    }

    fn row(&mut self, sort: Sort, count: usize) -> Vec<i32> {
        let order = self.count();
        let mut row: Vec<i32> = Vec::new();
        for k in 0..count {
            let at = |back: usize| k.checked_sub(back).map_or(0, |k| row[k]);
            let guess = [0, at(1), 2 * at(1) - at(2)][order];
            let off = self.number(sort);
            row.push(guess + off);
        }
        row
    }
}

/// Everything that moves in a file.
struct Film {
    /// The shapes and the triangles of each mesh.
    meshes: Vec<(Vec<Row>, Vec<[i32; 3]>)>,
    things: Vec<Found>,
    orders: Vec<(f32, Vec<usize>)>,
}

struct Found {
    mesh: usize,
    /// `None` if it moves like the first thing. For each side and each shape.
    curves: Option<[Vec<Vec<f32>>; 3]>,
}

impl Film {
    fn read(bytes: &[u8]) -> Self {
        let mut from = Reader::new(bytes);
        let meshes = (0..from.count()).map(|_| {
            let [vertices, triangles, more] = [(); 3].map(|()| from.count());
            let places = [(); 2].map(|()| from.row(Sort::Places, vertices));
            let corners = [(); 3].map(|()| from.row(Sort::Corners, triangles));
            let triangles = (0..triangles).map(|k| {
                let [a, b, c] = [0, 1, 2].map(|side| corners[side][k]);
                [a, a + b, a + c]
            });
            let triangles = triangles.collect();
            let fractions = |row: Vec<i32>, bits: usize| {
                let scale = (1 << bits) as f32;
                Row::from_iter(row.into_iter().map(|number| number as f32 / scale))
            };
            let mut shapes = vec![vec![1.0; vertices]];
            shapes.extend(places.map(|row| fractions(row, 12)));
            for _ in 0..more {
                let bits = from.count();
                shapes.push(fractions(from.row(Sort::Shapes, vertices), bits));
            }
            (shapes, triangles)
        });
        let meshes = Vec::from_iter(meshes);
        let frames = from.count();
        let things = (0..from.count()).map(|_| {
            let [_, mesh, moves] = [(); 3].map(|()| from.count());
            let mut curve = || {
                let count = match from.count() {
                    0 => 1,
                    sort => frames / STRIDES[sort - 1],
                };
                let row = from.row(Sort::Curves, count);
                Row::from_iter(row.into_iter().map(|number| number as f32 / 32.0))
            };
            let all = meshes[mesh].0.len();
            let curves =
                (moves == 1).then(|| [(); 3].map(|()| (0..all).map(|_| curve()).collect()));
            Found { mesh, curves }
        });
        let things = Vec::from_iter(things);
        let mut frame = 0;
        let orders = (0..from.count()).map(|_| {
            frame += from.count();
            let mut next = 0;
            let order = (0..from.count()).map(|_| {
                next += from.number(Sort::Counts) + 1;
                next as usize - 1
            });
            (frame as f32 / frames as f32, order.collect())
        });
        Self {
            orders: orders.collect(),
            meshes,
            things,
        }
    }

    /// The places and the opacities of all vertices of each thing that is there at a moment, from 0 to 1.
    fn at(&self, at: f32) -> Vec<[Row; 3]> {
        let order = self.orders.iter().rev().find(|(from, _)| *from <= at);
        let things = order.unwrap().1.iter().map(|&thing| {
            let Found { mesh, curves } = &self.things[thing];
            let curves = curves.as_ref().or(self.things[0].curves.as_ref()).unwrap();
            let shapes = &self.meshes[*mesh].0;
            [0, 1, 2].map(|side| {
                let mut sum = vec![0.0; shapes[0].len()];
                for (shape, curve) in shapes.iter().zip(&curves[side]) {
                    let share = between(curve, at);
                    for (sum, value) in sum.iter_mut().zip(shape) {
                        *sum += share * value;
                    }
                }
                sum
            })
        });
        things.collect()
    }
}

fn made(mut live: Live) -> String {
    loop {
        if let Made::All(file) = live.step().unwrap() {
            return String::from_utf8(file).unwrap();
        }
    }
}

/// The JSON in a file, and its numbers.
fn read(file: &str) -> (Value, Film) {
    let (_, scene) = file.rsplit_once("\nplay(").unwrap();
    let (scene, _) = scene.split_once(");\n").unwrap();
    let scene: Value = serde_json::from_str(scene).unwrap();
    let text = scene["numbers"].as_str().unwrap();
    let letters = ('A'..='Z')
        .chain('a'..='z')
        .chain('0'..='9')
        .chain(['+', '/']);
    let values = BTreeMap::from_iter(letters.zip(0_u32..));
    let mut bytes = Vec::new();
    for four in Vec::from_iter(text.chars()).chunks(4) {
        let all = four
            .iter()
            .fold(0, |all, letter| all << 6 | values.get(letter).unwrap_or(&0));
        bytes.extend(
            &all.to_be_bytes()[1..4 - four.iter().filter(|letter| **letter == '=').count()],
        );
    }
    let film = Film::read(&bytes);
    (scene, film)
}

/// How far the vertices that can be seen are from where they should be: the farthest one in a frame, and the mean, also between
/// the frames. There, a bird that turns around quickly can be farther away for a moment. Opacities count, too.
fn off(source: &dyn Source, film: &Film) -> (f32, f32) {
    let [width, height] = source.size();
    let scale = LONG / width.max(height) as f32;
    let (mut most, mut sum, mut count) = (0.0_f32, 0.0, 0);
    let frames = (source.seconds() * curves::PER_SECOND).round();
    for k in 0..97 {
        let is_between = k % 2 == 1;
        let between = if is_between { 0.37 } else { 0.0 };
        let at = ((k as f32 * frames / 97.0).round() + between) / frames;
        let layers = source.layers(at * source.seconds());
        let shown = film.at(at);
        if layers.len() != shown.len() {
            // Something comes or goes between two frames.
            continue;
        }
        for ((_, layer), shown) in layers.iter().zip(shown) {
            for (k, p) in layer.points.iter().enumerate() {
                let opacity = layer.opacity.get(k).copied().unwrap_or(1.0);
                let off = Point::new(p.x * scale - shown[0][k], p.y * scale - shown[1][k]).length();
                // Something faint can be a little wrong.
                let off = (off * opacity).max(OPAQUE * (opacity - shown[2][k] / OPAQUE).abs());
                if !is_between {
                    most = most.max(off);
                }
                sum += off;
                count += 1;
            }
        }
    }
    (most, sum / count as f32)
}

/// A bird that turns and beats its wings quickly, and something else that is only there now and then.
struct Juggler;

impl Source for Juggler {
    fn size(&self) -> [u32; 2] {
        [420, 280]
    }

    fn seconds(&self) -> f32 {
        20.0
    }

    fn layers(&self, time: f32) -> Vec<(Name, Layer)> {
        let turn = |times: f32| {
            let (sin, cos) = libm::sincosf(std::f32::consts::TAU * times * time / 20.0);
            Point::new(cos, sin)
        };
        let (way, beat) = (turn(1.0), turn(90.0).x);
        let places = self.mesh(Look::Bird(0)).unwrap().places.into_iter();
        let bird = Layer {
            points: Vec::from_iter(places.map(|p| {
                let p = (p - Point::new(0.5, 0.5)) * 80.0;
                let p = p + Point::new(0.0, 0.002 * beat * p.x * p.x);
                Point::new(
                    210.0 + 90.0 * way.x + p.x * way.x - p.y * way.y,
                    140.0 + 60.0 * way.y + p.x * way.y + p.y * way.x,
                )
            })),
            ..Layer::new(Look::Bird(0))
        };
        let mut layers = vec![([0; 4], still(self.size())), ([1, 0, 0, 0], bird)];
        if (5.0..6.0).contains(&time) {
            let triangle = [Point::default(), Point::new(9.0, 0.0), Point::new(0.0, 9.0)];
            let plain = Layer {
                points: Vec::from(triangle.map(|p| p * (time - 4.0) + Point::new(10.0, 10.0))),
                opacity: vec![0.5 * (time - 5.0), 1.0, 0.0],
                triangles: vec![[0, 1, 2]],
                ..Layer::new(Look::Plain([1, 2, 3]))
            };
            layers.insert(1, ([2, 0, 0, 0], plain));
        }
        layers.push(([3, 0, 0, 0], Layer::new(Look::Front)));
        layers
    }

    fn mesh(&self, look: Look) -> Option<Mesh> {
        let places = (0..81).map(|k| Point::new((k % 9) as f32 / 8.0, (k / 9) as f32 / 8.0));
        match look {
            Look::Stage => Some(Mesh::square()),
            Look::Bird(_) => Some(Mesh {
                places: places.collect(),
                triangles: vec![[0, 1, 9], [1, 10, 9]],
            }),
            _ => None,
        }
    }

    fn picture(&self, look: Look) -> Result<Picture> {
        let cutout = RgbaImage::from_fn(8, 8, |x, y| {
            Rgba([200, 90, 30, if x > y { 255 } else { 0 }])
        });
        Ok(match look {
            Look::Plain(color) => Picture::Color(color),
            Look::Front => Picture::Same {
                look: Look::Stage,
                mask: File::mask(&cutout)?,
            },
            _ => Picture::cutout(&cutout)?,
        })
    }
}

fn about() -> About {
    About {
        title: "Two */ <b>birds".into(),
        text: "An \"owl\" & </script>".into(),
        credits: vec![Scenery::Dunes.credit()],
    }
}

#[test]
fn a_file_has_everything_that_moves() {
    let file = made(Live::new(Box::new(Juggler), about(), Kind::Script));
    let (scene, film) = read(&file);
    let (most, mean) = off(&Juggler, &film);
    assert!(most < 0.9 && mean < 0.25, "{most}, {mean}");
    // It is turned, and bent in two directions. This needs few shapes, and few numbers: a second is about 100 bytes.
    let shapes = Vec::from_iter(film.meshes.iter().map(|(shapes, _)| shapes.len()));
    assert!(shapes.iter().all(|count| *count <= 5), "{shapes:?}");
    assert!(scene["numbers"].as_str().unwrap().len() < 6000);
    assert_eq!(film.meshes[1].1, [[0, 1, 9], [1, 10, 9]]);
    // The stage, the bird, what moves like the stage, and the triangle that comes and goes.
    let orders = Vec::from_iter(film.orders.iter().map(|(_, order)| order.len()));
    assert_eq!(orders, [3, 4, 3]);
    assert!((film.orders[1].0 - 0.25).abs() < 0.01);
    assert_eq!(scene["size"], json!([420, 280]));
    assert_eq!(scene["pictures"][2]["like"], 0);
    assert_eq!(scene["pictures"][3]["color"], json!([1, 2, 3]));
}

#[test]
fn texts_cannot_break_a_file() {
    let script = made(Live::new(Box::new(Juggler), about(), Kind::Script));
    let (comment, rest) = script.split_once("*/").unwrap();
    assert!(comment.starts_with("/* Two * / b>birds. Made with beaker"));
    assert!(
        comment.contains("Photo by Peter Heeling · CC0 https://"),
        "{comment}"
    );
    assert!(rest.starts_with("\n(() => {"), "{}", &rest[..20]);
    let page = made(Live::new(Box::new(Juggler), about(), Kind::Page));
    assert_eq!(page.matches("</script>").count(), 1);
    assert!(page.contains("<title>Two */ &lt;b>birds</title>"));
    assert!(page.contains("An &quot;owl&quot; &amp; &lt;/script></canvas>"));
    assert_eq!(read(&page).0["text"], "An \"owl\" & </script>");
    // A file never asks for anything: it has no address except for those in comments.
    let address = rest.lines().find(|line| line.contains("://"));
    assert!(address.is_none(), "{address:.200?}");
}

/// A scene with drawn birds.
fn scene(
    scenery: Scenery,
    plants: &[Decoration],
    poses: &[beaker_collage::pose::Pose],
    seconds: f32,
) -> Staged {
    let mut birds = made_up::birds(poses.len());
    for (bird, pose) in birds.iter_mut().zip(poses) {
        bird.about.pose = Some(*pose);
    }
    let skins: Arc<[Skin]> = birds.iter().map(skin).collect();
    let choice = Choice {
        keys: Vec::new(),
        stage: Some(Stage::of(scenery)),
        size: [600, 400],
        seconds,
        seed: 1,
        lively: Lively::default(),
        wind: 1.0,
        wishes: BTreeMap::new(),
        places: BTreeMap::new(),
        journeys: BTreeMap::new(),
        deeds: BTreeMap::new(),
        part: None,
        plot: Plot::Roam,
        light: 1.0,
        most: 20,
        expected: 0,
        coming: Vec::new(),
        squeeze: false,
        sizes: Sizes::Natural,
        there: Vec::new(),
        wanted: Vec::new(),
        shots: Vec::new(),
        plants: bough::stand(plants, Point::new(600.0, 400.0), 1),
    };
    let scene = Arc::new(Scene::new(&birds, &skins, &choice));
    let decoded = |file| image::load_from_memory(file).unwrap().into_rgb8();
    let air = Air::new(&scene, &decoded(scenery.origin().wind));
    let (file, picture) = (scenery.file(), decoded(scenery.file()));
    let cutout = |plant: &Plant| {
        let plant = plant.planted.decoration;
        plant.cutout(image::load_from_memory(plant.file()).unwrap().into_rgba8())
    };
    let plants = Vec::from_iter(scene.plants.iter().map(cutout));
    let staged = Staged::new(
        scene,
        &birds,
        skins,
        picture,
        Some(file.to_vec()),
        Vec::new(),
        air,
    );
    staged.unwrap().with_plants(&plants).unwrap()
}

#[test]
fn a_scene_moves_as_in_a_gif() {
    for (scenery, plants, poses) in [
        (Scenery::Dunes, vec![], [Flying, OnGround, Flying, OnGround]),
        (Scenery::River, vec![], [InWater, InWater, Flying, InWater]),
        (Scenery::Marsh, vec![Decoration::Log], [OnGround; 4]),
        (Scenery::Sky, vec![Decoration::Larch], [InVegetation; 4]),
    ] {
        let source = || scene(scenery, &plants, &poses, 12.0);
        let is_plant = |(_, layer): &(Name, Layer)| matches!(layer.look, Look::Plant(_));
        let shown = source().layers(0.0).into_iter().filter(is_plant).count();
        assert_eq!(shown, plants.len());
        let (scene, film) = read(&made(Live::new(Box::new(source()), about(), Kind::Script)));
        let (most, mean) = off(&source(), &film);
        assert!(most < 1.0 && mean < 0.1, "{scenery:?}: {most}, {mean}");
        // The picture is in it as it is, so nothing is lost.
        let stage = scene["pictures"][0]["colors"].as_str().unwrap();
        assert!(stage.starts_with("data:image/webp;base64,"));
        assert!(stage.len() > scenery.file().len() * 4 / 3);
    }
}

/// Drawn birds on a branch.
fn on_branch() -> Staged {
    let birds = made_up::birds(4);
    let style = Style::of(Layout::Branch);
    let arrangement = arrange(&birds, [600, 400], &style, &|_| true).unwrap();
    let mut paper = Paper::new([600, 400], 12.0, 1);
    paper.plants = arrangement.setting.boughs;
    let cutout = |planted: &Planted| {
        let plant = planted.decoration;
        plant.cutout(image::load_from_memory(plant.file()).unwrap().into_rgba8())
    };
    let cutouts = Vec::from_iter(paper.plants.iter().map(cutout));
    let homes = arrangement
        .places
        .iter()
        .zip(0u32..)
        .map(|(place, key)| Home {
            key,
            place: *place,
            wish: Wish::default(),
        });
    let homes = Vec::from_iter(homes);
    let birds = Vec::from_iter(homes.iter().map(|home| birds[home.place.bird].clone()));
    let skins = birds.iter().zip(&homes);
    let skins = skins.map(|(bird, home)| paper.skin(bird, Rig::of(bird), &home.place));
    let skins: Arc<[Skin]> = skins.collect();
    let scene = Arc::new(Scene::on_paper(&birds, &skins, &homes, paper));
    let below = RgbImage::from_pixel(600, 400, Rgb([200, 210, 220]));
    let staged = Staged::new(scene, &birds, skins, below, None, Vec::new(), None).unwrap();
    staged.with_plants(&cutouts).unwrap()
}

#[test]
fn a_collage_on_a_branch_moves_as_in_a_gif() {
    let clip = on_branch();
    let looks = Vec::from_iter(clip.layers(0.0).into_iter().map(|(_, layer)| layer.look));
    let plants = looks.iter().filter(|look| matches!(look, Look::Plant(_)));
    let plants = plants.count();
    assert!(
        plants > 0 && matches!(looks[plants], Look::Plant(_)),
        "{looks:?}"
    );
    assert_eq!(looks.len(), 1 + plants + 4);
    let film = read(&made(Live::new(
        Box::new(on_branch()),
        about(),
        Kind::Script,
    )))
    .1;
    let (most, mean) = off(&clip, &film);
    assert!(most < 1.0 && mean < 0.1, "{most}, {mean}");
}

#[test]
fn the_same_scene_gives_the_same_file() {
    let file = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        let source = || scene(Scenery::Sky, &[], &[Flying; 3], 4.0);
        let live = move || made(Live::new(Box::new(source()), about(), Kind::Script));
        pool.build().unwrap().install(live)
    };
    assert!(file(1) == file(3));
}

#[test]
fn curves_have_few_numbers_where_little_happens() {
    let count = 640;
    let wave = |times: f32| {
        let at = move |k: usize| std::f32::consts::TAU * times * k as f32 / count as f32;
        Vec::from_iter((0..count).map(|k| 20.0 * libm::sinf(at(k))))
    };
    let all = vec![true; count];
    assert_eq!(fewer(vec![1.5; count], &all, 0.1), [48]);
    assert_eq!(fewer(wave(1.0), &all, 0.1).len(), 40);
    assert_eq!(fewer(wave(40.0), &all, 0.1).len(), 640);
    // It jumps twice while nobody sees it, and one of these times is where the film begins again.
    let mut jumps = vec![3.0; count];
    jumps[300..].fill(90.0);
    let mut seen = all.clone();
    for unseen in [0..50, 250..350, 590..640] {
        seen[unseen].fill(false);
    }
    assert_eq!(fewer(jumps.clone(), &all, 0.1).len(), 640);
    let few = fewer(jumps, &seen, 0.1);
    assert!(few.len() < 640);
    let few = Vec::from_iter(few.into_iter().map(|number| number as f32 / 32.0));
    for k in (0..count).filter(|k| seen[*k]) {
        let right = if k < 300 { 3.0 } else { 90.0 };
        assert!(
            (between(&few, k as f32 / count as f32) - right).abs() < 0.2,
            "{k}"
        );
    }
}

#[test]
fn a_cutout_keeps_its_colors_up_to_the_edge() {
    // White where it is transparent, as in many cutouts.
    let bird = RgbaImage::from_fn(64, 64, |x, y| {
        let is_bird = (16..48).contains(&x) && (16..48).contains(&y);
        Rgba(if is_bird {
            [120, 60, 20, 255]
        } else {
            [255, 255, 255, 0]
        })
    });
    let Picture::Colors { file, mask, .. } = Picture::cutout(&bird).unwrap() else {
        panic!()
    };
    let colors = image::load_from_memory(&file.bytes).unwrap().into_rgb8();
    for pixel in colors.pixels() {
        assert!(
            pixel
                .0
                .iter()
                .zip([120, 60, 20])
                .all(|(a, b)| a.abs_diff(b) < 6),
            "{pixel:?}"
        );
    }
    let mask = image::load_from_memory(&mask.unwrap().bytes)
        .unwrap()
        .into_rgba8();
    assert!(mask
        .pixels()
        .zip(bird.pixels())
        .all(|(a, b)| a.0[3] == b.0[3]));
}
