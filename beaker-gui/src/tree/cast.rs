//! Keep the order of the cutouts fixed for the duration of a game. The tree
//! refers to birds by position, including in its saved decisions.
use beaker::collage::{Bird, Point};
use beaker::species::Name;
use beaker::traits::{self, Gait, Life, Migration};
use beaker_animation::kit::Visitor;
use beaker_tree::scene::{Art, Move};
use beaker_tree::Trait;
use egui::{ColorImage, Context, TextureHandle};
use image::RgbaImage;
use serde::Deserialize;

include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tree/files.rs"));

#[derive(Deserialize)]
struct Portrait {
    portrait: String,
    foot: [f32; 2],
}

enum Source {
    Photo(Box<Bird>),
    Included(Portrait),
}

pub struct Sprite {
    pub visitor: Visitor,
    pub texture: TextureHandle,
}

pub struct Cast {
    pub traits: Vec<Trait>,
    pub art: Vec<Art>,
    sources: Vec<Source>,
    sprites: Vec<Option<Sprite>>,
    pub included: bool,
}

impl Cast {
    pub fn new(photos: Vec<(Bird, Option<Name>)>) -> Self {
        let included = photos.is_empty();
        let data = include_str!("../../tree/art.json");
        let examples: Vec<Trait> =
            serde_json::from_str(include_str!("../../tree/cast.json")).unwrap();
        let (traits, art, sources) = if included {
            let portraits: Vec<Portrait> = serde_json::from_str(data).unwrap();
            let art = serde_json::from_str(data).unwrap();
            (
                examples,
                art,
                portraits.into_iter().map(Source::Included).collect(),
            )
        } else {
            let mut cast = Vec::new();
            let mut art = Vec::new();
            let mut sources = Vec::new();
            for (bird, name) in photos {
                let t = name
                    .as_ref()
                    .and_then(|n| examples.iter().find(|t| t.latin == n.scientific))
                    .cloned()
                    .unwrap_or_else(|| profile(name.as_ref(), cast.len()));
                let facing = bird
                    .gaze
                    .map(|a| Point::toward(a).x)
                    .or_else(|| bird.head.map(|(p, _)| p.x))
                    .unwrap_or(1.);
                let length = traits::of(&t.latin).map(|t| t.length()).unwrap_or(22.);
                art.push(Art {
                    faces: if facing < 0. { "left" } else { "right" }.into(),
                    calibration: Some(320. / length),
                    moves: ["takeoff", "land", "dart"]
                        .into_iter()
                        .map(|name| {
                            (
                                name.to_owned(),
                                Move {
                                    duration: 0.65,
                                    ..Default::default()
                                },
                            )
                        })
                        .collect(),
                    gap: None,
                    cut: None,
                });
                cast.push(t);
                sources.push(Source::Photo(Box::new(bird)));
            }
            (cast, art, sources)
        };
        let sprites = (0..traits.len()).map(|_| None).collect();
        Self {
            traits,
            art,
            sources,
            sprites,
            included,
        }
    }

    /// Build a mesh only when the bird first comes into view.
    pub fn sprite(&mut self, ctx: &Context, i: usize) -> &Sprite {
        self.sprites[i].get_or_insert_with(|| {
            let cutout;
            let (bird, foot) = match &self.sources[i] {
                Source::Photo(bird) => (bird.as_ref(), None),
                Source::Included(p) => {
                    let name = p.portrait.trim_end_matches(".webp");
                    let bytes = BIRDS.iter().find(|b| b.0 == name).unwrap().1;
                    cutout = Bird::new(decode(bytes), Default::default()).unwrap();
                    (&cutout, Some(p.foot))
                }
            };
            let texture = upload(ctx, &self.traits[i].name, &bird.pixels);
            Sprite {
                visitor: Visitor::new(bird, foot, i as u64 + 1),
                texture,
            }
        })
    }
}

pub fn decode(bytes: &[u8]) -> RgbaImage {
    image::load_from_memory_with_format(bytes, image::ImageFormat::WebP)
        .unwrap()
        .into_rgba8()
}

pub fn upload(ctx: &Context, name: &str, image: &RgbaImage) -> TextureHandle {
    let size = [image.width() as usize, image.height() as usize];
    ctx.load_texture(
        name,
        ColorImage::from_rgba_unmultiplied(size, image),
        Default::default(),
    )
}

/// A bird without an identification can still visit a branch and feed.
fn profile(name: Option<&Name>, index: usize) -> Trait {
    let latin = name.map(|n| n.scientific.clone()).unwrap_or_default();
    let mut t = Trait {
        name: name
            .map(|n| n.english.as_ref().unwrap_or(&n.scientific).clone())
            .unwrap_or_else(|| format!("Bird {}", index + 1)),
        latin,
        proper: true,
        mass: 30,
        social: 1,
        night: false,
        migrant: 0,
        level: "mid".into(),
        food: vec!["bugs".into(), "seeds".into()],
        guild: "perch".into(),
        nest: "cup".into(),
        song: None,
    };
    let Some(b) = traits::of(&t.latin) else {
        return t;
    };
    t.mass = b.mass.round() as u32;
    t.social = if b.is_social() { 3 } else { 1 };
    t.night = b.is_nocturnal;
    t.migrant = match b.migration {
        Some(Migration::Migratory) => 2,
        Some(Migration::Partial) => 1,
        _ => 0,
    };
    let (guild, level, nest) = match b.life {
        Life::Diver => ("dive", "water", "burrow"),
        Life::Swimmer => ("walk", "water", "ground"),
        Life::Wader => ("wade", "water", "ground"),
        Life::Ground => ("walk", "ground", "ground"),
        Life::Flyer => ("fly", "sky", "reed"),
        _ if b.gait == Gait::Climbs => ("climb", "trunk", "hole"),
        _ if b
            .diet
            .is_some_and(|d| d.meat > d.invertebrates && d.meat > d.seeds) =>
        {
            ("hunt", "high", "platform")
        }
        _ => ("perch", "mid", "cup"),
    };
    t.guild = guild.into();
    t.level = level.into();
    t.nest = nest.into();
    if let Some(d) = b.diet {
        let food = [
            (
                d.invertebrates,
                if level == "water" { "mud" } else { "bugs" },
            ),
            (d.fish, "fish"),
            (d.meat.max(d.carrion), "prey"),
            (d.seeds, "seeds"),
            (d.fruit.max(d.nectar), "fruit"),
            (d.plants, "greens"),
        ];
        let meals: Vec<_> = food
            .into_iter()
            .filter(|(share, _)| *share > 0)
            .map(|(_, f)| f.to_owned())
            .collect();
        if !meals.is_empty() {
            t.food = meals;
        }
    }
    t
}
