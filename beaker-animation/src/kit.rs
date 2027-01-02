//! A single cutout on a perch, using the same mesh and gestures as an animated scene.
use crate::{manner::Manner, scene::paint::skin, Moves, Skin, State};
use beaker_collage::{geometry::Dice, Bird, Point};

/// A host can upload the cutout once and update only the positions of its vertices.
pub struct Visitor {
    pub skin: Skin,
    pub anchor: Point,
    pub uv: Vec<Point>,
    /// Length of the larger side of the original cutout, in bird units.
    pub span: f32,
    manner: Manner,
}

impl Visitor {
    /// An optional anchor gives the perch as fractions of the width and height.
    pub fn new(bird: &Bird, anchor: Option<[f32; 2]>, seed: u64) -> Self {
        let skin = skin(bird);
        let (w, h) = bird.pixels.dimensions();
        let size = Point::new(w as f32, h as f32);
        let anchor = anchor
            .map(|[x, y]| bird.to_units(Point::new(x * size.x, y * size.y)))
            .or_else(|| {
                if skin.rig.is_flying {
                    Some(skin.rig.body)
                } else {
                    skin.rig
                        .legs
                        .iter()
                        .enumerate()
                        .filter_map(|(i, _)| skin.foot(i, &crate::Pose::STILL))
                        .max_by(|a, b| a.y.total_cmp(&b.y))
                }
            })
            .unwrap_or_else(|| bird.to_units(Point::new(size.x * 0.5, size.y)));
        let uv = skin
            .rest
            .iter()
            .map(|pos| {
                let at = *pos * bird.unit + bird.middle;
                Point::new(at.x / size.x, at.y / size.y)
            })
            .collect();
        let mut manner = Manner::new(60., Moves::default(), &mut Dice::new(seed));
        manner.is_cut = skin.rig.is_cut;
        Self {
            skin,
            anchor,
            uv,
            span: size.x.max(size.y) / bird.unit,
            manner,
        }
    }

    /// Feet remain at the origin. A renderer supplies the final scale and position.
    pub fn vertices(&self, state: &State) -> Vec<Point> {
        let mut pose = self.manner.pose(state.clock, state.head, &state.begun);
        if self.skin.can_beat() {
            pose.flap(state.clock * self.skin.rig.beats(), 1.);
        }
        let mut points = self.skin.bent(&pose);
        for p in &mut points {
            *p = (*p - self.anchor) / self.span;
        }
        points
    }
}
