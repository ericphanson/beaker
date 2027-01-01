//! What has to be drawn at a moment of a scene, as plain data. Who shows a scene on a screen can make it ahead of time where
//! there is time for it, such as in a web worker, and send it as bytes to where it is drawn.

use beaker_collage::geometry::{Point, Rect};

use super::air::Air;
use super::explain::Tags;
use super::paint::{Layer, Look};
use super::Scene;
use crate::skin::Skin;

impl Scene {
    /// Everything in front of the stage, from back to front. With `air`, this begins with the stage itself, which moves in the wind.
    /// With `tags`, it includes the bones of the birds and the tags beside them.
    pub fn frame(
        &self,
        time: f32,
        skins: &[Skin],
        air: Option<&Air>,
        tags: Option<&Tags>,
    ) -> Vec<Layer> {
        let mut layers = self.layers(time, skins, air);
        if let Some(air) = air {
            layers.insert(0, air.layer(self, time));
        }
        let Some(tags) = tags else {
            return layers;
        };
        for shown in self.seen(time, skins, air) {
            let bones = skins[shown.bird].bones(&shown.pose);
            let ends = bones.iter().flat_map(|bone| &bone.ends);
            layers.push(Layer {
                points: ends.map(|end| shown.to_canvas(end.at)).collect(),
                ..Layer::new(Look::Bones(shown.bird))
            });
        }
        layers.extend(tags.places(time).map(|(text, area, opacity)| {
            let Rect {
                left,
                top,
                right,
                bottom,
            } = area;
            Layer {
                points: vec![Point::new(left, top), Point::new(right, bottom)],
                opacity: vec![opacity],
                ..Layer::new(Look::Tag(text))
            }
        }));
        layers
    }
}

/// Layers as bytes: for each of them five numbers, which are its kind, which one it is, and how long its lists are, and then the
/// lists. The kind of a shadow also says whose it is.
pub fn write(layers: &[Layer]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for layer in layers {
        let (kind, which) = match layer.look {
            Look::Bird(bird) => (0, bird as u32),
            Look::Plain([r, g, b], bird) => {
                let bird = bird.map_or(0, |bird| bird as u32 + 1);
                (1 | bird << 8, u32::from_le_bytes([r, g, b, 0]))
            }
            Look::Own(number) => (2, number as u32),
            Look::Front => (3, 0),
            Look::Bones(bird) => (4, bird as u32),
            Look::Tag(text) => (5, text as u32),
            Look::Stage => (6, 0),
        };
        let counts = [
            layer.points.len(),
            layer.opacity.len(),
            layer.triangles.len(),
        ];
        let head = [kind, which].into_iter().chain(counts.map(|n| n as u32));
        let points = layer.points.iter().flat_map(|p| [p.x, p.y]);
        let numbers = points.chain(layer.opacity.iter().copied());
        let numbers = head.chain(numbers.map(f32::to_bits));
        let numbers = numbers.chain(layer.triangles.iter().flatten().copied());
        bytes.extend(numbers.flat_map(u32::to_le_bytes));
    }
    bytes
}

/// The opposite of [`write`]. `None` if the bytes come from somewhere else.
pub fn read(bytes: &[u8]) -> Option<Vec<Layer>> {
    let numbers = bytes.as_chunks::<4>().0.iter();
    let mut rest = numbers.map(|four| u32::from_le_bytes(*four));
    let mut layers = Vec::new();
    while let Some(kind) = rest.next() {
        let [which, points, opacities, triangles] = [(); 4].map(|()| rest.next());
        let lengths = [
            2 * points? as usize,
            opacities? as usize,
            3 * triangles? as usize,
        ];
        if lengths.iter().sum::<usize>() > rest.len() {
            return None;
        }
        let [points, opacity, corners] =
            lengths.map(|count| Vec::from_iter(rest.by_ref().take(count)));
        let which = which?;
        let number = which as usize;
        let [r, g, b, _] = which.to_le_bytes();
        let bird = (kind >> 8).checked_sub(1);
        let look = match kind & 255 {
            0 => Look::Bird(number),
            1 => Look::Plain([r, g, b], bird.map(|bird| bird as usize)),
            2 => Look::Own(number),
            3 => Look::Front,
            4 => Look::Bones(number),
            5 => Look::Tag(number),
            6 => Look::Stage,
            _ => return None,
        };
        let pairs = points.as_chunks::<2>().0.iter();
        layers.push(Layer {
            look,
            points: pairs
                .map(|pair| pair.map(f32::from_bits))
                .map(|[x, y]| Point::new(x, y))
                .collect(),
            opacity: opacity.into_iter().map(f32::from_bits).collect(),
            triangles: corners.as_chunks::<3>().0.to_vec(),
        });
    }
    Some(layers)
}

/// A moment between two frames, so that motions are as smooth as the screen although there are fewer frames. What is only in one
/// of them, such as a bird that changes its photo, stays as in the first one. `part` goes from 0 to 1.
pub fn between(first: &[Layer], next: &[Layer], part: f32) -> Vec<Layer> {
    let mix = |a: f32, b: f32| a + (b - a) * part;
    let mut rest = next;
    let mixed = first.iter().map(|a| {
        let is_same = |b: &Layer| {
            (b.look, b.points.len(), b.opacity.len()) == (a.look, a.points.len(), a.opacity.len())
        };
        let Some(at) = rest.iter().position(is_same) else {
            return a.clone();
        };
        let b = &rest[at];
        rest = &rest[at + 1..];
        let points = a.points.iter().zip(&b.points);
        let opacity = a.opacity.iter().zip(&b.opacity);
        Layer {
            look: a.look,
            points: points
                .map(|(a, b)| Point::new(mix(a.x, b.x), mix(a.y, b.y)))
                .collect(),
            opacity: opacity.map(|(a, b)| mix(*a, *b)).collect(),
            triangles: a.triangles.clone(),
        }
    });
    mixed.collect()
}
