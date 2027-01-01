//! A bird that flies away and comes back later. It needs two photos: one in which it sits, stands or swims, and one in which it
//! flies. [`Takeoff`] knows how they fit together.

use beaker_collage::geometry::Point;
use beaker_collage::Place;

use super::Shown;
use crate::reason::Reason;
use crate::takeoff::Takeoff;

#[derive(Debug, Clone)]
pub(crate) struct Trip {
    /// How it leaves, and how it comes back.
    pub ways: [Takeoff; 2],
    /// The bird with the photo in which it flies.
    pub flying: usize,
    /// Why this photo is used.
    pub reasons: Vec<Reason>,
    /// When the photos change, in seconds after the beginning of the loop. It can come back after the end of the loop, in the next
    /// one.
    pub leaves: f32,
    pub lands: f32,
    /// How far the bird can be outside of the canvas until nobody sees it any more, in pixels.
    pub canvas: Point,
}

/// A bird leaves and lands more slowly than it could, because that is the quickest thing in a scene.
const SLOWER: f32 = 0.7;

impl Trip {
    /// How long before it leaves the ground it begins to crouch. It needs the same time to settle after the landing.
    pub fn begins(&self) -> f32 {
        self.ways[0].begins() / SLOWER
    }

    /// The same moment of a loop that takes `long`, for [`Trip::at`]. `None` if the bird is in its place then.
    pub fn moment(&self, time: f32, long: f32) -> Option<f32> {
        let begins = self.begins();
        let is_away = |time: &f32| (self.leaves - begins..=self.lands + begins).contains(time);
        [time, time + long, time - long].into_iter().find(is_away)
    }

    /// Where the bird is, and in which photo, from the moment at which it crouches until it has settled again. `shown` is
    /// how it would sit otherwise. `None` if it can't be seen.
    pub fn at(&self, time: f32, shown: Shown) -> Option<Shown> {
        // A bird that swims drifts a little, also while it crouches.
        let (seat, idle) = (Self::seat_of(&shown), &shown.pose);
        let moment = if time < self.farthest() {
            let since = SLOWER * (time - self.leaves);
            self.ways[0].at(since, &seat, idle)
        } else {
            let since = SLOWER * (time - self.lands);
            self.ways[1].landing(since, &seat, idle)
        };
        let place = moment.place;
        let far = 2.5 * place.size;
        let is_near = |at: f32, side: f32| (-far..side + far).contains(&at);
        if !is_near(place.at.x, self.canvas.x) || !is_near(place.at.y, self.canvas.y) {
            return None;
        }
        let frame = place.frame();
        let [right, down] = [Point::new(1.0, 0.0), Point::new(0.0, 1.0)]
            .map(|axis| frame.to_canvas(axis) - frame.to_canvas(Point::default()));
        // How far it has gone up, in its own size.
        let up = ((seat.at.y - place.at.y) / shown.size).max(0.0);
        Some(Shown {
            bird: if moment.is_flying {
                self.flying
            } else {
                shown.bird
            },
            at: place.at,
            right,
            down,
            pose: moment.pose,
            size: place.size,
            // The shadow stays on the ground, and a bird that swims leaves the water behind.
            ground: (shown.ground).map(|(below, _)| (Point::new(place.at.x, below.y), up)),
            water: shown.water.filter(|_| !moment.is_flying),
            ..shown
        })
    }

    /// When the bird is at the edge of its way, and begins to come back from the other side. Nobody may see it then.
    pub fn farthest(&self) -> f32 {
        (self.leaves + self.lands) / 2.0
    }

    /// The place of a bird that is shown like this.
    pub fn seat_of(shown: &Shown) -> Place {
        let is_mirrored = shown.right.x * shown.down.y - shown.right.y * shown.down.x < 0.0;
        let across = if is_mirrored {
            -shown.right
        } else {
            shown.right
        };
        Place {
            turn: across.angle(),
            is_mirrored,
            ..Place::new(shown.bird, shown.at, shown.size)
        }
    }
}
