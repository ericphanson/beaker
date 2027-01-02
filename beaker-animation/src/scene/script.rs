//! What a bird does during the loop, as it has been planned. [`Script::state`] says what that is at a moment. How the bird looks
//! then is up to its [`Body`](super::body::Body).

use beaker_collage::geometry::Point;

use super::route::{Flap, Route};
use crate::idle::Idle;
use crate::state::{Goes, On, State};
use crate::takeoff::Ascent;

#[derive(Debug, Clone)]
pub(crate) struct Script {
    /// The length of the loop.
    pub long: f32,
    /// How many lengths a unit of the bird has if it is neither near nor far.
    pub size: f32,
    pub on: On,
    pub route: Route,
    /// How its wings beat on a route through the air.
    pub flap: Option<Flap>,
    pub idle: Idle,
    /// When it flies away and comes back, and how.
    pub trips: Vec<Trip>,
}

impl Script {
    /// `None` while the bird is outside of the canvas.
    pub fn state(&self, time: f32) -> Option<State> {
        let time = time.rem_euclid(self.long);
        let mut state = self.route.state(time, self.long, self.size)?;
        state.at += self.idle.aside(time) * (self.size * state.near);
        if let (Some(flap), Goes::Flies { beats, power, .. }) = (&self.flap, &mut state.goes) {
            (*beats, *power, state.up) = flap.at(time);
        }
        let mut trips = self.trips.iter();
        let trip = trips.find_map(|trip| Some((trip, trip.moment(time, self.long)?)));
        if let Some((trip, time)) = trip {
            trip.carry(time, self.size, &mut state);
        }
        Some(State {
            on: self.on,
            clock: time,
            head: self.idle.head(time),
            begun: self.idle.begun(time),
            ..state
        })
    }
}

/// A bird flies away and comes back later.
#[derive(Debug, Clone)]
pub(crate) struct Trip {
    /// How it leaves, and how it comes back.
    pub ways: [Ascent; 2],
    /// How long before the leap it begins to crouch. It needs the same time to settle after the landing.
    pub begins: f32,
    /// 1 if it flies to where it looks, and -1 if it looks back in its photo.
    pub forward: f32,
    /// When it leaps and when it is back, in seconds after the beginning of the loop. It can come back after the end of the loop, in
    /// the next one.
    pub leaves: f32,
    pub lands: f32,
}

impl Trip {
    /// A bird leaves and lands more slowly than it could, because that is the quickest thing in a scene.
    pub const SLOWER: f32 = 0.7;

    /// The same moment of a loop that takes `long` as a time from `leaves` to `lands`. `None` if the bird is in its place then.
    fn moment(&self, time: f32, long: f32) -> Option<f32> {
        let is_away = (self.leaves - self.begins)..=(self.lands + self.begins);
        let mut times = [time, time + long, time - long].into_iter();
        times.find(|time| is_away.contains(time))
    }

    /// When the bird is at the edge of its way, and begins to come back from the other side. Nobody may see it then.
    pub fn farthest(&self) -> f32 {
        (self.leaves + self.lands) / 2.0
    }

    /// Moves it along its way, from the moment at which it crouches until it has settled again. `state` is the one in its place.
    fn carry(&self, time: f32, size: f32, state: &mut State) {
        if time < self.farthest() {
            return self.leave(Self::SLOWER * (time - self.leaves), size, state);
        }
        let (way, since) = (self.ways[1], Self::SLOWER * (time - self.lands));
        state.goes = Goes::Lands {
            since,
            climb: way.climb,
            to: state.at,
        };
        // It comes back from behind.
        self.go(way.at(-since), -size, state);
    }

    /// Moves it to where it is so many seconds after its leap, as in [`Ascent`].
    pub fn leave(&self, since: f32, size: f32, state: &mut State) {
        let way = self.ways[0];
        state.goes = Goes::Leaves {
            since,
            climb: way.climb,
            from: state.at,
        };
        self.go(way.at(since), size, state);
    }

    fn go(&self, way: Point, size: f32, state: &mut State) {
        let forward = self.forward * state.facing.signum();
        state.at.x += forward * way.x * size * state.near;
        state.up = way.y;
    }
}
