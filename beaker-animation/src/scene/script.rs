//! What a bird does during the loop, as it has been planned. [`Script::state`] says what that is at a moment. How the bird looks
//! then is up to its [`Body`](super::body::Body).

use beaker_collage::geometry::Point;
use beaker_world::{Flight, STEPS};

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
        let mut state = self.at_home(time)?;
        let time = state.clock;
        let mut trips = self.trips.iter();
        let trip = trips.find_map(|trip| Some((trip, trip.moment(time, self.long)?)));
        if let Some((trip, time)) = trip {
            trip.carry(time, self.size, &mut state);
        }
        Some(state)
    }

    /// The same for a bird that never flies away.
    pub fn at_home(&self, time: f32) -> Option<State> {
        let time = time.rem_euclid(self.long);
        let mut state = self.route.state(time, self.long, self.size)?;
        state.at += self.idle.aside(time) * (self.size * state.near);
        if let (Some(flap), Goes::Flies { beats, power, .. }) = (&self.flap, &mut state.goes) {
            (*beats, *power, state.up) = flap.at(time);
        }
        Some(State {
            on: self.on,
            clock: time,
            head: self.idle.head(time),
            begun: self.idle.begun(time),
            ..state
        })
    }

    /// Whether it leaves without a photo in which it flies.
    pub fn darts(&self) -> bool {
        let mut trips = self.trips.iter();
        trips.any(|trip| matches!(trip.how, How::Darts(_)))
    }
}

/// A bird flies away and comes back later.
#[derive(Debug, Clone)]
pub(crate) struct Trip {
    pub how: How,
    /// When it leaps and when it is back, in seconds after the beginning of the loop. It can come back after the end of the loop, in
    /// the next one.
    pub leaves: f32,
    pub lands: f32,
}

#[derive(Debug, Clone)]
pub(crate) enum How {
    /// Another photo shows it in flight.
    Climbs(Climb),
    /// There is only the photo in which it sits. It leaves and comes back in the same way as the visitors of a world.
    Darts(Box<[Flight; 2]>),
}

/// The way of a bird that beats its wings.
#[derive(Debug, Clone)]
pub(crate) struct Climb {
    /// How it leaves, and how it comes back.
    pub ways: [Ascent; 2],
    /// How long before the leap it begins to crouch. It needs the same time to settle after the landing.
    pub begins: f32,
    /// 1 if it flies to where it looks, and -1 if it looks back in its photo.
    pub forward: f32,
}

impl Trip {
    /// A bird in flight leaves and lands more slowly than it could, because that is the quickest thing in a scene.
    pub const SLOWER: f32 = 0.7;

    /// From when until when it does nothing else, in seconds after the beginning of the loop.
    pub fn takes(&self) -> [f32; 2] {
        let [before, after] = match &self.how {
            How::Climbs(climb) => [climb.begins; 2],
            How::Darts(ways) => {
                let [out, back] = &**ways;
                let [[before, _], [_, after]] = [out, back].map(|way| way.turns().map(seconds));
                [before, after.max(Flight::LANDS.long)]
            }
        };
        [self.leaves - before, self.lands + after]
    }

    /// The same moment of a loop that takes `long` as a time from `leaves` to `lands`. `None` if the bird is in its place then.
    fn moment(&self, time: f32, long: f32) -> Option<f32> {
        let [from, until] = self.takes();
        let mut times = [time, time + long, time - long].into_iter();
        times.find(|time| (from..=until).contains(time))
    }

    /// When the bird is at the edge of its way, and begins to come back from the other side. Nobody may see it then.
    pub fn farthest(&self) -> f32 {
        (self.leaves + self.lands) / 2.0
    }

    /// Moves it along its way, from the moment at which it gets ready until it has settled again. `state` is the one in its place.
    fn carry(&self, time: f32, size: f32, state: &mut State) {
        let leaves = time < self.farthest();
        match &self.how {
            How::Climbs(climb) if leaves => {
                climb.leave(Self::SLOWER * (time - self.leaves), size, state);
            }
            How::Climbs(climb) => climb.land(Self::SLOWER * (time - self.lands), size, state),
            How::Darts(ways) if leaves => {
                dart(
                    &ways[0],
                    0,
                    (time - self.leaves) * STEPS as f32,
                    size,
                    state,
                );
            }
            How::Darts(ways) => {
                let back = &ways[1];
                let since = time - self.lands;
                let steps = since * STEPS as f32 + back.long as f32;
                dart(back, 1, steps, size, state);
                if (0.0..Flight::LANDS.long).contains(&since) {
                    state.begun.push(beaker_world::Begun {
                        since,
                        ..Flight::LANDS
                    });
                }
            }
        }
    }
}

fn seconds(steps: u32) -> f32 {
    steps as f32 / STEPS as f32
}

/// Moves a bird to where it is so many steps after its leap. `end` is 1 if it lands at the end of this way, and else 0.
fn dart(way: &Flight, end: usize, since: f32, size: f32, state: &mut State) {
    /// So far outside, in units, its tag isn't shown either.
    const FAR: f32 = 3.0;
    // On the water, it drifts a little.
    let off = state.at - way.ends[end].at;
    way.show(since, size, state);
    state.at += off;
    let is_gone = match end {
        0 => since >= way.long as f32,
        _ => since <= 0.0,
    };
    if is_gone {
        let side = if end == 0 { way.facing } else { -way.facing };
        state.at.x += FAR * side * size * state.near;
    }
}

impl Climb {
    /// A trip between these two times.
    pub fn trip(&self, [leaves, lands]: [f32; 2]) -> Trip {
        Trip {
            how: How::Climbs(self.clone()),
            leaves,
            lands,
        }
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

    fn land(&self, since: f32, size: f32, state: &mut State) {
        let way = self.ways[1];
        state.goes = Goes::Lands {
            since,
            climb: way.climb,
            to: state.at,
        };
        // It comes back from behind.
        self.go(way.at(-since), -size, state);
    }

    fn go(&self, way: Point, size: f32, state: &mut State) {
        let forward = self.forward * state.facing.signum();
        state.at.x += forward * way.x * size * state.near;
        state.up = way.y;
    }
}
