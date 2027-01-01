//! What a person can choose about a collage whose birds move. This is plain data, like the rest of `collage`.

use std::collections::BTreeSet;

use beaker::collage::Scenery;
use beaker_animation::scene::Plot;
use beaker_animation::{Act, Moves, Rig};
use serde::{Deserialize, Serialize};

/// After this many seconds, everything begins again. A GIF is as long.
pub const SECONDS: f32 = 6.0;
/// The largest motion that is not a distortion, where 1 is natural.
pub const MOST: f32 = 1.5;

/// A motion that can be switched off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Move {
    Nod,
    Look,
    Tail,
    Wings,
    Blink,
    Hop,
}

impl Move {
    pub const ALL: [Self; 6] = [
        Self::Nod,
        Self::Look,
        Self::Tail,
        Self::Wings,
        Self::Blink,
        Self::Hop,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Self::Nod => "Nod",
            Self::Look => "Look around",
            Self::Tail => "Tail",
            Self::Wings => "Wings",
            Self::Blink => "Blink",
            Self::Hop => "Hop",
        }
    }
}

/// What the birds do.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Way {
    /// They move through a scene, or sit in it.
    #[default]
    Roam,
    Rest,
    /// They stay in their places in the collage.
    Places,
}

impl Way {
    pub const ALL: [Self; 3] = [Self::Roam, Self::Rest, Self::Places];

    pub fn title(self) -> &'static str {
        match self {
            Self::Roam => "On the move",
            Self::Rest => "At rest",
            Self::Places => "Collage",
        }
    }

    pub fn plot(self) -> Plot {
        match self {
            Self::Rest => Plot::Rest,
            _ => Plot::Roam,
        }
    }
}

/// How the birds move. It is kept in the settings, as a part of the `Recipe`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Motion {
    pub way: Way,
    /// The picture behind a scene. `None` for the one that suits the birds.
    pub scenery: Option<Scenery>,
    /// Another number gives another scene.
    pub seed: u64,
    /// Motions of birds that stay in their places.
    pub off: BTreeSet<Move>,
    /// From 0 to `MOST`.
    pub amount: f32,
}

impl Default for Motion {
    fn default() -> Self {
        Self {
            way: Way::default(),
            scenery: None,
            seed: 0,
            off: [Move::Hop].into(),
            amount: 1.0,
        }
    }
}

impl Motion {
    pub fn moves(&self) -> Moves {
        let amount = self.amount.clamp(0.0, MOST);
        let of = |one: Move| {
            if self.off.contains(&one) {
                0.0
            } else {
                amount
            }
        };
        Moves {
            nod: of(Move::Nod),
            look: of(Move::Look),
            tail: of(Move::Tail),
            wings: of(Move::Wings),
            blink: of(Move::Blink),
            hop: of(Move::Hop),
            // Whoever switches everything off wants a picture that is still.
            breathe: Move::ALL.map(of).into_iter().fold(0.0, f32::max),
        }
    }
}

/// What a bird does, on the screen and in a GIF. Each bird does something else, and always the same.
pub fn act(rig: &Rig, moves: Moves, bird: u32) -> Act {
    Act::new(rig, moves, SECONDS, bird.into())
}

/// What the buttons in the strip ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Make {
    /// Plays or pauses.
    Play,
    /// Another scene with the same birds.
    Shuffle,
    Gif,
    /// Stops making a GIF, or forgets the finished one.
    NoGif,
}
