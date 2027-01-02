//! Random numbers for each bird. A bird has dice of its own for each decision about it. So what it does depends as little as possible
//! on who else is there, and another decision in the code doesn't change the old ones.

use beaker_collage::geometry::Dice;

/// A number for a bird that stays the same, whoever else is there: from the file name of its photo, without the folder, and its
/// position among the birds in it. Files and links that describe a scene contain it, and some programs round integers from 2^53 on.
pub fn key(photo: &str, bird: usize) -> u32 {
    // FNV-1a
    let name = photo.rsplit(['/', '\\']).next().unwrap_or_default();
    let add = |sum: u64, byte: u8| (sum ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
    let sum = name.bytes().fold(0xcbf2_9ce4_8422_2325, add);
    short(mix(sum ^ bird as u64))
}

/// Keys for so many birds. Without any, they get their positions. Photos from two folders can have the same name, and then the
/// second bird gets another key. Keys that are different already stay the same.
pub fn distinct(keys: &[u32], count: usize) -> Vec<u32> {
    let mut all: Vec<u32> = Vec::new();
    for k in 0..count {
        let mut own = keys.get(k).copied().unwrap_or(k as u32);
        while all.contains(&own) {
            own = short(mix(own.into()));
        }
        all.push(own);
    }
    all
}

/// The key of the picture itself, for what isn't about a single bird. No bird can have it.
pub(crate) const PICTURE: u64 = u64::MAX;

/// What dice decide.
#[derive(Debug, Clone, Copy)]
pub(crate) enum For {
    /// Who is there.
    Pick,
    Pair,
    /// On which perch a bird sits, with whom, and where.
    Up,
    Group,
    Perch,
    Order,
    Gap,
    Row,
    Faces,
    Wires,
    Wind,
    Full,
    /// Its place or its way elsewhere.
    Halves,
    Lane,
    Route,
    /// How it blinks, breathes and beats its wings.
    Body,
    /// When it goes somewhere.
    Goes,
    GoesMore,
    Trip,
    Watches,
    Pod,
    Passes,
    /// What it does in its place, and when.
    Moments,
    Eager,
    Gets,
    Does,
    DoesMore,
    Sidles,
    Notices,
    /// The picture behind the birds.
    Stage,
    /// Who flies away by itself, and how somebody does so without a photo of that.
    Leaves,
}

/// The source of all dice of a bird or of the picture.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Own(u64);

impl Own {
    pub fn new(seed: u64, key: impl Into<u64>) -> Self {
        Self(mix(mix(seed) ^ key.into()))
    }

    pub fn dice(self, what: For) -> Dice {
        Dice::new(mix(self.0 ^ (1 + what as u64)))
    }

    /// For a decision about two birds.
    pub fn with(self, other: Self) -> Self {
        Self(mix(self.0 ^ mix(other.0)))
    }

    /// For the same decision again, with this number.
    pub fn again(self, number: usize) -> Self {
        Self(mix(self.0.wrapping_add(1 + number as u64)))
    }
}

/// Brings these into a random order. Two of them stay in the same order whoever else is there.
pub(crate) fn shuffle<T>(these: &mut [T], what: For, own: impl Fn(&T) -> Own) {
    these.sort_by(|a, b| {
        let roll = |one: &T| own(one).dice(what).roll();
        roll(a).total_cmp(&roll(b))
    });
}

/// One of these, by chance, with these weights. Each of them has its own dice and the earliest one wins. So without one of them, the
/// others still win when they did, and only what it had goes to others. `None` if all weights are 0.
pub(crate) fn race(all: impl IntoIterator<Item = (f32, Dice)>) -> Option<usize> {
    let times = all.into_iter().enumerate();
    let times = times.filter(|(_, (weight, _))| *weight > 0.0);
    let times = times.map(|(k, (weight, mut dice))| (-libm::logf(1.0 - dice.roll()) / weight, k));
    times.min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, k)| k)
}

/// SplitMix64, which makes very different numbers from similar ones.
fn mix(number: u64) -> u64 {
    let z = number.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn short(number: u64) -> u32 {
    (number >> 32) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_is_about_the_photo_and_not_about_its_folder() {
        assert_eq!(key("a/wren.jpg", 0), key("C:\\b\\wren.jpg", 0));
        assert_ne!(key("wren.jpg", 0), key("wren.jpg", 1));
        assert_ne!(key("wren.jpg", 0), key("robin.jpg", 0));
        let twice = distinct(&[7, 7, 8], 3);
        assert_eq!((twice[0], twice[2]), (7, 8));
        assert_ne!(twice[1], 7);
        assert_eq!(distinct(&twice, 3), twice);
    }
}
