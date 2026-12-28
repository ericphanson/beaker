//! Which inks a picture needs, and how much of each: a model of transparent inks on paper, and a table
//! that turns any color into amounts of ink. The model of opaque lines is in `lines`.

use rayon::prelude::*;

use super::color::{lab, lab_of_light, light, squared_distance, Lab, Palette};

/// Inks that a small press really has. They are transparent, so where two overlap, their colors
/// multiply.
pub const INKS: [(&str, [u8; 3]); 25] = [
    ("Black", [0x1b, 0x1b, 0x1f]),
    ("Burgundy", [0x91, 0x4e, 0x72]),
    ("Blue", [0x00, 0x78, 0xbf]),
    ("Green", [0x00, 0xa9, 0x5c]),
    ("Medium blue", [0x32, 0x55, 0xa4]),
    ("Bright red", [0xf1, 0x50, 0x60]),
    ("Federal blue", [0x3d, 0x55, 0x88]),
    ("Purple", [0x76, 0x5b, 0xa7]),
    ("Teal", [0x00, 0x83, 0x8a]),
    ("Flat gold", [0xbb, 0x8b, 0x41]),
    ("Hunter green", [0x40, 0x70, 0x60]),
    ("Brown", [0x92, 0x5f, 0x52]),
    ("Yellow", [0xff, 0xe8, 0x00]),
    ("Orange", [0xff, 0x6c, 0x2f]),
    ("Fluorescent pink", [0xff, 0x48, 0xb0]),
    ("Gray", [0x88, 0x89, 0x8a]),
    ("Cornflower", [0x62, 0xa8, 0xe5]),
    ("Indigo", [0x48, 0x4d, 0x7a]),
    ("Turquoise", [0x00, 0xaa, 0x93]),
    ("Kelly green", [0x67, 0xb3, 0x46]),
    ("Violet", [0x9d, 0x7a, 0xd2]),
    ("Scarlet", [0xf6, 0x50, 0x58]),
    ("Sunflower", [0xff, 0xb5, 0x11]),
    ("Copper", [0xbd, 0x64, 0x39]),
    ("Mist", [0xa9, 0xc9, 0xa0]),
];

/// The most inks or lines in one picture.
pub const MOST: usize = 4;

/// Amounts of up to [`MOST`] inks, each from 0 to 1.
pub(super) type Amounts = [f32; MOST];

/// How colors come about from amounts of ink.
pub(super) trait Mixer: Sync {
    fn count(&self) -> usize;
    fn mixed(&self, amounts: &Amounts) -> Lab;
    /// How bad it is to print one color instead of another.
    fn error(&self, printed: Lab, wanted: Lab) -> f32;
    /// The price of ink, which keeps an ink off that is hardly needed.
    fn price(&self) -> f32;
    /// The most that all inks may cover together.
    fn most(&self) -> f32;
}

/// Inks that are printed over each other in dots or lines.
pub(super) struct Press {
    /// The light of each overlap of inks. Bit k of the index is ink k.
    overlaps: Vec<[f32; 3]>,
    count: usize,
}

impl Press {
    pub fn new(inks: &[[u8; 3]], paper: [u8; 3]) -> Self {
        let overlap = |which: usize| {
            let printed = (0..inks.len()).filter(|ink| which >> ink & 1 == 1);
            let through = |color: [f32; 3], ink: usize| {
                std::array::from_fn(|k| color[k] * f32::from(inks[ink][k]) / 255.0)
            };
            let color = printed.fold(paper.map(f32::from), through);
            light(color.map(|value| value.round() as u8))
        };
        Self {
            overlaps: (0..1 << inks.len()).map(overlap).collect(),
            count: inks.len(),
        }
    }
}

impl Mixer for Press {
    fn count(&self) -> usize {
        self.count
    }

    /// The mean of all overlaps, by the area that each has if the inks lie independently of each other
    /// (Neugebauer and Demichel).
    fn mixed(&self, amounts: &Amounts) -> Lab {
        let mut sum = [0.0; 3];
        for (which, overlap) in self.overlaps.iter().enumerate() {
            let part = |ink: usize| {
                if which >> ink & 1 == 1 {
                    amounts[ink]
                } else {
                    1.0 - amounts[ink]
                }
            };
            let area: f32 = (0..self.count).map(part).product();
            for (sum, light) in sum.iter_mut().zip(overlap) {
                *sum += area * light;
            }
        }
        lab_of_light(sum)
    }

    /// Lightness counts a little less than color, because a print that is too light is easier to forgive
    /// than one in the wrong color.
    fn error(&self, printed: Lab, wanted: Lab) -> f32 {
        let [l, a, b] = [0, 1, 2].map(|k| (printed[k] - wanted[k]) * (printed[k] - wanted[k]));
        0.8 * l + 1.3 * (a + b)
    }

    fn price(&self) -> f32 {
        0.0006
    }

    fn most(&self) -> f32 {
        self.count as f32
    }
}

/// Mixtures on a coarse grid, from which the search for the best one starts.
pub(super) struct Grid(Vec<(Amounts, Lab, f32)>);

impl Grid {
    /// All mixtures with amounts in `steps` steps from 0 to `most`.
    pub fn new(mixer: &impl Mixer, steps: usize, most: f32) -> Self {
        let count = mixer.count();
        let amounts = |mut k: usize| {
            let mut amounts = Amounts::default();
            for amount in &mut amounts[..count] {
                *amount = (k % steps) as f32 * most / (steps - 1) as f32;
                k /= steps;
            }
            amounts
        };
        let all = (0..steps.pow(count as u32)).map(amounts);
        let mixture = |amounts: Amounts| {
            let ink = amounts.iter().sum::<f32>();
            // Rounding must not exclude those that are exactly at the limit.
            (ink < mixer.most() + 1e-4).then(|| (amounts, mixer.mixed(&amounts), ink))
        };
        Self(all.filter_map(mixture).collect())
    }

    /// The amounts on the grid that come closest to a color, and their error.
    pub fn nearest(&self, mixer: &impl Mixer, wanted: Lab) -> (Amounts, f32) {
        let mut best = (Amounts::default(), f32::INFINITY);
        for (amounts, color, ink) in &self.0 {
            let error = mixer.error(*color, wanted) + mixer.price() * ink;
            if error < best.1 {
                best = (*amounts, error);
            }
        }
        best
    }
}

/// The amounts that come closest to a color.
fn separated(mixer: &impl Mixer, grid: &Grid, wanted: Lab, steps: &[f32]) -> Amounts {
    const PASSES: usize = 3;
    let (mut amounts, mut least) = grid.nearest(mixer, wanted);
    for step in steps {
        for _ in 0..PASSES {
            let before = least;
            for ink in 0..mixer.count() {
                for step in [*step, -step] {
                    let mut tried = amounts;
                    tried[ink] = (tried[ink] + step).clamp(0.0, 1.0);
                    let all = tried.iter().sum::<f32>();
                    let error = mixer.error(mixer.mixed(&tried), wanted) + mixer.price() * all;
                    if all <= mixer.most() && error < least - 1e-9 {
                        (amounts, least) = (tried, error);
                    }
                }
            }
            if least == before {
                break;
            }
        }
    }
    amounts
}

/// How strongly the tones of the birds are spread over what the inks can do, from 0 to 1.
pub(super) fn spread(
    palette: &Palette,
    press: &Press,
    strength: f32,
) -> impl Fn(Lab) -> Lab + Sync {
    use std::f32::consts::PI;
    let paper = press.mixed(&Amounts::default())[0];
    let lightness = press.overlaps.iter().map(|light| lab_of_light(*light)[0]);
    let darkest = lightness.fold(paper, f32::min);
    let low = palette.low;
    let range = f32::max(palette.high - low, 0.25);
    move |[lightness, a, b]: Lab| {
        let tone = ((lightness - low) / range).clamp(0.0, 1.0);
        let curve = (strength - 0.5) * 0.15 * libm::sinf(2.0 * PI * tone - PI);
        // The lightest part of a bird is bare paper.
        let wide = darkest + (paper + 0.015 - darkest) * (tone + curve);
        let color = 1.0 + 0.7 * strength;
        [
            lightness + (wide - lightness) * (0.35 + 0.65 * strength),
            a * color,
            b * color,
        ]
    }
}

/// The amounts of ink for every color, for reading quickly.
pub(super) struct Table(Vec<Amounts>);

/// Points of the table along red, green and blue.
const NODES: usize = 17;

impl Table {
    /// `wanted` is what a color of the picture should look like in the print.
    pub fn new(
        mixer: &impl Mixer,
        grid: &Grid,
        steps: &[f32],
        wanted: impl Fn(Lab) -> Lab + Sync,
    ) -> Self {
        let amounts = |k: usize| {
            let [r, g, b] = [k / NODES / NODES, k / NODES % NODES, k % NODES];
            let value = |k: usize| (k * 255) as f32 / (NODES - 1) as f32;
            let color = lab([r, g, b].map(|k| value(k).round() as u8));
            separated(mixer, grid, wanted(color), steps)
        };
        Self((0..NODES.pow(3)).into_par_iter().map(amounts).collect())
    }

    pub fn of_inks(inks: &[[u8; 3]], paper: [u8; 3], palette: &Palette, strength: f32) -> Self {
        const STEPS: [f32; 4] = [0.14, 0.07, 0.035, 0.0175];
        let press = Press::new(inks, paper);
        let grid = Grid::new(&press, if inks.len() > 3 { 5 } else { 7 }, 1.0);
        let wanted = spread(palette, &press, strength);
        Self::new(&press, &grid, &STEPS, wanted)
    }

    /// The amounts for a color, given as amounts of light times opacity. What is transparent gets none.
    pub fn amounts(&self, [r, g, b, alpha]: [f32; 4]) -> Amounts {
        if alpha < 0.003 {
            return Amounts::default();
        }
        let at = [r, g, b].map(|light| {
            // Nearly the curve of sRGB, but without a table: the nodes are only 16 values apart.
            let value = libm::powf((light / alpha).clamp(0.0, 1.0), 1.0 / 2.2);
            value * (NODES - 1) as f32
        });
        let first = at.map(|at| (at as usize).min(NODES - 2));
        let part = [0, 1, 2].map(|k| at[k] - first[k] as f32);
        let mut sum = Amounts::default();
        for corner in 0..8 {
            let is_next = |k: usize| corner >> k & 1;
            let weight = |k: usize| {
                if is_next(k) == 1 {
                    part[k]
                } else {
                    1.0 - part[k]
                }
            };
            let weight = weight(0) * weight(1) * weight(2);
            let node = (0..3).fold(0, |node, k| node * NODES + first[k] + is_next(k));
            for (sum, amount) in sum.iter_mut().zip(&self.0[node]) {
                *sum += weight * amount;
            }
        }
        sum
    }
}

/// The inks with which the birds can be printed best, or a dark one if it is alone. Another `choice` is
/// another good set.
pub(super) fn chosen(palette: &Palette, paper: [u8; 3], count: usize, choice: u64) -> Vec<[u8; 3]> {
    /// Colors of the birds that are looked at.
    const COLORS: usize = 40;
    /// The lightness of the lightest ink that can print a bird alone.
    const DARK: f32 = 0.6;
    /// Sets to choose from. Each has an ink that is not in the better ones, or anything like it.
    const CHOICES: usize = 6;
    const ALIKE: f32 = 0.012;
    let inks = INKS.map(|(_, ink)| ink);
    let count = count.clamp(1, MOST);
    let shades = &palette.shades[..palette.shades.len().min(COLORS)];
    let error = |inks: &[[u8; 3]]| {
        let press = Press::new(inks, paper);
        let grid = Grid::new(&press, if inks.len() > 3 { 3 } else { 5 }, 1.0);
        let wanted = spread(palette, &press, 0.5);
        let of_shade = |shade: &super::color::Shade| {
            shade.weight * grid.nearest(&press, wanted(shade.color)).1
        };
        shades.iter().map(of_shade).sum::<f32>()
    };
    let is_new = |ink: &[u8; 3], others: &[[u8; 3]]| {
        let from = |other: &[u8; 3]| squared_distance(lab(*ink), lab(*other));
        others.iter().all(|other| from(other) > ALIKE)
    };
    let best = |sets: Vec<Vec<[u8; 3]>>, choice: usize| {
        let errors = sets.into_par_iter().map(|inks| (error(&inks), inks));
        let mut sets = Vec::from_par_iter(errors);
        sets.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut kept: Vec<Vec<[u8; 3]>> = Vec::new();
        for (_, inks) in sets {
            if kept
                .iter()
                .all(|better| inks.iter().any(|ink| is_new(ink, better)))
            {
                kept.push(inks);
            }
            if kept.len() > choice {
                break;
            }
        }
        kept.pop().unwrap_or_default()
    };
    let choice = (choice % CHOICES as u64) as usize;
    if count == 1 {
        let dark = inks.into_iter().filter(|ink| lab(*ink)[0] < DARK);
        return best(dark.map(|ink| vec![ink]).collect(), choice);
    }
    let mut sets = Vec::new();
    for (k, one) in inks.iter().enumerate() {
        for (l, two) in inks[..k].iter().enumerate() {
            if count == 2 {
                sets.push(vec![*one, *two]);
            } else {
                sets.extend(inks[..l].iter().map(|three| vec![*one, *two, *three]));
            }
        }
    }
    let found = best(sets, choice);
    if count < 4 {
        return found;
    }
    let new = inks.into_iter().filter(|ink| is_new(ink, &found));
    best(new.map(|ink| [&found[..], &[ink]].concat()).collect(), 0)
}

/// From dark to light.
pub(super) fn sorted(mut inks: Vec<[u8; 3]>) -> Vec<[u8; 3]> {
    inks.truncate(MOST);
    inks.sort_by(|a, b| lab(*a)[0].total_cmp(&lab(*b)[0]));
    inks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::print::color::rgb;

    const PAPER: [u8; 3] = [246, 241, 228];

    #[test]
    fn no_ink_is_paper_and_full_ink_is_its_color() {
        let blue = [0x32, 0x55, 0xa4];
        let press = Press::new(&[blue], [255; 3]);
        assert_eq!(rgb(press.mixed(&[0.0; 4])), [255; 3]);
        assert_eq!(rgb(press.mixed(&[1.0, 0.0, 0.0, 0.0])), blue);
    }

    #[test]
    fn inks_suit_the_bird_and_print_its_colors() {
        let colors = [[180, 40, 40], [240, 200, 30], [30, 30, 40], [240, 238, 230]];
        let palette = Palette::from_colors(colors.into_iter().cycle().take(400));
        let inks = chosen(&palette, PAPER, 3, 0);
        assert_eq!(inks.len(), 3);
        let table = Table::of_inks(&inks, PAPER, &palette, 0.0);
        let press = Press::new(&inks, PAPER);
        for color in colors {
            let [r, g, b] = light(color);
            let printed = rgb(press.mixed(&table.amounts([r, g, b, 1.0])));
            let hue_is_right = squared_distance(lab(printed), lab(color)).sqrt();
            assert!(hue_is_right < 0.2, "{color:?} became {printed:?}");
        }
        let [alone] = chosen(&palette, PAPER, 1, 0)[..] else {
            panic!("one ink");
        };
        assert!(lab(alone)[0] < 0.6);
        assert_eq!(chosen(&palette, PAPER, 4, 1).len(), 4);
    }
}
