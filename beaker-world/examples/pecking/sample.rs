use beaker_collage::geometry::Dice;
use beaker_collage::{bough, Decoration, Point, Rect};
use beaker_world::pecking::{Bird, Puzzle};

// Rounded grams and percentages from beaker::traits::of. Only the four columns used by the puzzle.
const FLOCK: &[(&str, u16, u8, u8, u8, u8)] = &[
    ("Blue Tit", 11, 20, 50, 10, 30),
    ("Great Tit", 15, 20, 40, 0, 20),
    ("Greenfinch", 27, 100, 0, 40, 0),
    ("Dark-eyed Junco", 18, 70, 30, 60, 0),
    ("House Sparrow", 27, 60, 10, 50, 0),
    ("European Robin", 18, 10, 40, 50, 0),
    ("Red-breasted Nuthatch", 11, 50, 50, 0, 33),
    ("Downy Woodpecker", 27, 10, 80, 0, 40),
    ("Baltimore Oriole", 32, 0, 60, 30, 40),
    ("American Robin", 79, 0, 50, 20, 0),
    ("Ruby-throated Hummingbird", 3, 0, 40, 0, 0),
    ("Blue Jay", 95, 40, 20, 40, 0),
    ("Mourning Dove", 114, 90, 0, 60, 0),
    ("Magpie", 237, 10, 20, 70, 0),
];

pub fn game(seed: u64, n: usize) -> (Puzzle, Decoration, Vec<&'static str>) {
    let mut dice = Dice::new(seed);
    let mut flock = FLOCK.to_vec();
    let mut names = Vec::new();
    let mut birds = Vec::new();
    for _ in 0..n {
        let (name, grams, seeds, invertebrates, ground, canopy) =
            flock.swap_remove(dice.below(flock.len()));
        names.push(name);
        let mut bird = Bird::new(libm::powf(grams.into(), 0.17), None);
        bird.diet.seeds = seeds;
        bird.diet.invertebrates = invertebrates;
        bird.foraging.ground = ground;
        bird.foraging.canopy = canopy;
        birds.push(bird);
    }
    let plants: Vec<_> = Decoration::ALL
        .iter()
        .filter(|d| d.origin().bough.is_some())
        .collect();
    let plant = *plants[dice.below(plants.len())];
    let canvas = Point::new(1200., 900.);
    let twigs = bough::stand(&[plant], canvas, dice.seed())[0].perches();
    (
        Puzzle::make(&birds, &twigs, Rect::of_size(canvas), dice.seed()).unwrap(),
        plant,
        names,
    )
}

pub fn check(seed: u64) -> u64 {
    let (p, _, _) = game(seed, 10);
    format!("{p:?} {:?}", p.difficulty())
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325, |sum, b| {
            (sum ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
}
