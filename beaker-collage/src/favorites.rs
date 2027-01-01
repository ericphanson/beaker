//! Which birds beaker makes special if nobody has chosen any.

use crate::bird::Bird;
use crate::geometry::median;
use crate::layouts::{branch, shape, stare};
use crate::pattern::mosaic::Mosaic;
use crate::pattern::{best, first_head, Pattern};
use crate::{flaw, Design, Layout, Shape};

/// The birds that each [`Design`] would choose from a list: the one in the middle, the large one that is made of the others, or
/// those that a pattern repeats.
///
/// A design chooses anew whenever it is drawn. So a program to which birds come one after the other asks for the favorites
/// once, and passes them as if a person had chosen them. Then the special birds stay the same when more birds come.
pub struct Favorites<'a> {
    birds: &'a [Bird],
    /// The positions of all birds, those that suit patterns best first.
    ranked: Vec<usize>,
}

impl<'a> Favorites<'a> {
    pub fn among(birds: &'a [Bird]) -> Self {
        let ranked = best(birds, birds.len());
        Self { birds, ranked }
    }

    /// The positions of those that sit on a branch, if there are so many birds `in_all`.
    pub fn on_branch(&self, in_all: usize, seed: u64) -> Vec<usize> {
        let sound = self.sound();
        let shown = Vec::from_iter(sound.iter().map(|bird| (&self.birds[*bird], false)));
        let some = branch::some(&shown, in_all, seed).into_iter();
        some.map(|bird| sound[bird]).collect()
    }

    /// Positions in the list, the best first. A pattern that repeats a few birds takes as many of them as it needs. Empty if this
    /// design has no special bird, or if there are no birds. See [`Self::on_branch`] for a branch.
    pub fn of(&self, design: &Design) -> Vec<usize> {
        if self.birds.is_empty() {
            return Vec::new();
        }
        let choose = match design {
            Design::Layout(Layout::Stare(_)) => stare::most_striking,
            Design::Layout(Layout::Shape(Shape::Bird(_))) => shape::clearest,
            Design::Layout(_) => return Vec::new(),
            Design::Pattern(Pattern::Mosaic) => return vec![Mosaic::of(self.birds, None).bird],
            Design::Pattern(Pattern::Flower | Pattern::Tiles) => {
                return vec![first_head(self.birds, &self.ranked)];
            }
            Design::Pattern(_) => return self.ranked.clone(),
        };
        let sound = self.sound();
        let shown = Vec::from_iter(sound.iter().map(|bird| &self.birds[*bird]));
        vec![sound[choose(&shown)]]
    }

    /// Those that a layout would not leave out.
    fn sound(&self) -> Vec<usize> {
        let middle = |of: fn(&Bird) -> f32| median(self.birds.iter().map(of)).unwrap_or(1.0);
        let (usual, crisp) = (middle(|bird| bird.unit), middle(Bird::crisp));
        let heads = self.birds.iter().filter(|bird| bird.head.is_some()).count();
        let has_heads = 2 * heads > self.birds.len();
        let flaws = self.birds.iter();
        let flaws = flaws.map(|bird| flaw::of(bird, usual, crisp, has_heads));
        flaw::choose(&Vec::from_iter(flaws)).0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pattern::Choices;
    use crate::{arrange, made_up, Style};

    #[test]
    fn a_design_draws_the_same_with_its_favorites_as_without() {
        let birds = made_up::birds(9);
        let favorites = Favorites::among(&birds);
        let size = [300, 300];
        for pattern in Pattern::ALL {
            let draw = |birds: &[Bird], stars: Vec<usize>| {
                let choices = Choices {
                    stars,
                    ..Choices::default()
                };
                let drawn = pattern.picture(birds, size, &choices, &|_| true);
                drawn.unwrap().picture
            };
            let own = favorites.of(&Design::Pattern(pattern));
            let usual = draw(&birds, Vec::new());
            let is_same = match pattern {
                Pattern::Flower | Pattern::Tiles | Pattern::Mosaic => draw(&birds, own) == usual,
                // It gets them as the only birds, because those that a person has chosen are arranged differently.
                _ => {
                    let own = Vec::from_iter(own.iter().map(|bird| birds[*bird].clone()));
                    draw(&own, Vec::new()) == usual
                }
            };
            assert!(is_same, "{}", pattern.name());
        }
    }

    #[test]
    fn a_branch_has_its_favorites() {
        let birds = made_up::birds(12);
        for seed in 0..4 {
            let own = Favorites::among(&birds).on_branch(12, seed);
            let style = Style {
                seed,
                ..Style::of(Layout::Branch)
            };
            let found = arrange(&birds, [600, 400], &style, &|_| true).unwrap();
            let mut usual = Vec::from_iter(found.places.iter().map(|place| place.bird));
            usual.sort_unstable();
            assert_eq!(own, usual);
            // There is room for five, but not for the others that are still to come.
            let first = Favorites::among(&birds[..5]);
            assert!(first.on_branch(12, seed).len() < 5);
            assert_eq!(first.on_branch(5, seed).len(), 5);
        }
    }

    /// A program can keep copies with few pixels that have the unit of the real birds.
    #[test]
    fn small_copies_have_the_same_favorites() {
        let birds = made_up::birds(9);
        for odd in [0, 1] {
            let mut some = birds.clone();
            for (bird, number) in some.iter_mut().zip(0..).skip(odd).step_by(2) {
                let mut small = made_up::stand_in(number);
                small.is_stand_in = false;
                small.unit = bird.unit;
                *bird = small;
            }
            for pattern in Pattern::ALL {
                let design = Design::Pattern(pattern);
                let [real, copies] = [&birds, &some].map(|all| Favorites::among(all).of(&design));
                assert_eq!(real[0], copies[0], "{}", pattern.name());
            }
        }
    }

    #[test]
    fn only_designs_with_special_birds_have_favorites() {
        let birds = made_up::birds(7);
        let count = |birds: &[Bird], layout: Layout| {
            let favorites = Favorites::among(birds);
            favorites.of(&Design::Layout(layout)).len()
        };
        for layout in [Layout::Stare(None), Layout::Shape(Shape::Bird(None))] {
            assert_eq!(count(&birds, layout.clone()), 1);
            assert_eq!(count(&[], layout), 0);
        }
        for layout in [Layout::Packed, Layout::Shape(Shape::Heart)] {
            assert_eq!(count(&birds, layout), 0);
        }
    }
}
