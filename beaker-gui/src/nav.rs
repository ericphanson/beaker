//! Where one is: a place, and how far one went into it. The path in the sentence, Esc and the tabs all go by this.

use crate::collection::{Item, Within};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Place {
    #[default]
    LifeList,
    Photos,
    Series,
    Collages,
}

impl Place {
    pub const ALL: [Place; 4] = [
        Place::LifeList,
        Place::Photos,
        Place::Series,
        Place::Collages,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Place::LifeList => "Life list",
            Place::Photos => "Photos",
            Place::Series => "Series",
            Place::Collages => "Collages",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// By the scientific name.
    Family(String),
    /// A species, or a genus or family for birds that are not named more closely, by the scientific name. "" for birds
    /// without a name.
    Kind(String),
    /// The page of a photo, with one of its birds in the focus.
    Photo(Item),
}

/// Every place remembers how far one went into it.
#[derive(Debug, Default)]
pub struct Nav {
    pub place: Place,
    steps: [Vec<Step>; 4],
}

impl Nav {
    pub fn steps(&self) -> &[Step] {
        &self.steps[self.place as usize]
    }

    fn steps_mut(&mut self) -> &mut Vec<Step> {
        &mut self.steps[self.place as usize]
    }

    /// Goes to a place as it was left, or to its beginning if one is there already.
    pub fn go(&mut self, place: Place) {
        if self.place == place {
            self.steps_mut().clear();
        }
        self.place = place;
    }

    pub fn enter(&mut self, step: Step) {
        let steps = self.steps_mut();
        // The page of another photo or species replaces this one, so that Esc leads out of it at once.
        let is_same = |last: &Step| std::mem::discriminant(last) == std::mem::discriminant(&step);
        if steps.last().is_some_and(is_same) {
            steps.pop();
        }
        steps.push(step);
    }

    /// Goes one step back. Returns whether there was one.
    pub fn up(&mut self) -> bool {
        self.steps_mut().pop().is_some()
    }

    /// Goes back to the first `steps` steps.
    pub fn back(&mut self, steps: usize) {
        self.steps_mut().truncate(steps);
    }

    /// Goes back from the pages of photos in all places.
    pub fn leave_photos(&mut self) {
        for steps in &mut self.steps {
            steps.retain(|step| !matches!(step, Step::Photo(_)));
        }
    }

    pub fn within(&self) -> Within {
        let within = |step: &Step| match step {
            Step::Family(family) => Some(Within::Family(family.clone())),
            Step::Kind(kind) => Some(Within::Kind(kind.clone())),
            Step::Photo(_) => None,
        };
        self.steps()
            .iter()
            .rev()
            .find_map(within)
            .unwrap_or_default()
    }

    /// The photo whose page is open.
    pub fn photo(&self) -> Option<Item> {
        match self.steps().last()? {
            Step::Photo(item) => Some(*item),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_place_remembers_where_one_was() {
        let mut nav = Nav::default();
        nav.enter(Step::Family("Ardeidae".into()));
        nav.enter(Step::Kind("Ardea alba".into()));
        nav.enter(Step::Kind("Ardea cinerea".into()));
        nav.enter(Step::Photo(Item::bird(3, 0)));
        assert_eq!(nav.within(), Within::Kind("Ardea cinerea".into()));
        nav.go(Place::Series);
        assert_eq!((nav.within(), nav.photo()), (Within::Everything, None));
        assert!(!nav.up());
        nav.go(Place::LifeList);
        assert_eq!(nav.photo(), Some(Item::bird(3, 0)));
        assert!(nav.up() && nav.up());
        assert_eq!(nav.within(), Within::Family("Ardeidae".into()));
        nav.go(Place::LifeList);
        assert_eq!(nav.steps(), []);
    }
}
