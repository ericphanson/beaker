//! Which birds are still to be cut out, and what comes first. `native` and `web` do the work.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use beaker::collage::joints::Joints;

use crate::collage::cutouts::{Cut, Cutout};
use crate::outline::{Outlines, Traced, SIDE};

/// What a bird needs next. Beaker takes the steps in this order: what needs no model is never behind a model that is still
/// opened, and a bird that only lacks its joints never holds up another one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Step {
    /// What is stored about it, or a round piece of its photo.
    Look,
    Cut,
    Joints,
}

/// What the page gets to know about a bird.
#[derive(Debug)]
pub enum Told {
    /// For a collage.
    Cutout(Result<Box<Cutout>, String>),
    Traced(Result<Traced, String>),
}

/// The birds that are not done.
#[derive(Default)]
pub struct Cuts {
    left: Vec<Cut>,
    /// The joints that are known already, by the numbers of the birds. `None` if the detector does not find any.
    joints: HashMap<u32, Option<Joints>>,
    /// The birds that only lack their joints. The page has their outlines.
    cutouts: HashMap<u32, Cutout>,
}

impl Cuts {
    pub fn new(left: Vec<Cut>) -> Self {
        Self {
            left,
            ..Self::default()
        }
    }

    /// The page wants these birds now. It may want the joints of a bird only now.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn replace(&mut self, left: Vec<Cut>) {
        let is_left = |number: &u32| left.iter().any(|cut| cut.number == *number);
        self.joints.retain(|number, _| is_left(number));
        self.cutouts.retain(|number, _| is_left(number));
        self.left = left;
    }

    fn step(&self, cut: &Cut) -> Step {
        match cut.has_round {
            _ if self.cutouts.contains_key(&cut.number) => Step::Joints,
            true => Step::Cut,
            false => Step::Look,
        }
    }

    pub fn next(&self) -> Option<(Step, Cut)> {
        let steps = self.left.iter().map(|cut| (self.step(cut), cut));
        let (step, cut) = steps.min_by_key(|(step, _)| *step)?;
        Some((step, cut.clone()))
    }

    /// Whether another bird comes before those that need this step.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn has_before(&self, step: Step) -> bool {
        self.left.iter().any(|cut| self.step(cut) < step)
    }

    /// Takes joints that were stored.
    pub fn know(&mut self, cut: &Cut, joints: Option<Joints>) {
        self.joints.insert(cut.number, joints);
    }

    /// Takes the cutout of a bird, a round piece of its photo, or why there is none.
    pub fn put(&mut self, cut: &Cut, cutout: Result<Cutout>) -> Option<Told> {
        let number = cut.number;
        let cutout = cutout.map(|cutout| cutout.of(cut));
        let is_round = cutout.as_ref().is_ok_and(|cutout| cutout.is_round);
        let joints = self.joints.get(&number).copied();
        for own in self.left.iter_mut().filter(|own| own.number == number) {
            own.has_round |= is_round;
            if let (true, None, false, Ok(cutout)) = (own.with_joints, joints, is_round, &cutout) {
                self.cutouts.insert(number, cutout.at_most(SIDE));
            }
        }
        let waits = is_round || self.cutouts.contains_key(&number);
        self.left.retain(|own| own.number != number || waits);
        let cutout = cutout.map_err(|error| format!("{error:#}"));
        if !Outlines::is_own(number) {
            return Some(Told::Cutout(cutout.map(Box::new)));
        }
        // The round piece has no outline.
        let trace = |cutout: Cutout| Traced::of(&cutout, joints.map(Ok), cut.width);
        (!is_round).then(|| Told::Traced(cutout.map(trace)))
    }

    /// The birds that only lack their joints, all of them or those of one photo. They are still here until `join`.
    pub fn without_joints(&self, path: Option<&Path>) -> Vec<Cut> {
        let mut cuts = self.left.clone();
        cuts.retain(|cut| {
            self.step(cut) == Step::Joints && path.is_none_or(|path| cut.path == path)
        });
        cuts
    }

    /// Takes the joints of these birds, or why there are none. Nothing remembers a problem, so that somebody can try again.
    pub fn join(
        &mut self,
        cuts: &[Cut],
        found: &Result<Vec<Option<Joints>>, String>,
    ) -> Vec<(u32, Told)> {
        let mut told = Vec::new();
        for (k, cut) in cuts.iter().enumerate() {
            self.left.retain(|own| own.number != cut.number);
            // The page may be at another photo by now.
            if let Some(cutout) = self.cutouts.remove(&cut.number) {
                let joints = found.as_ref().map(|all| all[k]).map_err(String::clone);
                let traced = Traced::of(&cutout, Some(joints), cut.width);
                told.push((cut.number, Told::Traced(Ok(traced))));
            }
        }
        told
    }
}

#[cfg(test)]
mod tests {
    use anyhow::anyhow;

    use super::*;
    use crate::examples;

    /// The number of the first bird of a photo. Those of a collage begin with 0.
    const PHOTO: u32 = 1 << 31;

    fn cut(number: u32, path: &str, with_joints: bool) -> Cut {
        Cut {
            number,
            path: path.into(),
            width: 1400,
            index: 0,
            bird: examples::birds().remove(0).2,
            habitat: None,
            has_round: false,
            with_joints,
        }
    }

    fn cutout(is_round: bool) -> Result<Cutout> {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/cutouts");
        let (file, part, bird) = examples::birds().remove(0);
        let file = std::fs::read(folder.join(file)).unwrap();
        let cutout = Cutout::stored(&file, part, 1400, &bird).unwrap();
        Ok(Cutout { is_round, ..cutout })
    }

    fn joints() -> Option<Joints> {
        examples::joints(examples::birds()[0].0.as_ref(), 0)
    }

    /// What comes next, and then what the page gets to know after this answer.
    fn put(cuts: &mut Cuts, step: Step, number: u32, is_round: bool) -> Option<Told> {
        let (next, cut) = cuts.next().unwrap();
        assert_eq!((next, cut.number), (step, number));
        cuts.put(&cut, cutout(is_round))
    }

    /// Whether there is an outline, and whether there are bones with it, or a reason why not.
    fn traced(told: Option<Told>) -> Option<Option<bool>> {
        let Some(Told::Traced(Ok(traced))) = told else {
            return None;
        };
        assert!(!traced.lines.is_empty());
        Some(traced.bones.map(|bones| bones.is_ok()))
    }

    #[test]
    fn a_bird_that_lacks_its_joints_holds_up_no_other_one() {
        let collage = [0, 1, 2].map(|number| cut(number, "other.jpg", false));
        let mut cuts = Cuts::new([vec![cut(PHOTO, "photo.jpg", true)], collage.into()].concat());
        // All have a round piece before the first model is there.
        assert!(cuts.has_before(Step::Cut));
        assert!(put(&mut cuts, Step::Look, PHOTO, true).is_none());
        for number in 0..3 {
            let told = put(&mut cuts, Step::Look, number, true);
            assert!(matches!(told, Some(Told::Cutout(Ok(cutout))) if cutout.is_round));
        }
        // While that is opened, there is nothing else to do.
        assert!(!cuts.has_before(Step::Cut));
        // The outline does not wait for the bones, and the collage does not, either.
        let told = put(&mut cuts, Step::Cut, PHOTO, false);
        assert_eq!(traced(told), Some(None));
        for number in 0..3 {
            let told = put(&mut cuts, Step::Cut, number, false);
            assert!(matches!(told, Some(Told::Cutout(Ok(cutout))) if !cutout.is_round));
        }
        assert_eq!(cuts.next().unwrap().0, Step::Joints);
        assert!(!cuts.has_before(Step::Joints));
        let birds = cuts.without_joints(Some("photo.jpg".as_ref()));
        let mut told = cuts.join(&birds, &Ok(vec![joints()]));
        assert_eq!((birds.len(), told.len()), (1, 1));
        let (number, told) = told.remove(0);
        assert_eq!((number, traced(Some(told))), (PHOTO, Some(Some(true))));
        assert!(cuts.next().is_none());
    }

    #[test]
    fn what_is_stored_appears_while_a_model_is_opened() {
        let mut cuts = Cuts::new(vec![cut(PHOTO, "one.jpg", true)]);
        put(&mut cuts, Step::Look, PHOTO, false);
        assert!(!cuts.has_before(Step::Joints));
        // Somebody goes to another photo, whose cutout and joints are stored.
        cuts.replace(vec![cut(PHOTO + 1, "two.jpg", true)]);
        assert!(cuts.has_before(Step::Joints));
        let (_, two) = cuts.next().unwrap();
        cuts.know(&two, joints());
        let told = put(&mut cuts, Step::Look, PHOTO + 1, false);
        assert_eq!(traced(told), Some(Some(true)));
        assert!(cuts.next().is_none());
    }

    #[test]
    fn bones_can_be_asked_for_while_the_bird_is_cut_out() {
        let mut cuts = Cuts::new(vec![cut(PHOTO, "photo.jpg", false)]);
        put(&mut cuts, Step::Look, PHOTO, true);
        let (_, running) = cuts.next().unwrap();
        cuts.replace(vec![cut(PHOTO, "photo.jpg", true)]);
        assert_eq!(traced(cuts.put(&running, cutout(false))), Some(None));
        assert_eq!(cuts.next().unwrap().0, Step::Joints);
    }

    #[test]
    fn a_problem_is_forgotten() {
        let again = || vec![cut(PHOTO, "photo.jpg", true)];
        let mut cuts = Cuts::new(again());
        for found in [Err("no connection".to_owned()), Ok(vec![joints()])] {
            put(&mut cuts, Step::Look, PHOTO, false);
            let birds = cuts.without_joints(None);
            let (_, told) = cuts.join(&birds, &found).remove(0);
            assert_eq!(traced(Some(told)), Some(Some(found.is_ok())));
            assert!(cuts.next().is_none());
            cuts.replace(again());
        }
        // The same for a bird that cannot be cut out.
        let (_, bird) = cuts.next().unwrap();
        let told = cuts.put(&bird, Err(anyhow!("the photo is gone")));
        assert!(matches!(told, Some(Told::Traced(Err(_)))));
        assert!(cuts.next().is_none());
    }
}
