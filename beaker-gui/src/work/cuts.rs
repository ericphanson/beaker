//! Which birds are still to be cut out, and what comes first. `native` and `web` do the work.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Error, Result};
use beaker::collage::joints::Joints;
use beaker::joints::BIRDS;
use beaker::watch::Watch;

use crate::collage::cutouts::{Cut, Cutout};
use crate::outline::{Outlines, Traced, SIDE};

/// So many birds are done before the others, so that there is something to see soon: a collage and a scene begin with them.
pub const ENOUGH: usize = 5;

/// What a bird needs next. Beaker takes the steps in this order: what needs no model is never behind a model that is still
/// opened, and a bird that only lacks its joints never holds up another one, except the [first](ENOUGH) ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Step {
    /// What is stored about it, or a round piece of its photo if a page shows one.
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
    /// For a bird whose cutout the page has: its joints in fractions of the photo's width, if beaker finds them.
    Joints(Option<Box<Joints>>),
}

/// Why there is no answer. This fails if the work was stopped, because then nobody waits for one, and "stopped" would stay as
/// the problem of a bird.
pub fn problem(error: &Error, watch: &Watch) -> Result<String> {
    watch.check()?;
    Ok(format!("{error:#}"))
}

/// In fractions of the photo's width.
fn on_photo(joints: Joints, cut: &Cut) -> Joints {
    joints.moved(|at| at * (1.0 / cut.width as f32))
}

/// The birds that are not done.
#[derive(Default)]
pub struct Cuts {
    left: Vec<Cut>,
    /// The joints that are stored, by the numbers of the birds for which somebody has looked: nothing if there are none, and
    /// `Some(None)` if the detector does not find any.
    joints: HashMap<u32, Option<Option<Joints>>>,
    /// The birds of a photo that only lack their joints. The page has their outlines.
    cutouts: HashMap<u32, Cutout>,
    /// The birds without a cutout for which somebody has looked.
    seen: HashSet<u32>,
    /// The birds of a collage that were cut out first, without those that beaker doesn't choose because a part is missing.
    first: Vec<u32>,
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
        // It may want round pieces only now.
        let needs_none = |number: &u32| {
            !left
                .iter()
                .any(|cut| cut.number == *number && cut.with_round)
        };
        self.seen
            .retain(|number| is_left(number) && needs_none(number));
        self.left = left;
    }

    fn step(&self, cut: &Cut) -> Step {
        let number = &cut.number;
        let has_looked = !cut.with_joints || self.joints.contains_key(number);
        // They were looked up before the bird was cut out, and the page gets them in another answer.
        let has_joints = cut.has_cutout && matches!(self.joints.get(number), Some(Some(_)));
        match cut.has_cutout || self.cutouts.contains_key(number) {
            true if has_looked && !has_joints => Step::Joints,
            false if cut.has_round || self.seen.contains(number) => Step::Cut,
            // The bones may have been asked for while the bird was cut out.
            _ => Step::Look,
        }
    }

    pub fn next(&self) -> Option<(Step, Cut)> {
        let has_enough = self.first.len() >= ENOUGH;
        let rank = |(step, cut): &(Step, &Cut)| {
            let is_first = has_enough && self.first.contains(&cut.number);
            (*step > Step::Look && !is_first, *step)
        };
        let steps = self.left.iter().map(|cut| (self.step(cut), cut));
        let (step, cut) = steps.min_by_key(rank)?;
        Some((step, cut.clone()))
    }

    /// Whether another bird comes before those that need this step.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn has_before(&self, step: Step) -> bool {
        self.next().is_some_and(|(next, _)| next != step)
    }

    /// Whether the first birds are done. Others can wait for a model that is needed more urgently.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn has_enough(&self) -> bool {
        let is_left = |number: &u32| self.left.iter().any(|cut| cut.number == *number);
        self.first.len() >= ENOUGH && !self.first.iter().any(is_left)
    }

    /// Nothing is stored about a bird, and nobody needs a round piece.
    pub fn skip(&mut self, cut: &Cut) {
        self.seen.insert(cut.number);
    }

    /// Takes the joints that are stored, or nothing if there are none.
    pub fn know(&mut self, cut: &Cut, joints: Option<Option<Joints>>) -> Option<Told> {
        self.joints.insert(cut.number, joints);
        let joints = joints.filter(|_| cut.has_cutout)?;
        self.left.retain(|own| own.number != cut.number);
        Some(Told::Joints(
            joints.map(|joints| on_photo(joints, cut).into()),
        ))
    }

    /// The cutout of a bird that only lacks its joints.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn cutout(&self, cut: &Cut) -> Option<Cutout> {
        self.cutouts.get(&cut.number).cloned()
    }

    /// Takes the cutout of a bird, a round piece of its photo, or why there is none.
    pub fn put(&mut self, cut: &Cut, cutout: Result<Cutout>) -> Option<Told> {
        let number = cut.number;
        let cutout = cutout.map(|cutout| cutout.of(cut));
        let is_round = cutout.as_ref().is_ok_and(|cutout| cutout.is_round);
        let joints = self.joints.get(&number).copied().flatten();
        let is_outline = Outlines::is_own(number);
        self.cutouts.remove(&number);
        let mut waits = is_round;
        for own in self.left.iter_mut().filter(|own| own.number == number) {
            own.has_round |= is_round;
            let Ok(cutout) = &cutout else {
                continue;
            };
            if is_round || !own.with_joints {
                continue;
            }
            if !is_outline {
                // The page gets an answer about the joints in any case.
                own.has_cutout = joints.flatten().is_none();
                waits = own.has_cutout;
            } else if joints.is_none() {
                self.cutouts.insert(number, cutout.at_most(SIDE));
                waits = true;
            }
        }
        self.left.retain(|own| own.number != number || waits);
        if !is_outline && self.first.len() < ENOUGH {
            let bird = cutout.as_ref().ok().filter(|_| !is_round);
            let bird = bird.and_then(Cutout::small);
            if bird.is_some_and(|bird| bird.missing_part().is_none()) {
                self.first.push(number);
            }
        }
        let cutout = cutout.map_err(|error| format!("{error:#}"));
        if !is_outline {
            let joints = joints.flatten().filter(|_| !is_round);
            let with_joints = |cutout: Cutout| match joints {
                Some(joints) => cutout.with_joints(joints, cut.width),
                None => cutout,
            };
            return Some(Told::Cutout(cutout.map(with_joints).map(Box::new)));
        }
        let trace = |cutout: Cutout| Traced::of(&cutout, joints.map(Ok), cut.width);
        Some(Told::Traced(cutout.map(trace)))
    }

    /// The birds that only lack their joints. They are still here until `join`.
    pub fn without_joints(&self) -> Vec<Cut> {
        let mut cuts = self.left.clone();
        cuts.retain(|cut| self.step(cut) == Step::Joints);
        cuts
    }

    /// Those of one photo for which the model is asked next. A whole flock would take too long, because nothing else can be done
    /// meanwhile.
    pub fn group(&self, path: &Path) -> Vec<Cut> {
        let mut cuts = self.without_joints();
        cuts.retain(|cut| cut.path == path);
        cuts.truncate(BIRDS);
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
            } else if cut.has_cutout {
                // Without an answer, they are guessed from the outline, as if there were none.
                let joints = found.as_ref().ok().and_then(|all| all[k]);
                let joints = joints.map(|joints| on_photo(joints, cut).into());
                told.push((cut.number, Told::Joints(joints)));
            }
        }
        told
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use anyhow::anyhow;

    use super::*;
    use crate::collage::cutouts::joints_on;
    use crate::{examples, outline};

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
            with_round: number < PHOTO,
            has_round: false,
            has_cutout: false,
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

    /// What comes next, and then what the page gets to know after this answer. No joints are stored.
    fn put(cuts: &mut Cuts, step: Step, number: u32, is_round: bool) -> Option<Told> {
        let (next, cut) = cuts.next().unwrap();
        assert_eq!((next, cut.number), (step, number));
        if step == Step::Look && cut.with_joints {
            cuts.know(&cut, None);
        }
        if is_round && !cut.with_round {
            cuts.skip(&cut);
            return None;
        }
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
        let birds = cuts.group("photo.jpg".as_ref());
        let mut told = cuts.join(&birds, &Ok(vec![joints()]));
        assert_eq!((birds.len(), told.len()), (1, 1));
        let (number, told) = told.remove(0);
        assert_eq!((number, traced(Some(told))), (PHOTO, Some(Some(true))));
        assert!(cuts.next().is_none());
    }

    #[test]
    fn birds_of_a_collage_get_their_joints_later() {
        // Those that are stored come with the cutout.
        let mut cuts = Cuts::new(vec![cut(0, "photo.jpg", true)]);
        let (_, own) = cuts.next().unwrap();
        assert!(cuts.know(&own, Some(joints())).is_none());
        let Some(Told::Cutout(Ok(whole))) = cuts.put(&own, cutout(false)) else {
            panic!("there is no cutout");
        };
        let known = whole.about.joints.unwrap();
        assert!(cuts.next().is_none());

        // If there are none in the store, the page gets its cutout first, and then the joints, whatever the store says.
        for (stored, step) in [(None, Step::Joints), (Some(None), Step::Look)] {
            let mut cuts = Cuts::new(vec![cut(0, "photo.jpg", true)]);
            let (_, own) = cuts.next().unwrap();
            assert!(cuts.know(&own, stored).is_none());
            let told = cuts.put(&own, cutout(false));
            assert!(
                matches!(told, Some(Told::Cutout(Ok(cutout))) if cutout.about.joints.is_none())
            );
            let (next, own) = cuts.next().unwrap();
            assert_eq!((next, own.has_cutout), (step, true));
            let told = match stored {
                Some(_) => cuts.know(&own, stored),
                None => Some(cuts.join(&[own], &Ok(vec![joints()])).remove(0).1),
            };
            let Some(Told::Joints(found)) = told else {
                panic!("the page waits for them");
            };
            assert_eq!(found.is_some(), stored.is_none());
            assert!(cuts.next().is_none());
        }

        // When the birds of a collage begin to move, all are cut out already. Another bird has no joints.
        let without_joints = |number| Cut {
            has_cutout: true,
            ..cut(number, "photo.jpg", true)
        };
        let mut cuts = Cuts::new([0, 1].map(without_joints).into());
        for _ in 0..2 {
            let (step, cut) = cuts.next().unwrap();
            assert_eq!(step, Step::Look);
            assert!(cuts.know(&cut, None).is_none());
        }
        let birds = cuts.group("photo.jpg".as_ref());
        let told = cuts.join(&birds, &Ok(vec![joints(), None]));
        let told = Vec::from_iter(told.into_iter().map(|(number, told)| match told {
            Told::Joints(joints) => (number, joints),
            _ => panic!("only the joints are missing"),
        }));
        assert!(matches!(told[..], [(0, Some(_)), (1, None)]));
        // They are at the same places of the cutout.
        let found = told[0].1.as_deref().copied().unwrap();
        let found = joints_on(&whole.about, whole.pixels.width(), found).unwrap();
        assert!((found.bill.at - known.bill.at).length() < 0.01);
        assert!((found.tail.at - known.tail.at).length() < 0.01);
        assert!(cuts.next().is_none());

        // If they are stored, no model is needed.
        let mut cuts = Cuts::new(vec![without_joints(0)]);
        let (_, own) = cuts.next().unwrap();
        let told = cuts.know(&own, Some(None));
        assert!(matches!(told, Some(Told::Joints(None))) && cuts.next().is_none());
    }

    #[test]
    fn the_first_birds_are_done_before_the_others() {
        let all = (0..8).map(|k| cut(k, &format!("{k}.jpg"), true));
        let mut cuts = Cuts::new(all.collect());
        for k in 0..8 {
            put(&mut cuts, Step::Look, k, true);
        }
        for k in 0..5 {
            assert!(!cuts.has_enough());
            put(&mut cuts, Step::Cut, k, false);
        }
        // A model that is opened for their joints is not behind the other birds.
        assert!(!cuts.has_before(Step::Joints));
        for k in 0..5 {
            assert!(!cuts.has_enough());
            let (step, own) = cuts.next().unwrap();
            assert_eq!((step, own.number), (Step::Joints, k));
            cuts.join(&[own], &Ok(vec![joints()]));
        }
        assert!(cuts.has_enough());
        // The others need each model only once more.
        for k in 5..8 {
            put(&mut cuts, Step::Cut, k, false);
        }
        assert_eq!(cuts.next().unwrap().0, Step::Joints);
        // Without joints, five birds are enough as soon as they are cut out.
        let all = (0..6).map(|k| cut(k, "photo.jpg", false));
        let mut cuts = Cuts::new(all.collect());
        (0..6).for_each(|k| _ = put(&mut cuts, Step::Look, k, true));
        for k in 0..5 {
            assert!(!cuts.has_enough());
            put(&mut cuts, Step::Cut, k, false);
        }
        assert!(cuts.has_enough() && cuts.next().is_some());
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
        cuts.know(&two, Some(joints()));
        let told = cuts.put(&two, cutout(false));
        assert_eq!(traced(told), Some(Some(true)));
        assert!(cuts.next().is_none());
    }

    #[test]
    fn bones_can_be_asked_for_while_the_bird_is_cut_out() {
        for stored in [None, Some(joints())] {
            let mut cuts = Cuts::new(vec![cut(PHOTO, "photo.jpg", false)]);
            put(&mut cuts, Step::Look, PHOTO, true);
            let (_, running) = cuts.next().unwrap();
            cuts.replace(vec![cut(PHOTO, "photo.jpg", true)]);
            assert_eq!(traced(cuts.put(&running, cutout(false))), Some(None));
            // No model is needed if its joints are stored.
            let (step, cut) = cuts.next().unwrap();
            assert_eq!(step, Step::Look);
            cuts.know(&cut, stored);
            let own = cuts.cutout(&cut).unwrap();
            let told = cuts.put(&cut, Ok(own));
            assert_eq!(traced(told), Some(stored.map(|_| true)));
            let next = cuts.next().map(|(step, _)| step);
            assert_eq!(next, stored.is_none().then_some(Step::Joints));
        }
    }

    #[test]
    fn a_flock_lets_others_go_first() {
        let flock = (0..20).map(|k| cut(PHOTO + k, "flock.jpg", true));
        let mut cuts = Cuts::new(flock.collect());
        for k in 0..20 {
            put(&mut cuts, Step::Look, PHOTO + k, false);
        }
        let mut sizes = Vec::new();
        while let Some((Step::Joints, cut)) = cuts.next() {
            let birds = cuts.group(&cut.path);
            sizes.push(birds.len());
            let found = Ok(vec![joints(); birds.len()]);
            assert_eq!(cuts.join(&birds, &found).len(), birds.len());
        }
        assert_eq!(sizes, [8, 8, 4]);
        assert!(cuts.next().is_none());
    }

    #[test]
    fn a_new_worker_goes_on_with_birds_that_lack_their_bones() {
        // What the page would send to it.
        let mut page = vec![
            cut(PHOTO, "photo.jpg", true),
            cut(PHOTO + 1, "photo.jpg", true),
        ];
        let mut cuts = Cuts::new(page.clone());
        for (k, left) in [(0, 2), (1, 2)] {
            let Some(Told::Traced(traced)) = put(&mut cuts, Step::Look, PHOTO + k, false) else {
                panic!("there is no outline");
            };
            outline::note(&mut page, PHOTO + k, &traced);
            assert_eq!(page.len(), left);
        }
        let birds = cuts.group("photo.jpg".as_ref());
        let told = cuts.join(&birds, &Ok(vec![joints(), None]));
        for (left, (number, told)) in [1, 0].into_iter().zip(told) {
            let Told::Traced(traced) = told else {
                panic!("there are no bones");
            };
            outline::note(&mut page, number, &traced);
            assert_eq!(page.len(), left);
        }
        // Without a request for bones, or after a problem, nothing follows the outline.
        for (with_joints, problem) in [(false, None), (true, Some("the photo is gone"))] {
            let mut page = vec![cut(PHOTO, "photo.jpg", with_joints)];
            let traced = Traced::of(&cutout(false).unwrap(), None, 1400);
            let answer = problem.map_or(Ok(traced), |problem| Err(problem.into()));
            outline::note(&mut page, PHOTO, &answer);
            assert!(page.is_empty());
        }
    }

    #[test]
    fn stopped_work_has_no_problem() {
        let stop = AtomicBool::new(false);
        let watch = Watch {
            stop: &stop,
            ..Watch::default()
        };
        let error = anyhow!("no connection").context("cannot download");
        let told = problem(&error, &watch);
        assert_eq!(told.unwrap(), "cannot download: no connection");
        stop.store(true, Ordering::Relaxed);
        assert!(problem(&error, &watch).is_err());
    }

    #[test]
    fn a_problem_is_forgotten() {
        let again = || vec![cut(PHOTO, "photo.jpg", true)];
        let mut cuts = Cuts::new(again());
        for found in [Err("no connection".to_owned()), Ok(vec![joints()])] {
            put(&mut cuts, Step::Look, PHOTO, false);
            let birds = cuts.without_joints();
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
