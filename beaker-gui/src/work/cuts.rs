//! Which birds are still to be cut out, in which photos beaker looks for water and ground, and what comes first. `native` and `web` do the work.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Error, Result};
use beaker::animation::scene::Stage;
use beaker::collage::joints::Joints;
use beaker::detector::Bird;
use beaker::joints::BIRDS;
use beaker::watch::Watch;
use serde::{Deserialize, Serialize};

use crate::collage::cutouts::{Cut, Cutout, NoCutout};
use crate::collection::Collection;
use crate::outline::{Outlines, Traced, SIDE};

/// What the page waits for: the most urgent first.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Wants {
    pub cuts: Vec<Cut>,
    pub surveys: Vec<Survey>,
}

impl Wants {
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn is_empty(&self) -> bool {
        self.cuts.is_empty() && self.surveys.is_empty()
    }
}

/// A photo in which beaker looks for the sky, the water and the ground. What it finds belongs to exactly this question.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Survey {
    pub photo: usize,
    pub path: PathBuf,
    /// Its width divided by its height.
    pub ratio: f32,
    /// As in [`Stage::birds`], because nobody can see what is behind them.
    pub birds: Vec<[f32; 4]>,
}

impl Survey {
    /// Nothing if the size of the photo is not known yet.
    pub fn of(collection: &Collection, photo: usize) -> Option<Self> {
        let own = &collection.photos[photo];
        let path = own.source.path.clone();
        Some(Self::new(photo, path, own.size()?, own.birds()))
    }

    pub fn new(photo: usize, path: PathBuf, size: [u32; 2], birds: &[Bird]) -> Self {
        let [width, height] = size.map(|side| side as f32);
        let birds = birds.iter().map(|bird| bird.body.bbox);
        let birds = birds.map(|at| [at.x1 / width, at.y1 / height, at.x2 / width, at.y2 / height]);
        Self {
            photo,
            path,
            ratio: width / height,
            birds: birds.collect(),
        }
    }

    /// What the model has found.
    pub fn stage(&self, chances: &[f32]) -> Stage {
        Stage::of_photo(chances, self.ratio, self.birds.clone())
    }
}

/// What there is to do next. Beaker takes the steps in this order: what needs no model is never behind a model that is still
/// opened, and a bird that only lacks its joints never holds up another one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Step {
    /// What is stored about a bird, or a round piece of its photo.
    Look,
    /// A whole scene waits for it.
    Survey,
    Cut,
    Joints,
}

/// What the page gets to know about a bird. Each bird in the list gets its own answer, also if it can't be cut out, so the page
/// never has to hear that the work is over.
#[derive(Debug)]
pub enum Told {
    /// For a collage.
    Cutout(Result<Box<Cutout>, NoCutout>),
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

/// The answer for a bird if the model that it needs next doesn't work.
pub fn failed(cut: &Cut, problem: &str) -> Told {
    match (Outlines::is_own(cut.number), cut.has_cutout) {
        // An outline that the page has already stays.
        (true, _) => Told::Traced(Err(problem.into())),
        // The joints are guessed from the outline, as if the detector had found none.
        (false, true) => Told::Joints(None),
        (false, false) => Told::Cutout(Err(NoCutout::Model(problem.into()))),
    }
}

/// In fractions of the photo's width.
fn on_photo(joints: Joints, cut: &Cut) -> Joints {
    joints.moved(|at| at * (1.0 / cut.width as f32))
}

/// The birds that are not done. One leaves the list only with its answer, or if the page does not want it any more.
#[derive(Default)]
pub struct Cuts {
    left: Vec<Cut>,
    /// The joints that are stored, by the numbers of the birds for which somebody has looked: nothing if there are none, and
    /// `Some(None)` if the detector does not find any.
    joints: HashMap<u32, Option<Option<Joints>>>,
    /// The birds that only lack their joints. The page has their outlines.
    cutouts: HashMap<u32, Cutout>,
    surveys: Vec<Survey>,
}

impl Cuts {
    /// The page wants these now. It may want the joints of a bird only now.
    pub fn replace(&mut self, Wants { cuts, surveys }: Wants) {
        let left = cuts;
        let is_left = |number: &u32| left.iter().any(|cut| cut.number == *number);
        self.joints.retain(|number, _| is_left(number));
        self.cutouts.retain(|number, _| is_left(number));
        (self.left, self.surveys) = (left, surveys);
    }

    /// The photo that is next, unless there is something to do before that.
    pub fn survey(&self) -> Option<Survey> {
        let survey = self.surveys.first()?;
        (!self.has_before(Step::Survey)).then(|| survey.clone())
    }

    /// Takes what was found in a photo, or why the model doesn't work, which is the answer for all photos. The inner error is only
    /// about this photo. Fails if the work was stopped.
    pub fn surveyed(
        &mut self,
        survey: &Survey,
        found: Result<Result<Stage>>,
        watch: &Watch,
    ) -> Result<Vec<(Survey, Result<Stage, String>)>> {
        let surveys = match &found {
            Ok(_) => {
                self.surveys.retain(|own| own != survey);
                vec![survey.clone()]
            }
            Err(_) => std::mem::take(&mut self.surveys),
        };
        let found = match found.and_then(|found| found) {
            Ok(stage) => Ok(stage),
            Err(error) => Err(problem(&error, watch)?),
        };
        let told = surveys.into_iter().map(|survey| (survey, found.clone()));
        Ok(told.collect())
    }

    fn step(&self, cut: &Cut) -> Step {
        let number = &cut.number;
        let has_looked = !cut.with_joints || self.joints.contains_key(number);
        match cut.has_cutout || self.cutouts.contains_key(number) {
            true if has_looked => Step::Joints,
            false if cut.has_round => Step::Cut,
            // The bones may have been asked for while the bird was cut out.
            _ => Step::Look,
        }
    }

    /// The bird that is next.
    pub fn next(&self) -> Option<(Step, Cut)> {
        let steps = self.left.iter().map(|cut| (self.step(cut), cut));
        let (step, cut) = steps.min_by_key(|(step, _)| *step)?;
        Some((step, cut.clone()))
    }

    /// Whether there is something to do before this step.
    pub fn has_before(&self, step: Step) -> bool {
        let has_survey = step > Step::Survey && !self.surveys.is_empty();
        has_survey || self.left.iter().any(|cut| self.step(cut) < step)
    }

    /// Takes the joints that are stored, or nothing if there are none.
    pub fn know(&mut self, cut: &Cut, joints: Option<Option<Joints>>) -> Option<(u32, Told)> {
        self.joints.insert(cut.number, joints);
        let joints = joints.filter(|_| cut.has_cutout)?;
        self.left.retain(|own| own.number != cut.number);
        let joints = joints.map(|joints| on_photo(joints, cut).into());
        Some((cut.number, Told::Joints(joints)))
    }

    /// The cutout of a bird that only lacks its joints.
    pub fn cutout(&self, cut: &Cut) -> Option<Cutout> {
        self.cutouts.get(&cut.number).cloned()
    }

    /// Takes the cutout of a bird, a round piece of its photo, or why there is none.
    pub fn put(&mut self, cut: &Cut, cutout: Result<Cutout>) -> Option<(u32, Told)> {
        let number = cut.number;
        let cutout = cutout.map(|cutout| cutout.of(cut));
        let is_round = cutout.as_ref().is_ok_and(|cutout| cutout.is_round);
        let joints = self.joints.get(&number).copied().flatten();
        let is_outline = Outlines::is_own(number);
        self.cutouts.remove(&number);
        for own in self.left.iter_mut().filter(|own| own.number == number) {
            own.has_round |= is_round;
            let lacks_joints = is_outline && own.with_joints && joints.is_none();
            if let (true, false, Ok(cutout)) = (lacks_joints, is_round, &cutout) {
                self.cutouts.insert(number, cutout.at_most(SIDE));
            }
        }
        let waits = is_round || self.cutouts.contains_key(&number);
        self.left.retain(|own| own.number != number || waits);
        let cutout = cutout.map_err(|error| format!("{error:#}"));
        if !is_outline {
            let cutout = cutout.map_err(NoCutout::Bird);
            let joints = joints.flatten().filter(|_| !is_round);
            let with_joints = |cutout: Cutout| match joints {
                Some(joints) => cutout.with_joints(joints, cut.width),
                None => cutout,
            };
            let cutout = cutout.map(with_joints).map(Box::new);
            return Some((number, Told::Cutout(cutout)));
        }
        // The round piece has no outline.
        let trace = |cutout: Cutout| Traced::of(&cutout, joints, cut.width);
        (!is_round).then(|| (number, Told::Traced(cutout.map(trace))))
    }

    /// The birds that need this step next.
    pub fn at(&self, step: Step) -> Vec<Cut> {
        let mut cuts = self.left.clone();
        cuts.retain(|cut| self.step(cut) == step);
        cuts
    }

    /// Those of one photo for which the model is asked next. A whole flock would take too long, because nothing else can be done
    /// meanwhile.
    pub fn group(&self, path: &Path) -> Vec<Cut> {
        let mut cuts = self.at(Step::Joints);
        cuts.retain(|cut| cut.path == path);
        cuts.truncate(BIRDS);
        cuts
    }

    /// Takes the joints of these birds.
    pub fn join(&mut self, cuts: &[Cut], found: &[Option<Joints>]) -> Vec<(u32, Told)> {
        let mut told = Vec::new();
        for (cut, joints) in cuts.iter().zip(found) {
            let answer = if let Some(cutout) = self.cutouts.remove(&cut.number) {
                let traced = Traced::of(&cutout, Some(*joints), cut.width);
                Told::Traced(Ok(traced))
            } else if cut.has_cutout {
                Told::Joints(joints.map(|joints| on_photo(joints, cut).into()))
            } else {
                // The page has left this photo. If it has come back since, the bird is in the list again, and begins anew.
                continue;
            };
            self.left.retain(|own| own.number != cut.number);
            told.push((cut.number, answer));
        }
        told
    }

    /// The model that these birds need next doesn't work. Nothing remembers that, so that somebody can try again.
    pub fn fail(&mut self, cuts: &[Cut], problem: &str) -> Vec<(u32, Told)> {
        let is_one = |number: u32| cuts.iter().any(|cut| cut.number == number);
        self.left.retain(|own| !is_one(own.number));
        self.cutouts.retain(|number, _| !is_one(*number));
        let told = cuts.iter().map(|cut| (cut.number, failed(cut, problem)));
        told.collect()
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

    fn wanted(left: Vec<Cut>) -> Cuts {
        let mut cuts = Cuts::default();
        cuts.replace(only(left));
        cuts
    }

    fn only(cuts: Vec<Cut>) -> Wants {
        Wants {
            cuts,
            ..Wants::default()
        }
    }

    fn cut(number: u32, path: &str, with_joints: bool) -> Cut {
        Cut {
            number,
            path: path.into(),
            width: 1400,
            index: 0,
            bird: examples::birds().remove(0).2,
            habitat: None,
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
        let (told_of, told) = cuts.put(&cut, cutout(is_round))?;
        assert_eq!(told_of, number);
        Some(told)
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
        let mut cuts = wanted([vec![cut(PHOTO, "photo.jpg", true)], collage.into()].concat());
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
        let mut told = cuts.join(&birds, &[joints()]);
        assert_eq!((birds.len(), told.len()), (1, 1));
        let (number, told) = told.remove(0);
        assert_eq!((number, traced(Some(told))), (PHOTO, Some(Some(true))));
        assert!(cuts.next().is_none());
    }

    #[test]
    fn photos_come_before_the_models_for_birds() {
        let survey = |photo| Survey {
            photo,
            path: "photo.jpg".into(),
            ratio: 1.5,
            birds: Vec::new(),
        };
        let mut cuts = Cuts::default();
        cuts.replace(Wants {
            cuts: vec![cut(0, "photo.jpg", false)],
            surveys: [0, 1, 2].map(survey).into(),
        });
        assert_eq!(cuts.survey(), None);
        put(&mut cuts, Step::Look, 0, true);
        assert_eq!(cuts.survey(), Some(survey(0)));
        assert!(cuts.has_before(Step::Cut));
        // If one cannot be read, the others can.
        let watch = Watch::default();
        let told = cuts.surveyed(&survey(0), Ok(Err(anyhow!("it is gone"))), &watch);
        assert_eq!(told.unwrap(), [(survey(0), Err("it is gone".into()))]);
        assert_eq!(cuts.survey(), Some(survey(1)));
        // Without the model, there is an answer for all of them.
        let told = cuts.surveyed(&survey(1), Err(anyhow!("no memory")), &watch);
        let told = Vec::from_iter(told.unwrap().into_iter().map(|(survey, _)| survey));
        assert_eq!(told, [survey(1), survey(2)]);
        assert!(!cuts.has_before(Step::Cut));
    }

    #[test]
    fn birds_of_a_collage_get_their_joints_later() {
        // Those that are stored come with the cutout.
        let mut cuts = wanted(vec![cut(0, "photo.jpg", true)]);
        let (_, own) = cuts.next().unwrap();
        assert!(cuts.know(&own, Some(joints())).is_none());
        let Some((0, Told::Cutout(Ok(whole)))) = cuts.put(&own, cutout(false)) else {
            panic!("there is no cutout");
        };
        let known = whole.about.joints.unwrap();
        assert!(cuts.next().is_none());

        // For the others, the model is only asked once all birds are cut out. Another bird has none.
        let without_joints = |number| Cut {
            has_cutout: true,
            ..cut(number, "photo.jpg", true)
        };
        let mut cuts = wanted([0, 1].map(without_joints).into());
        for _ in 0..2 {
            let (step, cut) = cuts.next().unwrap();
            assert_eq!(step, Step::Look);
            assert!(cuts.know(&cut, None).is_none());
        }
        let birds = cuts.group("photo.jpg".as_ref());
        let told = cuts.join(&birds, &[joints(), None]);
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
        let mut cuts = wanted(vec![without_joints(0)]);
        let (_, own) = cuts.next().unwrap();
        let told = cuts.know(&own, Some(None));
        assert!(matches!(told, Some((0, Told::Joints(None)))) && cuts.next().is_none());
    }

    #[test]
    fn what_is_stored_appears_while_a_model_is_opened() {
        let mut cuts = wanted(vec![cut(PHOTO, "one.jpg", true)]);
        put(&mut cuts, Step::Look, PHOTO, false);
        assert!(!cuts.has_before(Step::Joints));
        // Somebody goes to another photo, whose cutout and joints are stored.
        cuts.replace(only(vec![cut(PHOTO + 1, "two.jpg", true)]));
        assert!(cuts.has_before(Step::Joints));
        let (_, two) = cuts.next().unwrap();
        cuts.know(&two, Some(joints()));
        let told = cuts.put(&two, cutout(false)).map(|(_, told)| told);
        assert_eq!(traced(told), Some(Some(true)));
        assert!(cuts.next().is_none());
    }

    #[test]
    fn bones_can_be_asked_for_while_the_bird_is_cut_out() {
        for stored in [None, Some(joints())] {
            let mut cuts = wanted(vec![cut(PHOTO, "photo.jpg", false)]);
            put(&mut cuts, Step::Look, PHOTO, true);
            let (_, running) = cuts.next().unwrap();
            cuts.replace(only(vec![cut(PHOTO, "photo.jpg", true)]));
            let told = cuts.put(&running, cutout(false)).map(|(_, told)| told);
            assert_eq!(traced(told), Some(None));
            // No model is needed if its joints are stored.
            let (step, cut) = cuts.next().unwrap();
            assert_eq!(step, Step::Look);
            cuts.know(&cut, stored);
            let own = cuts.cutout(&cut).unwrap();
            let told = cuts.put(&cut, Ok(own)).map(|(_, told)| told);
            assert_eq!(traced(told), Some(stored.map(|_| true)));
            let next = cuts.next().map(|(step, _)| step);
            assert_eq!(next, stored.is_none().then_some(Step::Joints));
        }
    }

    /// Somebody goes to another photo and back while the model looks for the joints.
    #[test]
    fn a_bird_that_is_wanted_again_meanwhile_is_not_forgotten() {
        let photo = vec![cut(PHOTO, "one.jpg", true)];
        let mut cuts = wanted(photo.clone());
        put(&mut cuts, Step::Look, PHOTO, false);
        let birds = cuts.group("one.jpg".as_ref());
        cuts.replace(only(vec![cut(PHOTO + 1, "two.jpg", true)]));
        cuts.replace(only(photo));
        // Its outline was dropped, so the joints alone are no answer.
        assert!(cuts.join(&birds, &[joints()]).is_empty());
        let (_, own) = cuts.next().expect("it is still wanted");
        cuts.know(&own, Some(joints()));
        let told = cuts.put(&own, cutout(false)).map(|(_, told)| told);
        assert_eq!(traced(told), Some(Some(true)));
        assert!(cuts.next().is_none());
    }

    #[test]
    fn a_flock_lets_others_go_first() {
        let flock = (0..20).map(|k| cut(PHOTO + k, "flock.jpg", true));
        let mut cuts = wanted(flock.collect());
        for k in 0..20 {
            put(&mut cuts, Step::Look, PHOTO + k, false);
        }
        let mut sizes = Vec::new();
        while let Some((Step::Joints, cut)) = cuts.next() {
            let birds = cuts.group(&cut.path);
            sizes.push(birds.len());
            let found = vec![joints(); birds.len()];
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
        let mut cuts = wanted(page.clone());
        for (k, left) in [(0, 2), (1, 2)] {
            let Some(Told::Traced(traced)) = put(&mut cuts, Step::Look, PHOTO + k, false) else {
                panic!("there is no outline");
            };
            outline::note(&mut page, PHOTO + k, &traced);
            assert_eq!(page.len(), left);
        }
        let birds = cuts.group("photo.jpg".as_ref());
        let told = cuts.join(&birds, &[joints(), None]);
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

    /// Nothing is remembered about that, so each of them can be asked for again.
    #[test]
    fn if_a_model_does_not_work_each_bird_that_needs_it_hears_why() {
        let without_joints = Cut {
            has_cutout: true,
            ..cut(1, "photo.jpg", true)
        };
        let all = || {
            vec![
                cut(0, "photo.jpg", false),
                without_joints.clone(),
                cut(PHOTO, "photo.jpg", true),
            ]
        };
        let mut cuts = wanted(all());
        for _ in 0..2 {
            cuts.know(&without_joints, None);
            put(&mut cuts, Step::Look, 0, true);
            put(&mut cuts, Step::Look, PHOTO, true);
            let birds = cuts.at(Step::Cut);
            let told = cuts.fail(&birds, "no memory");
            let problem = NoCutout::Model("no memory".into());
            let [(0, Told::Cutout(Err(own))), (PHOTO, Told::Traced(Err(other)))] = &told[..] else {
                panic!("{told:?}");
            };
            assert_eq!((own, other.as_str()), (&problem, "no memory"));
            // The other model may work.
            let birds = cuts.at(Step::Joints);
            let told = cuts.fail(&birds, "no memory");
            assert!(matches!(told[..], [(1, Told::Joints(None))]), "{told:?}");
            assert!(cuts.next().is_none());
            cuts.replace(only(all()));
        }
        // A bird without a cutout of its own is not the model's fault.
        let (_, bird) = cuts.next().unwrap();
        let told = cuts.put(&bird, Err(anyhow!("the photo is gone")));
        assert!(matches!(
            told,
            Some((0, Told::Cutout(Err(NoCutout::Bird(_)))))
        ));
    }
}
