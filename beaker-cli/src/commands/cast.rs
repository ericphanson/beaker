//! The birds of many photos, cut out for one picture or animation.

use std::ops::Range;

use anyhow::Result;
use beaker::animation::{distinct, key};
use beaker::collage::reason::capitalized;
use beaker::collage::{cut_out, Bird, Reason, Source};
use beaker::cutout::Cutter;
use beaker::joints;
use beaker::models::{Choice, Role};
use beaker::photo::Photo;
use beaker::record::Record;
use beaker::species::{self, Namer};

use super::plan::Named;
use super::{open, Finder, Job};
use crate::cli::{General, ModelArgs, Search};
use crate::progress;

/// Finds the birds in photos, and cuts them out.
pub struct Scissors<'a> {
    finder: Finder<'a>,
    /// Only if they are cut out.
    pub cutter: Option<Cutter>,
    /// Only if their names are needed.
    namer: Option<Namer>,
    /// Only if they move.
    joints: Option<joints::Finder>,
}

impl<'a> Scissors<'a> {
    pub fn new(
        job: &Job<'a>,
        search: &Search,
        general: &'a General,
        cuts: bool,
        names: bool,
    ) -> Result<Self> {
        let finder = Finder::new(job, &ModelArgs::default(), search)?;
        let cutter = cuts.then(|| {
            let model = open(Role::Cutout, &ModelArgs::default(), general)?;
            Cutter::new(model)
        });
        let cutter = cutter.transpose()?;
        let namer = names.then(|| {
            let model = open(Role::Identify, &ModelArgs::default(), general)?;
            Namer::new(model, species::SURE)
        });
        Ok(Self {
            finder,
            cutter,
            namer: namer.transpose()?,
            joints: None,
        })
    }

    /// From now on, also finds the joints of the birds.
    pub fn find_joints(&mut self, general: &General) -> Result<()> {
        self.joints = Some(joints::Finder::open(
            &Choice::from_env(Role::Detect),
            &Choice::from_env(Role::Joints),
            general.threads,
            &progress::watch(),
        )?);
        Ok(())
    }

    /// Adds the birds and their names to the record, if it doesn't have them. Returns the cutouts, and `None` for birds that do
    /// not stand out from the background. They have at most `most` pixels on their longer side.
    pub fn cut(
        &self,
        photo: &Photo,
        record: &mut Record,
        most: Option<u32>,
    ) -> Result<Vec<Option<Bird>>> {
        // The time of the year helps to identify them.
        record.note(photo);
        self.finder.find(photo, record)?;
        if let (Some(namer), Some(birds)) = (&self.namer, &mut record.birds) {
            // The input may have names from `beaker identify`.
            if birds.iter().any(|bird| bird.species.is_none()) {
                record.location_source =
                    Some(namer.name(photo, record.taken, birds, None, false)?);
                record.set_made_by("identify", &namer.model.run, ());
            }
        }
        if let (Some(finder), Some(birds)) = (&self.joints, &mut record.birds) {
            // The input may have them from `beaker detect --joints`.
            if birds.iter().any(|bird| bird.joints.is_none()) {
                let boxes = Vec::from_iter(birds.iter().map(|bird| bird.body.bbox));
                for (bird, joints) in birds.iter_mut().zip(finder.find(photo, &boxes)?) {
                    bird.joints = joints;
                }
                record.set_made_by("joints", &finder.model.run, ());
            }
        }
        let cut = |cutter: &Cutter| cut_out(photo, record.birds(), cutter, most);
        let mut cut = self.cutter.as_ref().map(cut).transpose()?;
        for bird in cut.iter_mut().flatten().flatten() {
            bird.about.habitat = record.habitat.map(|habitat| habitat.name);
            bird.about.habitat_sure = record.habitat.map(|habitat| habitat.confidence);
        }
        Ok(cut.unwrap_or_default())
    }
}

/// All photos with their birds.
#[derive(Default)]
pub struct Cast {
    pub birds: Vec<Bird>,
    pub photos: Vec<Told>,
}

/// A photo whose birds are cut out.
pub struct Told {
    pub record: Record,
    /// Where its birds are in [`Cast::birds`].
    pub birds: Range<usize>,
    /// How many birds do not stand out from the background.
    pub unclear: usize,
}

impl Cast {
    /// What chance decides about a bird in an animation depends on its photo, or on its seed or its name in a plan, and not on
    /// the other birds.
    pub fn keys(&self, named: &Named) -> Vec<u32> {
        let photos = self.photos.iter();
        let keys = photos.flat_map(|told| {
            let name = &told.record.photo;
            (0..told.birds.len()).map(move |bird| key(name, bird))
        });
        let mut keys = Vec::from_iter(keys);
        for (&bird, (name, who)) in named {
            keys[bird] = who.seed.unwrap_or_else(|| key(name, 0));
        }
        distinct(&keys, keys.len())
    }

    pub fn add(&mut self, record: Record, cut: Vec<Option<Bird>>) {
        let (first, all) = (self.birds.len(), cut.len());
        self.birds.extend(cut.into_iter().flatten());
        let birds = first..self.birds.len();
        self.photos.push(Told {
            record,
            unclear: all - birds.len(),
            birds,
        });
    }
}

/// Why a bird isn't there, if it has no cutout.
pub const HIDDEN: &str = "does not stand out from the background";

/// The same as a reason, for example for being `Not in the collage`.
pub fn hidden(so: &str) -> Reason {
    let why = format!("it {HIDDEN} in your photo");
    Reason::new(capitalized(HIDDEN), Source::Photo, so).because(&why)
}
