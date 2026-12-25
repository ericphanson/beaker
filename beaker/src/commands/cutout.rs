//! `beaker cutout`

use std::process::ExitCode;

use anyhow::Result;
use image::imageops::crop_imm;
use image::GrayImage;
use serde::Serialize;

use super::{name_of, open, Job, Saver};
use crate::cli::{Cutout, General, ModelArgs};
use crate::cutout::{cut, on_background, Cutter, Mask};
use crate::detector::Detector;
use crate::geometry::{BBox, PixelRect};
use crate::mask_encoding::{encode_mask_to_entry, MaskEntry};
use crate::models::Role;
use crate::outputs::{save_gray, save_rgb, save_rgba};
use crate::photo::Photo;
use crate::report::{count, Findings};

/// Below this the model saw nothing that stands out.
const LEAST_PEAK: f32 = 0.5;
/// Margin kept by `--trim`, as a share of the longer side.
const TRIM_MARGIN: f32 = 0.05;

#[derive(Debug, Default, Serialize)]
pub struct Cut {
    /// Birds found; the cutout shows all of them. None with `--any-subject`.
    #[serde(skip_serializing_if = "Option::is_none")]
    birds: Option<usize>,
    /// How sure the model was of its surest pixel.
    #[serde(skip_serializing_if = "Option::is_none")]
    peak: Option<f32>,
    /// The subject's share of the photo.
    share: f64,
    /// The subject's place in the photo.
    #[serde(skip_serializing_if = "Option::is_none")]
    bounds: Option<PixelRect>,
    /// None if there was nothing to cut out.
    #[serde(skip_serializing_if = "Option::is_none")]
    cutout: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mask: Option<String>,
    /// The mask itself, so that the TOML file can stand on its own.
    #[serde(skip_serializing_if = "Option::is_none")]
    encoded_mask: Option<MaskEntry>,
}

pub fn run(args: &Cutout, general: &General) -> Result<ExitCode> {
    let job = Job::new("cutout", &args.photos, general);
    let mut cutter = Cutter::new(open(Role::Cutout, &args.model, general)?)?;
    let mut models = vec![cutter.model.run.clone()];
    let mut detector = if args.any_subject {
        None
    } else {
        let detector = Detector::new(open(Role::Detect, &ModelArgs::default(), general)?)?;
        models.push(detector.model.run.clone());
        Some(detector)
    };
    let options = args.search.options(0);
    job.run(
        models,
        |photo| {
            let regions = match &mut detector {
                Some(detector) => {
                    let (width, height) = photo.pixels.dimensions();
                    let birds = detector.find(&photo.pixels, options)?;
                    let rects = birds
                        .iter()
                        .filter_map(|b| b.body.bbox.pixels(width, height));
                    Some(rects.collect::<Vec<_>>())
                }
                None => None,
            };
            let birds = regions.as_ref().map(Vec::len);
            if birds == Some(0) {
                return Ok((None, birds));
            }
            let mask = cutter.mask(&photo.pixels, regions.as_deref().unwrap_or_default())?;
            Ok((Some(mask), birds))
        },
        |saver, photo, (mask, birds)| match mask {
            Some(mask) if mask.peak >= LEAST_PEAK => save(args, saver, photo, mask, birds),
            mask => Ok(Cut {
                birds,
                peak: mask.map(|mask| mask.peak),
                ..Cut::default()
            }),
        },
    )
}

fn save(
    args: &Cutout,
    saver: &Saver,
    photo: &Photo,
    mut mask: Mask,
    birds: Option<usize>,
) -> Result<Cut> {
    if let Some(alpha) = &photo.alpha {
        for (m, a) in mask.alpha.iter_mut().zip(alpha.iter()) {
            *m = (u16::from(*m) * u16::from(*a) / 255) as u8;
        }
    }
    let bounds = mask.bounds();
    let mut cutout = cut(&photo.pixels, &mask.alpha);
    let mut shown = mask.alpha.clone();
    if let (true, Some(rect)) = (args.trim, bounds) {
        let rect = with_margin(rect, &mask.alpha);
        cutout = crop_imm(&cutout, rect.x, rect.y, rect.width, rect.height).to_image();
        shown = crop_imm(&shown, rect.x, rect.y, rect.width, rect.height).to_image();
    }
    let icc = photo.icc_profile.as_deref();
    let path = match args.background {
        Some(color) => {
            let path = saver.path("_cutout", "jpg");
            save_rgb(&path, &on_background(&cutout, color), icc)?;
            path
        }
        None => {
            let path = saver.path("_cutout", "png");
            save_rgba(&path, &cutout, icc)?;
            path
        }
    };
    let mask_path = args.mask.then(|| saver.path("_mask", "png"));
    if let Some(path) = &mask_path {
        save_gray(path, &shown)?;
    }
    let binary: Vec<u8> = mask.alpha.iter().map(|&a| u8::from(a >= 128)).collect();
    let (width, height) = mask.alpha.dimensions();
    let encoded_mask = args
        .photos
        .metadata
        .then(|| encode_mask_to_entry(&binary, width, height, 0))
        .transpose()
        .map_err(anyhow::Error::msg)?;
    Ok(Cut {
        birds,
        peak: Some(mask.peak),
        share: binary.iter().map(|&b| f64::from(b)).sum::<f64>() / binary.len() as f64,
        bounds,
        cutout: Some(name_of(&path)),
        mask: mask_path.as_deref().map(name_of),
        encoded_mask,
    })
}

fn with_margin(rect: PixelRect, alpha: &GrayImage) -> PixelRect {
    let (x, y) = (rect.x as f32, rect.y as f32);
    BBox::new(x, y, x + rect.width as f32, y + rect.height as f32)
        .padded(TRIM_MARGIN)
        .pixels(alpha.width(), alpha.height())
        .unwrap_or(rect)
}

impl Findings for Cut {
    fn line(&self) -> String {
        match (&self.cutout, self.birds) {
            (Some(name), Some(birds)) => format!("{} cut out, saved {name}", count(birds, "bird")),
            (Some(name), None) => format!("subject cut out, saved {name}"),
            (None, Some(0)) => "no birds; --any-subject cuts out something else".to_string(),
            (None, _) => "nothing stands out from the background".to_string(),
        }
    }
}
