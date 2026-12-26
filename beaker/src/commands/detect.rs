//! `beaker detect`

use std::process::ExitCode;

use anyhow::{Context, Result};
use image::imageops::crop_imm;
use serde::Serialize;

use super::{name_of, open, Job, Saver};
use crate::cli::{Detect, General, Parts};
use crate::detector::{Bird, Class, Detector, Found};
use crate::models::Role;
use crate::outputs::save_rgb;
use crate::overlay;
use crate::photo::Photo;
use crate::report::{count, Findings};
use crate::sharpness::{measure, Sharpness, Verdict};

/// Longest side of the picture that `--boxes` saves.
const OVERLAY_SIDE: u32 = 2048;

#[derive(Debug, Serialize)]
pub struct Birds {
    birds: Vec<Seen>,
    #[serde(skip_serializing_if = "Option::is_none")]
    boxes_image: Option<String>,
}

/// A bird, how sharp it is, and the crops made of it.
#[derive(Debug, Serialize)]
struct Seen {
    #[serde(flatten)]
    bird: Bird,
    #[serde(skip_serializing_if = "Option::is_none")]
    sharpness: Option<Judged>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    crops: Vec<String>,
}

/// The sharpness of a bird's head, or of all of it when no head was found.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Judged {
    pub part: Class,
    pub verdict: Verdict,
    #[serde(flatten)]
    pub sharpness: Sharpness,
}

impl std::fmt::Display for Judged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let part = self.part.name();
        write!(
            f,
            "{part} {} (blur {:.0})",
            self.verdict, self.sharpness.blur
        )
    }
}

pub fn judge(bird: &Bird, photo: &Photo) -> Option<Judged> {
    let (width, height) = photo.pixels.dimensions();
    let (part, found) = match bird.head {
        Some(head) => (Class::Head, head),
        None => (Class::Bird, bird.body),
    };
    let sharpness = measure(&photo.pixels, Some(found.bbox.pixels(width, height)?), None)?;
    Some(Judged {
        part,
        verdict: sharpness.verdict(),
        sharpness,
    })
}

pub fn run(args: &Detect, general: &General) -> Result<ExitCode> {
    let job = Job::new("detect", &args.photos, general)?;
    let mut detector = Detector::new(open(Role::Detect, &args.model, general)?)?;
    let model = detector.model.run.clone();
    let options = args.search.options(usize::from(!args.crop.is_empty()) * 8);
    job.run(
        vec![model],
        |photo| detector.find(&photo.pixels, options),
        |saver, photo, birds| save(args, saver, photo, birds),
    )
}

fn save(args: &Detect, saver: &Saver, photo: &Photo, birds: Vec<Bird>) -> Result<Birds> {
    let boxes_image = if args.boxes && !birds.is_empty() {
        let labels: Vec<String> = birds
            .iter()
            .map(|bird| match judge(bird, photo) {
                Some(judged) => format!("{:.2} {}", bird.body.confidence, judged.verdict),
                None => format!("{:.2}", bird.body.confidence),
            })
            .collect();
        let path = saver.path("_boxes", "jpg");
        let picture = overlay::draw(&photo.pixels, &birds, &labels, OVERLAY_SIDE);
        save_rgb(&path, &picture, photo)?;
        Some(name_of(&path))
    } else {
        None
    };
    let total = birds.len();
    let digits = total.to_string().len(); // so that the names sort
    let birds = birds
        .into_iter()
        .enumerate()
        .map(|(k, bird)| {
            let number = if total > 1 {
                format!("-{:0digits$}", k + 1)
            } else {
                String::new()
            };
            Ok(Seen {
                sharpness: judge(&bird, photo),
                crops: crops(args, saver, photo, &bird, &number)?,
                bird,
            })
        })
        .collect::<Result<_>>()?;
    Ok(Birds { birds, boxes_image })
}

/// Saves the crops of one bird and returns their names.
fn crops(
    args: &Detect,
    saver: &Saver,
    photo: &Photo,
    bird: &Bird,
    number: &str,
) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for class in Class::ALL {
        if !args.crop.iter().any(|parts: &Parts| parts.includes(class)) {
            continue;
        }
        let parts = bird.parts(class);
        for (k, part) in parts.iter().enumerate() {
            // Both eyes of one bird can be visible.
            let letter = if parts.len() > 1 {
                ["a", "b"][k.min(1)]
            } else {
                ""
            };
            let path = saver.path(&format!("_crop-{}{number}{letter}", class.name()), "jpg");
            save_crop(photo, part, args.padding, &path)
                .with_context(|| format!("cannot save the crop of the {}", class.name()))?;
            names.push(name_of(&path));
        }
    }
    Ok(names)
}

fn save_crop(photo: &Photo, part: &Found, padding: f32, path: &std::path::Path) -> Result<()> {
    let (width, height) = photo.pixels.dimensions();
    let rect = part
        .bbox
        .padded(padding)
        .square_pixels(width, height)
        .context("the box is outside the photo")?;
    let crop = crop_imm(&photo.pixels, rect.x, rect.y, rect.width, rect.height).to_image();
    save_rgb(path, &crop, photo)
}

impl Findings for Birds {
    fn line(&self) -> String {
        if self.birds.is_empty() {
            return "no birds".to_string();
        }
        let mut line = count(self.birds.len(), "bird");
        match self
            .birds
            .iter()
            .filter(|seen| seen.bird.is_doubtful())
            .count()
        {
            0 => (),
            _ if self.birds.len() == 1 => line += " (doubtful)",
            doubtful => line += &format!(" ({doubtful} doubtful)"),
        }
        let judged = self.birds.iter().filter_map(|seen| seen.sharpness);
        if let Some(best) = judged.min_by(|a, b| a.sharpness.blur.total_cmp(&b.sharpness.blur)) {
            let whose = if self.birds.len() > 1 {
                "sharpest "
            } else {
                ""
            };
            line += &format!(", {whose}{best}");
        }
        let crops: usize = self.birds.iter().map(|seen| seen.crops.len()).sum();
        if crops > 0 {
            line += &format!(", saved {}", count(crops, "crop"));
        }
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::BBox;

    #[test]
    fn doubtful_birds_are_counted() {
        let line = |confidences: &[f32]| {
            let seen = |&confidence| Seen {
                bird: Bird {
                    body: Found {
                        bbox: BBox::new(0.0, 0.0, 9.0, 9.0),
                        confidence,
                        angle_degrees: None,
                    },
                    head: None,
                    eyes: vec![],
                    beak: None,
                },
                sharpness: None,
                crops: vec![],
            };
            let birds = confidences.iter().map(seen).collect();
            Birds {
                birds,
                boxes_image: None,
            }
            .line()
        };
        assert_eq!(line(&[0.9]), "1 bird");
        assert_eq!(line(&[0.6]), "1 bird (doubtful)");
        assert_eq!(line(&[0.9, 0.7]), "2 birds");
        assert_eq!(line(&[0.9, 0.6]), "2 birds (1 doubtful)");
    }
}
