//! `beaker detect`

use std::process::ExitCode;

use anyhow::{Context, Result};
use image::imageops::crop_imm;
use serde::Serialize;

use super::{name_of, open, Job, Saver};
use crate::cli::{Detect, General, Parts};
use crate::detector::{Bird, Class, Detector, Found};
use crate::geometry::BBox;
use crate::models::Role;
use crate::outputs::save_rgb;
use crate::overlay;
use crate::photo::Photo;
use crate::report::{count, Findings};
use crate::sharpness::{measure, Sharpness, Verdict};

/// Longest side of the picture that `--boxes` saves.
const OVERLAY_SIDE: u32 = 2048;
/// Width and height of what is measured of a head, in those of its box. In the box's corners there is
/// often a sharp background behind a blurred head.
const MIDDLE: f32 = 0.6;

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
        if self.verdict != Verdict::NoHead {
            write!(f, "{} ", self.part.name())?;
        }
        write!(f, "{} (blur {:.0}", self.verdict, self.sharpness.blur)?;
        if let Some(detail) = self.sharpness.detail {
            // Rounded down, so that what is under a limit also looks so.
            write!(f, ", detail {}", detail.floor())?;
        }
        f.write_str(")")
    }
}

/// Measures the head, or all of a bird without one, which gets no verdict.
pub fn judge(bird: &Bird, photo: &Photo) -> Option<Judged> {
    let (width, height) = photo.pixels.dimensions();
    let measured = |bbox: BBox| measure(&photo.pixels, Some(bbox.pixels(width, height)?));
    Some(match bird.head {
        Some(Found { bbox, .. }) => {
            let sharpness = measured(bbox.scaled(MIDDLE))?.in_head(bbox.area().sqrt());
            Judged {
                part: Class::Head,
                verdict: sharpness.verdict(),
                sharpness,
            }
        }
        None => Judged {
            part: Class::Bird,
            verdict: Verdict::NoHead,
            sharpness: measured(bird.body.bbox)?,
        },
    })
}

pub fn run(args: &Detect, general: &General) -> Result<ExitCode> {
    let mut job = Job::new("detect", &args.photos, general)?;
    job.saves |= args.boxes || !args.crop.is_empty();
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
        let sharpest = judged.min_by(|a, b| {
            let by_blur = a.sharpness.blur.total_cmp(&b.sharpness.blur);
            a.verdict.cmp(&b.verdict).then(by_blur)
        });
        if let Some(best) = sharpest {
            let whose = if self.birds.len() > 1 && best.verdict != Verdict::NoHead {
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
    use image::{imageops::blur, Rgb, RgbImage};

    fn found(x1: f32, y1: f32, x2: f32, y2: f32) -> Found {
        Found {
            bbox: BBox::new(x1, y1, x2, y2),
            confidence: 0.9,
            angle_degrees: None,
        }
    }

    /// A chequered bird with a head of `head` px. `middle` is the blur in the middle of a head of 200 px,
    /// and `rest` that everywhere else.
    fn judged(rest: f32, middle: f32, head: Option<f32>) -> Judged {
        let chequered = RgbImage::from_fn(400, 400, |x, y| {
            Rgb([if (x / 20 + y / 20) % 2 == 0 { 70 } else { 180 }; 3])
        });
        let mut pixels = blur(&chequered, rest);
        let inside = blur(&chequered, middle);
        for (x, y, pixel) in pixels.enumerate_pixels_mut() {
            // Including the 10 px beyond the region that the filters read
            if (130..270).contains(&x) && (130..270).contains(&y) {
                *pixel = *inside.get_pixel(x, y);
            }
        }
        let photo = Photo {
            path: "a.jpg".into(),
            pixels,
            alpha: None,
            icc_profile: None,
            exif: None,
            taken: None,
            place: None,
            focal_mm: None,
            seconds: 0.0,
        };
        let bird = Bird {
            body: found(20.0, 20.0, 380.0, 380.0),
            head: head.map(|side| {
                let (start, end) = (200.0 - side / 2.0, 200.0 + side / 2.0);
                found(start, start, end, end)
            }),
            eyes: vec![],
            beak: None,
        };
        judge(&bird, &photo).unwrap()
    }

    /// The line about birds with these confidences, and verdicts with their blur.
    fn line(birds: &[(f32, Option<(Verdict, f32)>)]) -> String {
        let seen = |&(confidence, judged): &(f32, Option<(Verdict, f32)>)| Seen {
            bird: Bird {
                body: Found {
                    confidence,
                    ..found(0.0, 0.0, 9.0, 9.0)
                },
                head: None,
                eyes: vec![],
                beak: None,
            },
            sharpness: judged.map(|(verdict, blur)| Judged {
                part: Class::Head,
                verdict,
                sharpness: Sharpness {
                    blur,
                    resolved: 9.0,
                    pixels: 9,
                    detail: None,
                },
            }),
            crops: vec![],
        };
        Birds {
            birds: birds.iter().map(seen).collect(),
            boxes_image: None,
        }
        .line()
    }

    #[test]
    fn doubtful_birds_are_counted() {
        assert_eq!(line(&[(0.9, None)]), "1 bird");
        assert_eq!(line(&[(0.6, None)]), "1 bird (doubtful)");
        assert_eq!(line(&[(0.9, None), (0.7, None)]), "2 birds");
        assert_eq!(line(&[(0.9, None), (0.6, None)]), "2 birds (1 doubtful)");
    }

    #[test]
    fn the_line_names_the_sharpest_head_that_could_be_judged() {
        let [soft, softer] = [48.0, 50.0].map(|blur| (0.9, Some((Verdict::Soft, blur))));
        let tiny = (0.9, Some((Verdict::TooSmall, 25.0)));
        let headless = (0.9, Some((Verdict::NoHead, 5.0)));
        assert_eq!(
            line(&[tiny, softer, soft, headless]),
            "4 birds, sharpest head soft (blur 48)"
        );
        assert_eq!(
            line(&[headless, tiny]),
            "2 birds, sharpest head too small to judge (blur 25)"
        );
    }

    #[test]
    fn a_sharp_background_does_not_make_a_blurred_head_sharp() {
        let head = judged(0.3, 5.0, Some(200.0));
        assert_eq!(head.verdict, Verdict::Blurred, "{head:?}");
        assert_eq!(head.sharpness.pixels, 120);
        assert_eq!(judged(5.0, 0.3, Some(200.0)).verdict, Verdict::Sharp);
    }

    #[test]
    fn a_large_head_may_have_wider_edges() {
        let heads = [150.0, 200.0, 360.0].map(|side| judged(1.1, 1.1, Some(side)));
        let [small, usual, large] = heads.map(|head| head.sharpness);
        for other in [small, large] {
            let ratio = other.edge() / usual.edge();
            assert!((ratio - 1.0).abs() < 0.05, "{usual:?} {other:?}");
        }
        assert!((small.blur - usual.blur).abs() < 3.0);
        assert!(large.blur < small.blur - 3.0);
        let times = large.detail.unwrap() / usual.detail.unwrap();
        assert!((times - 1.8).abs() < 0.1, "{usual:?} {large:?}");
        let words = heads.map(|head| head.verdict);
        assert_eq!(words, [Verdict::Soft, Verdict::Soft, Verdict::Sharp]);
    }

    #[test]
    fn a_bird_without_a_head_is_measured_but_not_judged() {
        let bird = judged(0.3, 0.3, None);
        assert_eq!((bird.part, bird.verdict), (Class::Bird, Verdict::NoHead));
        assert!(bird.sharpness.blur < 40.0, "{bird:?}");
        assert!(bird.sharpness.detail.is_none());
        let line = |judged: Judged| judged.to_string();
        assert!(
            line(bird).starts_with("no head to judge (blur ") && !line(bird).contains("detail")
        );
        let head = line(judged(0.3, 0.3, Some(200.0)));
        assert!(head.starts_with("head sharp (blur ") && head.contains(", detail "));
    }
}
