use std::path::Path;

use anyhow::Result;
use beaker::commands::detect::judge;
use beaker::detector::{Class, Detector, Options};
use beaker::models::{self, Choice, Role};
use beaker::session::{self, Model};
use beaker::{overlay, photo};
use egui::ColorImage;

/// Longest side of the picture on screen.
const PICTURE_SIDE: u32 = 2048;

pub struct DetectionView {
    /// The photo with boxes drawn on it.
    picture: ColorImage,
    detections: Vec<Detection>,
    texture: Option<egui::TextureHandle>,
    selected_detection: Option<usize>,
}

/// A bird, or one of its parts.
#[derive(Clone)]
pub struct Detection {
    pub class_name: String,
    pub confidence: f32,
    /// How sharp it is. Only for the part by which the bird is judged.
    pub sharpness: Option<String>,
}

impl DetectionView {
    pub fn new(image_path: &str) -> Result<Self> {
        let photo = photo::read(Path::new(image_path))?;
        let model = models::locate(Role::Detect, &Choice::default())?;
        let model = Model::open(&model, session::Options::default())?;
        let birds = Detector::new(model)?.find(&photo.pixels, Options::default())?;

        let mut detections = Vec::new();
        for bird in &birds {
            let judged = judge(bird, &photo);
            for class in Class::ALL {
                detections.extend(bird.parts(class).iter().map(|part| {
                    Detection {
                        class_name: class.name().to_string(),
                        confidence: part.confidence,
                        sharpness: judged
                            .filter(|judged| judged.part == class)
                            .map(|judged| judged.to_string()),
                    }
                }));
            }
        }
        let labels: Vec<String> = birds
            .iter()
            .map(|bird| format!("{:.2}", bird.body.confidence))
            .collect();
        let picture = overlay::draw(&photo.pixels, &birds, &labels, PICTURE_SIDE);
        let size = [picture.width() as usize, picture.height() as usize];
        Ok(Self {
            picture: ColorImage::from_rgb(size, picture.as_raw()),
            detections,
            texture: None,
            selected_detection: None,
        })
    }

    pub fn detections(&self) -> &[Detection] {
        &self.detections
    }

    pub fn show(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        egui::SidePanel::right("detections_panel")
            .default_width(crate::style::DETECTION_PANEL_WIDTH)
            .show_inside(ui, |ui| {
                self.show_detections_list(ui);
            });

        egui::CentralPanel::default().show_inside(ui, |ui| {
            self.show_image_with_bboxes(ui, ctx);
        });
    }

    fn show_detections_list(&mut self, ui: &mut egui::Ui) {
        // RUNTIME ASSERT: If we have a selected detection, it must be in bounds
        if let Some(selected) = self.selected_detection {
            assert!(
                selected < self.detections.len(),
                "DetectionView invariant violated: selected_detection {} >= detection count {}",
                selected,
                self.detections.len()
            );
        }

        ui.heading("Detections");

        ui.label(format!("Found {} objects", self.detections.len()));
        ui.separator();

        for (idx, det) in self.detections.iter().enumerate() {
            let is_selected = self.selected_detection == Some(idx);

            // RUNTIME ASSERT: Confidence must be valid
            assert!(
                det.confidence >= 0.0 && det.confidence <= 1.0,
                "Detection confidence out of range: {}",
                det.confidence
            );

            // Styled card for each detection
            egui::Frame::none()
                .fill(if is_selected {
                    egui::Color32::from_rgb(230, 240, 255)
                } else {
                    egui::Color32::WHITE
                })
                .rounding(6.0)
                .inner_margin(12.0)
                .stroke(egui::Stroke::new(1.0_f32, egui::Color32::from_gray(200)))
                .show(ui, |ui| {
                    if ui.selectable_label(false, &det.class_name).clicked() {
                        self.selected_detection = Some(idx);
                    }
                    ui.label(format!("Confidence: {:.2}", det.confidence));
                    if let Some(sharpness) = &det.sharpness {
                        ui.label(sharpness);
                    }
                });

            ui.add_space(8.0);
        }
    }

    fn show_image_with_bboxes(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let texture = self.texture.get_or_insert_with(|| {
            ctx.load_texture("detection_view", self.picture.clone(), Default::default())
        });
        // Scale image to fit panel
        let available_size = ui.available_size();
        let image_aspect = texture.size()[0] as f32 / texture.size()[1] as f32;
        let size = if image_aspect > available_size.x / available_size.y {
            egui::vec2(available_size.x, available_size.x / image_aspect)
        } else {
            egui::vec2(available_size.y * image_aspect, available_size.y)
        };
        let texture = texture.id();
        ui.centered_and_justified(|ui| {
            ui.image((texture, size));
        });
    }
}
