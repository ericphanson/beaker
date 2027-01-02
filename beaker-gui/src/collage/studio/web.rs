//! The studio in a web worker (`web/studio.js`).

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};

use beaker::collage::page::Face;
use beaker::collage::pattern::kaleidoscope::{Head, Layer};
use beaker::collage::{About, Decoration, Rect, Scenery, Typeface};
use image::{RgbImage, RgbaImage};
use js_sys::Uint8Array;
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

use super::{Order, Studio, Told};
use crate::collage::cutouts::Cutout;
use crate::collage::{Closeness, Detail};

#[wasm_bindgen(js_namespace = beaker)]
extern "C" {
    #[wasm_bindgen(js_name = openStudio)]
    fn open_studio(id: u32);
    #[wasm_bindgen(js_name = closeStudio)]
    fn close_studio(id: u32);
    /// On the page: sends a message to a studio.
    #[wasm_bindgen(js_name = askStudio)]
    fn ask(id: u32, text: &str, bytes: Option<Uint8Array>);
    /// In the worker: sends an answer to the page.
    #[wasm_bindgen(js_name = tellPage)]
    fn tell(text: &str, bytes: Option<Uint8Array>);
}

/// Pixels come beside the text.
#[derive(Serialize, Deserialize)]
enum Message {
    /// The last one says whether it is a round piece.
    Bird(u32, Box<About>, [u32; 2], bool),
    Photo(u32, Head, Closeness, Rect, [u32; 2]),
    Scenery(Scenery),
    Decoration(u32, Decoration),
    Plant(Option<Decoration>),
    /// Whether it is behind a scene, and not behind a collage.
    Background(u32, [u32; 2], bool),
    Font(Typeface),
    /// The same for the page with the credits.
    Letters(Face),
    Plate(String),
    Order(Order),
}

struct Inbox {
    ctx: egui::Context,
    answers: VecDeque<Told>,
}

thread_local! {
    static INBOXES: RefCell<HashMap<u32, Inbox>> = RefCell::default();
    static LAST: RefCell<u32> = const { RefCell::new(0) };
    static STUDIO: RefCell<Studio> = RefCell::default();
}

/// Where orders are given and pictures are picked up. The work ends when this is dropped.
pub struct Desk(u32);

impl Drop for Desk {
    fn drop(&mut self) {
        INBOXES.with_borrow_mut(|inboxes| inboxes.remove(&self.0));
        close_studio(self.0);
    }
}

impl Desk {
    pub fn open(post: &crate::work::Post, _: &str) -> Self {
        let ctx = &post.ctx;
        let id = LAST.with_borrow_mut(|last| {
            *last += 1;
            *last
        });
        let inbox = Inbox {
            ctx: ctx.clone(),
            answers: VecDeque::new(),
        };
        INBOXES.with_borrow_mut(|inboxes| inboxes.insert(id, inbox));
        open_studio(id);
        Self(id)
    }

    fn send(&self, message: &Message, bytes: Option<Uint8Array>) {
        let text = serde_json::to_string(message);
        ask(
            self.0,
            &text.expect("messages can be written as JSON"),
            bytes,
        );
    }

    pub fn add(&self, number: u32, cutout: &Cutout) {
        let size = cutout.pixels.dimensions().into();
        let message = Message::Bird(number, cutout.about.clone().into(), size, cutout.is_round);
        self.send(&message, Some(Uint8Array::from(&*cutout.pixels)));
    }

    /// Pixels of the photo of a bird, from which pieces are cut.
    pub fn show(&self, bird: u32, head: Head, closeness: Closeness, detail: &Detail) {
        let size = detail.pixels.dimensions().into();
        let message = Message::Photo(bird, head, closeness, detail.area, size);
        self.send(&message, Some(Uint8Array::from(&*detail.pixels)));
    }

    /// The file of a picture that is behind the birds.
    pub fn hang(&self, scenery: Scenery, file: &[u8]) {
        self.send(&Message::Scenery(scenery), Some(Uint8Array::from(file)));
    }

    /// The file of a decoration that has this number.
    pub fn lend(&self, number: u32, decoration: Decoration, file: &[u8]) {
        let message = Message::Decoration(number, decoration);
        self.send(&message, Some(Uint8Array::from(file)));
    }

    /// The file of a plant on which birds sit, or that with small versions of all decorations.
    pub fn plant(&self, plant: Option<Decoration>, file: &[u8]) {
        self.send(&Message::Plant(plant), Some(Uint8Array::from(file)));
    }

    /// The pixels of a person's own photo, which is behind a scene or behind a collage.
    pub fn put_behind(&self, photo: u32, pixels: RgbImage, is_scene: bool) {
        let message = Message::Background(photo, pixels.dimensions().into(), is_scene);
        self.send(&message, Some(Uint8Array::from(&*pixels)));
    }

    /// The file of a font that somebody has chosen.
    pub fn install(&self, font: Typeface, file: &[u8]) {
        self.send(&Message::Font(font), Some(Uint8Array::from(file)));
    }

    /// The file of a font for the page with the credits.
    pub fn install_letters(&self, face: Face, file: &[u8]) {
        self.send(&Message::Letters(face), Some(Uint8Array::from(file)));
    }

    /// The small picture of a whole plate or painting, for the same page.
    pub fn lay_out(&self, name: &str, file: &[u8]) {
        let message = Message::Plate(name.into());
        self.send(&message, Some(Uint8Array::from(file)));
    }

    pub fn order(&self, order: Order) {
        self.send(&Message::Order(order), None);
    }

    pub fn answer(&self) -> Option<Told> {
        INBOXES.with_borrow_mut(|inboxes| inboxes.get_mut(&self.0)?.answers.pop_front())
    }
}

/// Takes an answer of a worker. Without a text, the worker has failed, for example because there was no memory left.
#[cfg_attr(not(feature = "workers"), wasm_bindgen)]
pub fn hear_studio(id: u32, text: Option<String>, bytes: Option<Uint8Array>) {
    INBOXES.with_borrow_mut(|inboxes| {
        let Some(inbox) = inboxes.get_mut(&id) else {
            return;
        };
        let answer = text.map(|text| serde_json::from_str(&text));
        let answer = match answer {
            Some(Ok(answer)) => answer,
            _ => super::Answer::Broken,
        };
        let bytes = bytes.map(|bytes| bytes.to_vec());
        inbox.answers.push_back((answer, bytes));
        inbox.ctx.request_repaint();
    });
}

/// In the worker: takes a message of the page.
#[cfg_attr(not(feature = "page"), wasm_bindgen)]
pub fn studio_take(text: &str, bytes: Option<Uint8Array>) {
    let message = serde_json::from_str(text).expect("the page writes its messages");
    STUDIO.with_borrow_mut(|studio| match message {
        Message::Bird(number, about, [width, height], is_round) => {
            let pixels = bytes.map(|bytes| bytes.to_vec()).unwrap_or_default();
            let pixels = RgbaImage::from_raw(width, height, pixels);
            let cutout = pixels.map(|pixels| Cutout {
                pixels,
                about: *about,
                is_round,
            });
            if let Some(bird) = cutout.and_then(Cutout::bird) {
                studio.add(number, bird);
            }
        }
        Message::Photo(bird, head, closeness, area, [width, height]) => {
            let pixels = bytes.map(|bytes| bytes.to_vec()).unwrap_or_default();
            if let Some(pixels) = RgbImage::from_raw(width, height, pixels) {
                studio.see(bird, head, closeness, Layer::new(pixels, area));
            }
        }
        Message::Scenery(scenery) => {
            let file = bytes.map(|bytes| bytes.to_vec()).unwrap_or_default();
            studio.hang(scenery, file);
        }
        Message::Decoration(number, decoration) => {
            let file = bytes.map(|bytes| bytes.to_vec()).unwrap_or_default();
            studio.lend(number, decoration, &file);
        }
        Message::Plant(plant) => {
            let file = bytes.map(|bytes| bytes.to_vec()).unwrap_or_default();
            studio.plant(plant, &file);
        }
        Message::Background(photo, [width, height], is_scene) => {
            let pixels = bytes.map(|bytes| bytes.to_vec()).unwrap_or_default();
            if let Some(pixels) = RgbImage::from_raw(width, height, pixels) {
                studio.put_behind(photo, pixels, is_scene);
            }
        }
        Message::Font(font) => font.install(bytes.map(|bytes| bytes.to_vec()).unwrap_or_default()),
        Message::Letters(face) => {
            face.install(bytes.map(|bytes| bytes.to_vec()).unwrap_or_default());
        }
        Message::Plate(name) => {
            let file = bytes.map(|bytes| bytes.to_vec()).unwrap_or_default();
            studio.lay_out(name, file);
        }
        Message::Order(order) => studio.take(order),
    });
}

/// In the worker: does one piece of work. Returns whether there was any.
#[cfg_attr(not(feature = "page"), wasm_bindgen)]
pub fn studio_step() -> bool {
    let told = STUDIO.with_borrow_mut(|studio| studio.step(&|| true));
    let has_worked = told.is_some();
    for (answer, bytes) in told.into_iter().flatten() {
        let text = serde_json::to_string(&answer).expect("answers can be written as JSON");
        tell(&text, bytes.map(|bytes| Uint8Array::from(&bytes[..])));
    }
    has_worked
}
