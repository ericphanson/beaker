//! The studio as work of its own.

use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{channel, Receiver, Sender};

use beaker::collage::pattern::kaleidoscope::{Head, Layer};
use beaker::collage::{Decoration, Scenery, Typeface};
use image::RgbImage;

use super::{Order, Studio, Told};
use crate::collage::cutouts::Cutout;
use crate::collage::{Closeness, Detail};
use crate::work::hands::{Next, Work};
use crate::work::{Handle, Post, Stop};

enum Message {
    Bird(u32, Box<Cutout>),
    Photo(u32, Head, Closeness, Detail),
    Scenery(Scenery, Vec<u8>),
    Decoration(u32, Decoration, Vec<u8>),
    Plant(Option<Decoration>, Vec<u8>),
    /// Whether it is behind a scene, and not behind a collage.
    Background(u32, RgbImage, bool),
    Order(Order),
}

/// Where orders are given and pictures are picked up. The work ends when this is dropped.
pub struct Desk {
    work: Handle,
    orders: Sender<Message>,
    answers: Receiver<Told>,
}

impl Desk {
    pub fn open(post: &Post, name: &'static str) -> Self {
        let (orders, inbox) = channel();
        let (outbox, answers) = channel();
        let work = Handle::of(post, name, |stop| {
            Box::new(Desktop {
                studio: Studio {
                    is_small: !post.hands.need_pixels(),
                    ..Studio::default()
                },
                inbox,
                told: VecDeque::new(),
                outbox,
                ctx: post.ctx.clone(),
                stop,
            })
        });
        Self {
            work,
            orders,
            answers,
        }
    }

    fn send(&self, message: Message) {
        let _ = self.orders.send(message);
        self.work.wake();
    }

    /// One that a browser has stopped.
    #[cfg(test)]
    pub fn broken() -> Self {
        let (outbox, answers) = channel();
        let _ = outbox.send((super::Answer::Broken, None));
        Self {
            work: Handle::of_nobody(Stop::default()),
            orders: channel().0,
            answers,
        }
    }

    pub fn add(&self, number: u32, cutout: &Cutout) {
        self.send(Message::Bird(number, cutout.clone().into()));
    }

    /// Pixels of the photo of a bird, from which pieces are cut.
    pub fn show(&self, bird: u32, head: Head, closeness: Closeness, detail: &Detail) {
        let message = Message::Photo(bird, head, closeness, detail.clone());
        self.send(message);
    }

    /// The file of a picture that is behind the birds.
    pub fn hang(&self, scenery: Scenery, file: &[u8]) {
        let message = Message::Scenery(scenery, file.to_vec());
        self.send(message);
    }

    /// The file of a decoration that has this number.
    pub fn lend(&self, number: u32, decoration: Decoration, file: &[u8]) {
        let message = Message::Decoration(number, decoration, file.to_vec());
        self.send(message);
    }

    /// The file of a plant on which birds sit, or that with small versions of all decorations.
    pub fn plant(&self, plant: Option<Decoration>, file: &[u8]) {
        self.send(Message::Plant(plant, file.to_vec()));
    }

    /// The pixels of a person's own photo, which is behind a scene or behind a collage.
    pub fn put_behind(&self, photo: u32, pixels: RgbImage, is_scene: bool) {
        let message = Message::Background(photo, pixels, is_scene);
        self.send(message);
    }

    /// A studio outside a browser has all fonts.
    pub fn install(&self, _: Typeface, _: &[u8]) {}

    pub fn order(&self, order: Order) {
        self.send(Message::Order(order));
    }

    pub fn answer(&self) -> Option<Told> {
        self.answers.try_recv().ok()
    }
}

struct Desktop {
    studio: Studio,
    inbox: Receiver<Message>,
    /// What is done but not sent yet.
    told: VecDeque<Told>,
    outbox: Sender<Told>,
    ctx: egui::Context,
    stop: Stop,
}

impl Work for Desktop {
    fn step(&mut self) -> Next {
        let is_wanted = || !self.stop.load(Ordering::Relaxed);
        if !is_wanted() {
            return Next::Done;
        }
        // That is a step of its own, because the page can order something else before it gets the answer.
        if let Some(told) = self.told.pop_front() {
            let is_heard = self.outbox.send(told).is_ok();
            self.ctx.request_repaint();
            return if is_heard { Next::Again } else { Next::Done };
        }
        for message in self.inbox.try_iter() {
            take(&mut self.studio, message);
        }
        match self.studio.step(&is_wanted) {
            Some(told) => self.told.extend(told),
            None => return Next::Rest(None),
        }
        Next::Again
    }
}

fn take(studio: &mut Studio, message: Message) {
    match message {
        Message::Bird(number, cutout) => {
            if let Some(bird) = cutout.bird() {
                studio.add(number, bird);
            }
        }
        Message::Photo(bird, head, closeness, Detail { pixels, area }) => {
            studio.see(bird, head, closeness, Layer::new(pixels, area));
        }
        Message::Scenery(scenery, file) => studio.hang(scenery, file),
        Message::Decoration(number, decoration, file) => {
            studio.lend(number, decoration, &file);
        }
        Message::Plant(plant, file) => studio.plant(plant, &file),
        Message::Background(photo, pixels, is_scene) => {
            studio.put_behind(photo, pixels, is_scene);
        }
        Message::Order(order) => studio.take(order),
    }
}
