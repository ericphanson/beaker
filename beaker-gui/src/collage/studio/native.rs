//! The studio on a thread.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread;

use beaker::collage::pattern::kaleidoscope::{Head, Layer};
use beaker::collage::{Decoration, Scenery, Typeface};
use image::RgbImage;

use super::{Order, Studio, Told};
use crate::collage::cutouts::Cutout;
use crate::collage::{Closeness, Detail};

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
    orders: Sender<Message>,
    answers: Receiver<Told>,
    is_open: Arc<AtomicBool>,
    #[cfg(test)]
    by_hand: Option<by_hand::Studio>,
}

impl Drop for Desk {
    fn drop(&mut self) {
        self.is_open.store(false, Ordering::Relaxed);
    }
}

impl Desk {
    pub fn open(ctx: &egui::Context) -> Self {
        #[cfg(test)]
        if let Some(by_hand) = by_hand::open() {
            return Self {
                orders: channel().0,
                answers: channel().1,
                is_open: Arc::default(),
                by_hand: Some(by_hand),
            };
        }
        let (orders, inbox) = channel();
        let (outbox, answers) = channel();
        let is_open = Arc::new(AtomicBool::new(true));
        let (ctx, is_wanted) = (ctx.clone(), is_open.clone());
        thread::spawn(move || work(&inbox, &outbox, &ctx, &is_wanted));
        Self {
            orders,
            answers,
            is_open,
            #[cfg(test)]
            by_hand: None,
        }
    }

    fn send(&self, message: Message) {
        #[cfg(test)]
        if let Some(by_hand) = &self.by_hand {
            return by_hand.hear(message);
        }
        let _ = self.orders.send(message);
    }

    /// One that a browser has stopped.
    #[cfg(test)]
    pub fn broken() -> Self {
        let (outbox, answers) = channel();
        let _ = outbox.send((super::Answer::Broken, None));
        Self {
            orders: channel().0,
            answers,
            is_open: Arc::default(),
            by_hand: None,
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

    /// A studio on a thread has all fonts.
    pub fn install(&self, _: Typeface, _: &[u8]) {}

    pub fn order(&self, order: Order) {
        self.send(Message::Order(order));
    }

    pub fn answer(&self) -> Option<Told> {
        #[cfg(test)]
        if let Some(by_hand) = &self.by_hand {
            return by_hand.answer();
        }
        self.answers.try_recv().ok()
    }
}

fn work(
    inbox: &Receiver<Message>,
    outbox: &Sender<Told>,
    ctx: &egui::Context,
    is_open: &AtomicBool,
) {
    let mut studio = Studio::default();
    let mut is_idle = true;
    loop {
        let mut message = if is_idle {
            inbox.recv().ok()
        } else {
            inbox.try_recv().ok()
        };
        if is_idle && message.is_none() {
            return;
        }
        while let Some(new) = message {
            take(&mut studio, new);
            message = inbox.try_recv().ok();
        }
        if !is_open.load(Ordering::Relaxed) {
            return;
        }
        let told = studio.step(&|| is_open.load(Ordering::Relaxed));
        is_idle = told.is_none();
        for told in told.into_iter().flatten() {
            if outbox.send(told).is_err() {
                return;
            }
            ctx.request_repaint();
        }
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

/// A studio that does its work when a test wants it, and as slowly or quickly as that wants, instead of a thread.
#[cfg(test)]
pub mod by_hand {
    use std::cell::{Cell, RefCell};
    use std::collections::VecDeque;

    use super::{take, Message, Told};

    thread_local! {
        /// The next random number, if studios are opened by hand.
        pub static SEED: Cell<Option<u64>> = const { Cell::new(None) };
        /// Whether studios finish everything as soon as the page asks for it, so that a picture is there in the next frame.
        pub static IS_QUICK: Cell<bool> = const { Cell::new(false) };
        /// How many orders and answers are on their way, and how many pieces of work are left at least.
        pub static LEFT: Cell<usize> = const { Cell::new(0) };
    }

    /// A number below `most`.
    pub fn random(most: usize) -> usize {
        let mut seed = SEED.get().expect("a test has set it");
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        SEED.set(Some(seed));
        (seed >> 11) as usize % most
    }

    #[derive(Default)]
    pub struct Studio(RefCell<Inner>);

    #[derive(Default)]
    struct Inner {
        studio: super::Studio,
        inbox: VecDeque<Message>,
        outbox: VecDeque<Told>,
        is_idle: bool,
    }

    pub fn open() -> Option<Studio> {
        (IS_QUICK.get() || SEED.get().is_some()).then(Studio::default)
    }

    impl Studio {
        pub(super) fn hear(&self, message: Message) {
            let mut inner = self.0.borrow_mut();
            inner.inbox.push_back(message);
            inner.is_idle = false;
        }

        /// The page asks until there is no answer. Each time, a few orders arrive, a few pieces of work are done, and an answer may
        /// still be on its way.
        pub fn answer(&self) -> Option<Told> {
            let Inner {
                studio,
                inbox,
                outbox,
                is_idle,
            } = &mut *self.0.borrow_mut();
            if IS_QUICK.get() {
                inbox.drain(..).for_each(|message| take(studio, message));
                while let Some(told) = studio.step(&|| true) {
                    outbox.extend(told);
                }
                return outbox.pop_front();
            }
            for _ in 0..random(4) {
                if let Some(message) = inbox.pop_front() {
                    take(studio, message);
                }
                let told = studio.step(&|| true);
                *is_idle = told.is_none() && inbox.is_empty();
                outbox.extend(told.into_iter().flatten());
            }
            if !outbox.is_empty() || !*is_idle {
                LEFT.set(LEFT.get() + 1);
            }
            (random(5) > 0).then(|| outbox.pop_front()).flatten()
        }
    }
}
