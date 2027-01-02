//! The Great Tree in the desktop app and on the website. The simulation owns
//! the feeding trips, habitat, prices and history. Only the camera and what
//! the player is reading belong to this view.
mod cast;
mod controls;
mod files;
mod games;
mod paint;
mod sound;

use std::path::PathBuf;

use beaker_tree::{
    scene::{Gesture, Options, Reading},
    Input, Record, Tool, World, SECOND,
};
use egui::{Pos2, Rect, Ui};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::view::{collages::Collages, Action, Cx};
use cast::Cast;
use paint::{Camera, Plates, View};

pub struct Tree {
    game: Option<Game>,
    playing: bool,
    preview: Option<World>,
    photos: usize,
    other: Option<Game>,
    directory: Option<PathBuf>,
}

impl Tree {
    pub fn new(directory: Option<PathBuf>) -> Self {
        Self {
            game: None,
            playing: false,
            preview: None,
            photos: 0,
            other: None,
            directory,
        }
    }

    pub fn prepare(&mut self, cx: &mut Cx, collages: &mut Collages, empty: bool) {
        let count = cx.collection.photos.len();
        if !self.playing && count != self.photos {
            self.close();
        }
        if self.game.is_some() {
            return;
        }
        self.photos = count;
        let photos = if empty || cx.has_examples {
            Vec::new()
        } else if let Some(photos) = collages.tree_birds(cx) {
            photos
        } else {
            return;
        };
        self.game = Some(Game::open(Cast::new(photos), self.directory.clone()));
    }

    pub fn show(&mut self, ui: &mut Ui, cx: &mut Cx, collages: &mut Collages, empty: bool) {
        self.prepare(cx, collages, empty);
        let Some(game) = self.game.as_mut() else {
            games::preparing(ui, cx, true);
            return;
        };
        self.playing = true;
        self.preview = None;
        let delta = ui.input(|i| i.stable_dt);
        game.tick(delta);
        if game.draw(ui) {
            cx.act(Action::Close);
        }
        if game.switch_birds {
            self.switch();
        }
        let game = self.game.as_mut().unwrap();
        let visible = !ui.input(|i| i.viewport().minimized.unwrap_or(false));
        let running = game.running() && visible;
        game.sound.update(
            &game.world,
            &game.cast.traits,
            running.then_some(delta.min(0.25)),
            game.calls,
            game.music,
        );
        if running {
            ui.ctx().request_repaint();
        }
    }

    pub fn running(&self) -> bool {
        self.game.as_ref().is_some_and(Game::running)
    }

    pub fn back(&mut self) -> bool {
        self.game.as_mut().is_none_or(Game::back)
    }

    pub fn undo(&mut self) {
        if let Some(game) = &mut self.game {
            game.ask_undo();
        }
    }

    pub fn pause(&mut self) {
        if let Some(game) = &mut self.game {
            game.paused = !game.paused;
        }
    }

    fn switch(&mut self) {
        let Some(game) = &mut self.game else {
            return;
        };
        game.switch_birds = false;
        self.preview = None;
        if self.playing {
            game.save();
        }
        game.sound = sound::Sound::default();
        let other = self
            .other
            .get_or_insert_with(|| Game::open(Cast::new(Vec::new()), self.directory.clone()));
        other.has_photos = true;
        other.music = game.music;
        other.calls = game.calls;
        std::mem::swap(game, other);
    }

    pub fn leave_play(&mut self) {
        if std::mem::take(&mut self.playing) {
            if let Some(game) = &mut self.game {
                game.save();
                game.sound = sound::Sound::default();
                game.player = Player::default();
            }
        }
    }

    pub fn close(&mut self) {
        self.leave_play();
        self.game = None;
        self.other = None;
        self.preview = None;
    }
}

#[derive(Deserialize, Serialize)]
struct Saved {
    record: Record,
    learned: u32,
    guide: bool,
}

struct Storage {
    key: String,
    #[cfg(not(target_arch = "wasm32"))]
    directory: Option<PathBuf>,
}

impl Storage {
    fn new(cast: &Cast, directory: Option<PathBuf>) -> Self {
        // Only a cast with the same birds in the same order can replay this tree.
        // No names, photos or paths are written to the file.
        let id = crc32fast::hash(&serde_json::to_vec(&cast.traits).unwrap());
        #[cfg(target_arch = "wasm32")]
        let _ = directory;
        Self {
            key: format!("great-tree-{id:08x}.json"),
            #[cfg(not(target_arch = "wasm32"))]
            directory,
        }
    }
    fn checkpoint(&self) -> Self {
        Self {
            key: format!("checkpoint-{}", self.key),
            #[cfg(not(target_arch = "wasm32"))]
            directory: self.directory.clone(),
        }
    }

    fn read(&self) -> Option<Saved> {
        #[cfg(not(target_arch = "wasm32"))]
        let bytes = std::fs::read(self.directory.as_ref()?.join(&self.key)).ok()?;
        #[cfg(target_arch = "wasm32")]
        let bytes = crate::web::stored(&self.key)?.into_bytes();
        serde_json::from_slice(&bytes).ok()
    }

    fn write(&self, saved: Saved) -> std::io::Result<()> {
        let data = serde_json::to_string(&saved)?;
        #[cfg(target_arch = "wasm32")]
        crate::web::store(&self.key, &data);
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(folder) = &self.directory {
            std::fs::create_dir_all(folder)?;
            std::fs::write(folder.join(&self.key), data)?;
        }
        Ok(())
    }
}

enum Pending {
    Edit(Input, i32),
    Undo,
    Restart,
    Checkpoint,
    Opening(Box<(Saved, World)>),
    Import(Box<(Saved, World)>),
}

#[derive(Default)]
struct Player {
    tool: Option<Tool>,
    lens: String,
    bird: Option<usize>,
    page: String,
    review: Option<(World, Option<usize>, String)>,
    message: String,
    mark: Option<usize>,
    pin: Option<[i32; 2]>,
    pending: Option<Pending>,
    dragging: Option<Pos2>,
    camera: Option<Camera>,
}

struct Game {
    sound: sound::Sound,
    calls: bool,
    music: bool,
    has_photos: bool,
    switch_birds: bool,
    #[cfg(target_arch = "wasm32")]
    reader: Option<std::sync::mpsc::Receiver<Result<Option<String>, ()>>>,
    world: World,
    cast: Cast,
    plates: Plates,
    storage: Storage,
    failed: bool,
    player: Player,
    fraction: f32,
    speed: u32,
    manual_speed: bool,
    paused: bool,
    dead: bool,
    learned: u32,
    guide: bool,
}

impl Game {
    fn open(cast: Cast, directory: Option<PathBuf>) -> Self {
        let storage = Storage::new(&cast, directory);
        let (world, learned, guide) = storage
            .read()
            .and_then(|saved| {
                let world = saved.record.replay(&cast.traits)?;
                Some((world, saved.learned, saved.guide))
            })
            .unwrap_or_else(|| (World::new(1, &cast.traits), 0, true));
        let dead = world.summary(&cast.traits)["dead"] == true;
        Self {
            world,
            learned,
            guide,
            sound: sound::Sound::default(),
            calls: false,
            music: false,
            has_photos: !cast.included,
            switch_birds: false,
            cast,
            storage,
            plates: Plates::default(),
            player: Player::default(),
            speed: 1,
            manual_speed: false,
            fraction: 0.,
            paused: crate::is_calm(),
            dead,
            failed: false,
            #[cfg(target_arch = "wasm32")]
            reader: None,
        }
    }

    fn snapshot(&self) -> Saved {
        Saved {
            record: self.world.save(),
            learned: self.learned,
            guide: self.guide,
        }
    }
    fn save(&mut self) {
        self.failed = self.storage.write(self.snapshot()).is_err();
    }
    fn at_half_speed(&self) -> bool {
        self.guide && !self.manual_speed
    }

    fn running(&self) -> bool {
        !self.paused
            && !self.dead
            && self.player.page.is_empty()
            && self.player.pending.is_none()
            && self.player.dragging.is_none()
    }

    fn tick(&mut self, dt: f32) {
        if !self.running() {
            return;
        }
        let before = self.world.frame;
        let pace = if self.at_half_speed() {
            0.5
        } else {
            self.speed as f32
        };
        self.fraction += dt.min(0.25) * SECOND as f32 * pace;
        self.world.advance(self.fraction as u32, &self.cast.traits);
        self.fraction = self.fraction.fract();
        let interval = SECOND * 20;
        if self.world.frame / interval != before / interval {
            self.save()
        }
    }

    fn clear(&mut self) {
        self.player.pending = None;
        self.player.message.clear();
        self.player.pin = None;
        self.player.mark = None;
        self.player.page.clear();
        self.player.review = None;
        self.player.dragging = None;
    }

    fn back(&mut self) -> bool {
        if self.player.pending.is_some()
            || !self.player.message.is_empty()
            || !self.player.page.is_empty()
        {
            self.clear();
        } else if self.player.tool.is_some() || !self.player.lens.is_empty() {
            self.choose(None);
        } else if self.player.camera.take().is_none() {
            return true;
        }
        false
    }

    fn choose(&mut self, tool: Option<Tool>) {
        self.clear();
        self.player.tool = tool;
        self.player.lens.clear();
        self.player.bird = None;
    }

    fn ask_undo(&mut self) {
        if self.world.record.is_empty() {
            return;
        }
        self.clear();
        if let Some(warning) = self.world.summary(&self.cast.traits)["rewind"].as_str() {
            self.player.message = warning.to_owned();
            self.player.pending = Some(Pending::Undo);
        } else {
            self.player.pending = Some(Pending::Undo);
            self.confirm();
        }
    }

    fn confirm(&mut self) {
        let Some(pending) = self.player.pending.take() else {
            return;
        };
        self.clear();
        match pending {
            Pending::Edit(input, cost) => {
                let scores = |w: &World| {
                    (0..self.cast.traits.len())
                        .map(|j| w.happiness(j, &self.cast.traits).map(|h| h.score))
                        .collect::<Vec<_>>()
                };
                let before = scores(&self.world);
                if self.world.check(input) != Ok(cost)
                    || !self.world.apply(input, &self.cast.traits)
                {
                    self.player.message = "The price changed. Choose a spot again.".into();
                    return;
                }
                let changes = before
                    .into_iter()
                    .zip(scores(&self.world))
                    .enumerate()
                    .filter_map(|(j, (a, b))| Some((j, b? - a?)))
                    .filter(|(_, d)| *d != 0);
                if let Some((j, delta)) = changes.max_by_key(|(_, d)| d.abs()) {
                    self.player.message =
                        format!("{} · {delta:+} happiness", self.cast.traits[j].name);
                }
                crate::buzz(10);
            }
            Pending::Undo => {
                if let Some(&(when, _)) = self.world.record.last() {
                    if let Some(previous) =
                        self.world
                            .rewind(&self.cast.traits, self.world.record.len() - 1, when)
                    {
                        self.world = previous;
                        self.fraction = 0.;
                    }
                }
            }
            Pending::Checkpoint => {
                let slot = self.storage.checkpoint();
                let saved = self.snapshot();
                let message = if slot.write(saved).is_ok()
                    && slot.read().is_some_and(|s| {
                        s.record.replay(&self.cast.traits).as_ref() == Some(&self.world)
                    }) {
                    "Saved here. Return to this moment as often as you like."
                } else {
                    "Could not save this moment."
                };
                self.player.message = message.into();
            }
            Pending::Opening(_) => return,
            Pending::Import(pair) => {
                let (saved, world) = *pair;
                self.accept_file(saved, world);
            }
            Pending::Restart => {
                self.world = World::new(self.world.seed.wrapping_add(1), &self.cast.traits);
                self.player = Player::default();
                self.fraction = 0.;
                self.learned = 0;
                self.speed = 1;
                self.manual_speed = false;
            }
        }
        self.dead = self.world.summary(&self.cast.traits)["dead"] == true;
        self.save();
    }

    fn action(&mut self, key: &str) {
        self.clear();
        match key {
            "Grow" => self.choose(Some(Tool::Grow)),
            "Dig" => self.choose(Some(Tool::Dig)),
            "Cut" => self.choose(Some(Tool::Cut)),
            "Plant" => self.choose(Some(Tool::Plant)),
            "Raise" => self.choose(Some(Tool::Raise)),
            "set/Clear" => self.choose(None),
            "checkpoint" if !self.dead => {
                self.player.pending = Some(Pending::Checkpoint);
                if self.storage.checkpoint().read().is_some() {
                    self.player.message = "Replace your saved moment?".into();
                } else {
                    self.confirm()
                }
            }
            "checkpoint" => self.player.message = "Restore a save or undo the last cut.".into(),
            "restore" => {
                let saved = self.storage.checkpoint().read();
                if let Some((world, s)) =
                    saved.and_then(|s| Some((s.record.replay(&self.cast.traits)?, s)))
                {
                    self.world = world;
                    self.learned = s.learned;
                    self.guide = s.guide;
                    self.fraction = 0.;
                    self.player = Player::default();
                    self.dead = self.world.dead();
                    self.paused = true;
                    self.player.message = "Back at your save. Press Play when ready.".into();
                    self.save();
                } else {
                    self.player.message = "No saved moment for these birds yet.".into()
                }
            }
            "restart" => {
                self.player.pending = Some(Pending::Restart);
                self.player.message = "Start a new tree and replace this one?".into();
            }
            _ if key.starts_with("review/") => {
                let year = key[7..].parse().unwrap_or_default();
                if let Some((view, bird, detail)) = self.review(year) {
                    self.player.review = Some((view, bird, detail));
                    self.player.page = key.to_owned();
                }
            }
            _ if key.starts_with("eyes/") => {
                self.choose(None);
                self.player.lens = "Bird".into();
                self.player.bird = key[5..].parse().ok();
            }
            _ if key.starts_with("set/") => {
                self.choose(None);
                self.player.lens = key[4..].into();
            }
            _ => self.player.page = key.to_owned(),
        }
    }

    fn review(&self, year: u32) -> Option<(World, Option<usize>, String)> {
        if year == 0 {
            let (view, bird) = self.world.morning_visit(&self.cast.traits)?;
            return Some((view, bird, "Dawn watch".into()));
        }
        let ring = self.world.rings.iter().find(|r| r.year == year)?;
        let plate = ring.plate.as_ref()?;
        let view = self
            .world
            .rewind(&self.cast.traits, plate.edits, plate.frame)?;
        Some((view, plate.bird, plate.story.clone()))
    }

    fn gesture(&mut self, view: View, start: Pos2, end: Pos2) {
        if self.dead && self.player.tool.is_some() {
            return;
        }
        self.clear();
        let gesture = Gesture {
            start: view.habitat(start),
            end: view.habitat(end),
            radius: (24. / view.scale) as i32,
            tool: self.player.tool,
            lens: self.player.lens.clone(),
            bird: self.player.bird,
        };
        let response = self
            .world
            .gesture(gesture, &self.cast.traits, &self.cast.art);
        if let Some(key) = response["key"]
            .as_str()
            .filter(|_| self.player.lens.is_empty())
        {
            self.action(key);
            return;
        }
        self.player.message = response["message"].as_str().unwrap_or_default().into();
        self.player.mark = response["mark"].as_u64().map(|m| m as usize);
        self.player.pin = serde_json::from_value(response["pin"].clone()).ok();
        if let Ok(input) = serde_json::from_value(response["input"].clone()) {
            if let Ok(cost) = self.world.check(input) {
                self.player.pending = Some(Pending::Edit(input, cost));
            }
        }
    }

    fn lesson(&mut self) -> Value {
        let lesson = self.world.spring(
            Reading {
                learned: self.learned,
                tool: self
                    .player
                    .tool
                    .map(|t| format!("{t:?}"))
                    .unwrap_or_else(|| "Watch".into()),
                lens: self.player.lens.clone(),
                opened: self.player.page.clone(),
                spot: self.player.mark,
                ..Default::default()
            },
            &self.cast.traits,
            &self.cast.art,
        );
        self.learned = lesson["learned"].as_u64().unwrap_or_default() as u32;
        if lesson["done"] == true {
            self.guide = false;
        }
        if self.guide {
            lesson
        } else {
            Value::Null
        }
    }

    fn camera(&self, area: Rect, key: &str) -> Camera {
        let aspect = area.aspect_ratio();
        let value = self.world.camera(aspect, key);
        serde_json::from_value(value).unwrap()
    }

    fn picture(&self) -> beaker_tree::scene::Frame {
        self.world.picture(
            &self.cast.traits,
            &self.cast.art,
            &Options {
                fraction: self.fraction,
                lens: self.player.lens.clone(),
                bird: self.player.bird,
                mark: self.player.mark,
                edit: match self.player.pending {
                    Some(Pending::Edit(input, _)) => Some(input),
                    _ => None,
                },
                ..Default::default()
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{pos2, vec2};

    #[test]
    fn great_tree_prices_and_replays_the_drag_the_player_saw() {
        let dir = tempfile::tempdir().unwrap();
        let open = || Game::open(Cast::new(Vec::new()), Some(dir.path().into()));
        let mut game = open();
        let area = Rect::from_min_size(pos2(40., 80.), vec2(345., 545.));
        let view = game.camera(area, "fit").view(area);
        let before = game.world.clone();
        let tip = game.world.sites[beaker_tree::BANK].wood(1000);
        let start = view.point(tip.into());
        let next = view.point([tip.0 + 220, tip.1 + 65]);
        game.action("checkpoint");
        game.choose(Some(Tool::Grow));
        game.gesture(view, start, next);
        let Some(Pending::Edit(input, cost)) = game.player.pending else {
            panic!("{}", game.player.message)
        };
        assert_eq!(input.site, beaker_tree::BANK);
        game.tick(0.25);
        assert_eq!(game.world, before);
        game.confirm();
        assert_eq!(game.world.sap, before.sap - cost);
        assert!(game.world.limb_count() > before.limb_count());
        let mut reloaded = open();
        assert_eq!(reloaded.world, game.world);
        reloaded.ask_undo();
        assert_eq!(reloaded.world, before);
        assert_eq!(open().world, before);
        for _ in 0..2 {
            game.world.advance(120, &game.cast.traits);
            game.action("restore");
            assert_eq!(game.world, before);
            assert!(game.paused);
        }
    }

    #[test]
    fn great_tree_tapping_the_first_landing_opens_the_visitors_page() {
        let mut game = Game::open(Cast::new(Vec::new()), None);
        let area = Rect::from_min_size(Pos2::ZERO, vec2(960., 720.));
        let view = game.camera(area, "fit").view(area);
        let ctx = egui::Context::default();
        for _ in 0..beaker_tree::DAY / beaker_tree::PULSE {
            game.world.advance(beaker_tree::PULSE, &game.cast.traits);
            let lesson = game.lesson();
            if let Ok(point) = serde_json::from_value(lesson["target"].clone()) {
                let at = view.point(point);
                game.gesture(view, at, at);
                assert_eq!(game.player.page, lesson["action"]);
                let data = game.world.panel(&game.player.page, &game.cast.traits);
                let j = data["bird"].as_u64().unwrap() as usize;
                assert!(!game.cast.sprite(&ctx, j).visitor.skin.triangles.is_empty());
                return;
            }
        }
        panic!("no visitor in the first day");
    }
}
