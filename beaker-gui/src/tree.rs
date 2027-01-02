//! The Great Tree in the desktop app and on the website. The simulation owns
//! the feeding trips, habitat, prices and history. Only the camera and what
//! the player is reading belong to this view.
mod cast;
mod controls;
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
    directory: Option<PathBuf>,
}

impl Tree {
    pub fn new(directory: Option<PathBuf>) -> Self {
        Self {
            game: None,
            directory,
        }
    }

    pub fn show(&mut self, ui: &mut Ui, cx: &mut Cx, collages: &mut Collages, empty: bool) {
        if self.game.is_none() {
            let photos = if empty || cx.has_examples {
                Vec::new()
            } else if let Some(photos) = collages.tree_birds(cx) {
                photos
            } else {
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.32);
                    ui.label(egui::RichText::new("The Great Tree").font(crate::style::serif(30.)));
                    ui.spinner();
                    ui.label(
                        cx.status
                            .short()
                            .unwrap_or_else(|| "Preparing your cutouts…".to_owned()),
                    );
                    if ui.button("Back").clicked() {
                        cx.act(Action::Close);
                    }
                });
                return;
            };
            self.game = Some(Game::open(Cast::new(photos), self.directory.clone()));
        }
        let game = self.game.as_mut().unwrap();
        let delta = ui.input(|i| i.stable_dt);
        game.tick(delta);
        if game.draw(ui) {
            cx.act(Action::Close);
        }
        if game.running() {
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

    pub fn close(&mut self) {
        if let Some(mut game) = self.game.take() {
            game.save();
        }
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
    world: World,
    cast: Cast,
    plates: Plates,
    storage: Storage,
    failed: bool,
    player: Player,
    fraction: f32,
    speed: u32,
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
            cast,
            storage,
            plates: Plates::default(),
            player: Player::default(),
            speed: 1,
            fraction: 0.,
            paused: crate::is_calm(),
            dead,
            failed: false,
        }
    }

    fn save(&mut self) {
        self.failed = self
            .storage
            .write(Saved {
                record: self.world.save(),
                learned: self.learned,
                guide: self.guide,
            })
            .is_err();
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
        self.fraction += dt.min(0.25) * (SECOND * self.speed) as f32;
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
                if self.world.check(input) != Ok(cost)
                    || !self.world.apply(input, &self.cast.traits)
                {
                    self.player.message = "The price changed. Choose a spot again.".into();
                    return;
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
            Pending::Restart => {
                self.world = World::new(self.world.seed.wrapping_add(1), &self.cast.traits);
                self.player = Player::default();
                self.fraction = 0.;
                self.learned = 0;
                self.speed = 1;
            }
        }
        self.dead = false;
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
