//! A portable tree contains its history and tutorial progress. Pictures
//! stay on the device. Older, plain histories use the included cast.
use super::{Game, Pending, Player, Record, Saved};
use serde::{Deserialize, Serialize};

const BAD_FILE: &str = "Could not read this tree. Your tree is unchanged.";
const WRONG_BIRDS: &str = "Open this tree with the same set of birds it was saved with.";

#[derive(Serialize, Deserialize)]
struct File {
    birds: String,
    tree: Saved,
}

impl Game {
    fn portable(&self) -> String {
        serde_json::to_string(&File {
            birds: self.storage.key.clone(),
            tree: self.snapshot(),
        })
        .unwrap()
    }

    fn preview(&mut self, data: &str) -> Result<(), &'static str> {
        let saved = if let Ok(file) = serde_json::from_str::<File>(data) {
            if file.birds != self.storage.key {
                return Err(WRONG_BIRDS);
            }
            file.tree
        } else {
            let record = serde_json::from_str::<Record>(data).map_err(|_| BAD_FILE)?;
            if !self.cast.included {
                return Err("Open this tree with the included birds.");
            }
            Saved {
                record,
                learned: 0,
                guide: true,
            }
        };
        let world = saved.record.start(&self.cast.traits).ok_or(BAD_FILE)?;
        self.player.pending = Some(Pending::Opening(Box::new((saved, world))));
        self.player.message = "Checking the tree…".into();
        Ok(())
    }

    pub(super) fn check_file(&mut self, ctx: &egui::Context) {
        #[cfg(target_arch = "wasm32")]
        if let Some(result) = self.reader.as_ref().and_then(|r| r.try_recv().ok()) {
            self.reader = None;
            self.read_file(result);
        }
        let Some(Pending::Opening(pair)) = &mut self.player.pending else {
            return;
        };
        let (saved, world) = &mut **pair;
        // Bound the work per frame. An old tree can have many seasons.
        let end = saved.record.frame.min(world.frame + beaker_tree::DAY * 2);
        if saved
            .record
            .play_to(world, &self.cast.traits, end)
            .is_none()
        {
            self.clear();
            self.player.message = BAD_FILE.into();
        } else if end == saved.record.frame {
            let date = world.summary(&self.cast.traits)["date"]
                .as_str()
                .unwrap_or_default()
                .to_owned();
            self.player.message =
                format!("Open {date} and replace this tree? Your saved moment stays.");
            let Some(Pending::Opening(pair)) = self.player.pending.take() else {
                unreachable!()
            };
            self.player.pending = Some(Pending::Import(pair));
        } else {
            ctx.request_repaint();
        }
    }

    fn read_file(&mut self, result: Result<Option<String>, ()>) {
        if let Ok(None) = result {
            return;
        }
        self.clear();
        self.paused = true;
        if let Err(message) = result
            .ok()
            .flatten()
            .ok_or(BAD_FILE)
            .and_then(|s| self.preview(&s))
        {
            self.player.message = message.into();
        }
    }

    pub(super) fn accept_file(&mut self, saved: Saved, world: beaker_tree::World) {
        self.world = world;
        self.fraction = 0.;
        self.learned = saved.learned;
        self.guide = saved.guide;
        self.speed = 1;
        self.manual_speed = false;
        self.paused = true;
        self.player = Player::default();
        self.player.message = "Tree opened. Press Play when ready.".into();
    }

    #[cfg(target_arch = "wasm32")]
    pub(super) fn import_file(&mut self, ctx: &egui::Context) {
        let (tx, rx) = std::sync::mpsc::channel();
        self.reader = Some(rx);
        let ctx = ctx.clone();
        wasm_bindgen_futures::spawn_local(async move {
            let result = crate::web::pick_tree()
                .await
                .map(|s| s.as_string())
                .map_err(|_| ());
            let _ = tx.send(result);
            ctx.request_repaint();
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn import_file(&mut self, _ctx: &egui::Context) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("Tree", &["json"])
            .pick_file()
        else {
            return;
        };
        use std::io::Read;
        let mut data = String::new();
        let result = std::fs::File::open(path)
            .and_then(|f| f.take(8_388_609).read_to_string(&mut data))
            .map_err(|_| ())
            .and_then(|size| {
                if size > 8_388_608 {
                    Err(())
                } else {
                    Ok(Some(data))
                }
            });
        self.read_file(result);
    }

    pub(super) fn export_file(&self) {
        let name = format!("tree-{}-{}.json", self.world.seed, self.world.frame);
        let data = self.portable();
        #[cfg(target_arch = "wasm32")]
        crate::web::download(&name, "application/json", data.as_bytes());
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(path) = rfd::FileDialog::new().set_file_name(name).save_file() {
            if std::fs::write(path, data).is_err() {
                rfd::MessageDialog::new()
                    .set_description("Could not save this tree file.")
                    .show();
            }
        }
    }
}

#[test]
fn great_tree_files_replace_only_on_confirmation() {
    use super::{Cast, World};
    let mut game = Game::open(Cast::new(Vec::new()), None);
    let ctx = egui::Context::default();
    let mut old = World::new(941, &game.cast.traits);
    old.advance(beaker_tree::DAY * 3, &game.cast.traits);
    let raw = serde_json::to_string(&old.save()).unwrap();
    game.read_file(Ok(Some(raw)));
    game.check_file(&ctx);
    assert!(matches!(game.player.pending, Some(Pending::Opening(_))));
    game.check_file(&ctx);
    assert_ne!(game.world, old);
    game.confirm();
    assert_eq!(game.world, old);
    game.learned = 7;
    let file = game.portable();
    game.learned = 0;
    game.read_file(Ok(Some(file.clone())));
    game.check_file(&ctx);
    game.check_file(&ctx);
    game.confirm();
    assert_eq!(game.learned, 7);
    assert_eq!(game.world, old);
    game.read_file(Ok(Some("{}".into())));
    assert_eq!(game.player.message, BAD_FILE);
    game.read_file(Ok(Some(file.replace(&game.storage.key, "other"))));
    assert_eq!(game.player.message, WRONG_BIRDS);
    assert_eq!(game.world, old);
}
