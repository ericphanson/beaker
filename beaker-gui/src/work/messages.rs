//! The messages between the page and its web worker, as JSON.
//!
//! The tests in real browsers give orders to the worker without the page. They don't write them by themselves: the test below
//! compares the samples of all messages in `web/messages.json` with the program, and they change what matters to them. If it fails, run
//! it again with `BEAKER_WRITE_MESSAGES=1` to write the samples.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use beaker::animation::scene::Stage;
use beaker::collage::joints::Joints;
use beaker::collage::{About, Rect as Area};
use beaker::models::Role;
use beaker::photo::Glance;
use beaker::record::Record;
use beaker::watch::Event;
use serde::{Deserialize, Serialize};

use super::cuts::{Survey, Wants};
use super::{Excerpt, Options, Saved, Want};
use crate::collage::cutouts::NoCutout;
use crate::collage::Closeness;
use crate::kept::Entry;
use crate::outline::Traced;
use crate::save::{Plan, Shot};

/// `[collection, order]` goes to the worker, and `[collection, answer]` comes back. Answers about photos that are no longer
/// open are ignored.
#[derive(Clone, Serialize, Deserialize)]
pub enum Order {
    /// Tells what is known about these photos, and analyzes those that are not finished if `may_download`, or if no model
    /// has to be downloaded for it. `failed` are not tried again.
    Open {
        paths: Vec<PathBuf>,
        options: Options,
        failed: Vec<usize>,
        may_download: bool,
        /// Whether the page has not heard yet what is known about the photos.
        is_first: bool,
        run: u32,
    },
    /// Stops the work of an `Open`, unless there was another one since.
    Stop(u32),
    /// Downloads these models, or stops that.
    Fetch(Option<(Options, Vec<Role>)>),
    /// Downloads the smaller versions of all examples before the next `Fetch`.
    LookAhead,
    /// Replaces the list of tiles, most urgent last. `seen` are the photos on the screen.
    Tiles {
        wants: Vec<(Want, PathBuf)>,
        seen: Vec<usize>,
    },
    /// The whole photo, so that its longest side has this many pixels.
    Full(usize, PathBuf, u32),
    Block(usize, PathBuf, [u32; 2]),
    /// Replaces the list of birds to cut out. An empty one stops the work.
    Cut {
        wants: Wants,
        options: Options,
    },
    /// Makes files of photos, instead of those that are being made.
    Save {
        plan: Plan,
        shots: Vec<Shot>,
        options: Options,
    },
    StopSaving,
    Excerpt(Excerpt),
}

#[derive(Serialize, Deserialize)]
pub enum Answer {
    Known(
        Vec<(usize, Record)>,
        HashMap<PathBuf, Entry>,
        HashSet<usize>,
    ),
    Doing(Event),
    Glanced(Vec<(usize, Glance)>),
    Read(usize, Record),
    Analyzed(usize, Result<Record, String>),
    Nameless(String),
    Ended(Result<(), String>),
    /// A model is being downloaded for later.
    Fetching(Event),
    /// It has been downloaded, or was here.
    Here(Role),
    /// Nothing is downloaded any more.
    Fetched(Result<(), String>),
    /// Pixels come beside the text.
    Tile(Want, Result<(), String>),
    /// The size of the photo and that of the picture.
    Full(usize, Result<([u32; 2], [usize; 2]), String>),
    Block(usize, [u32; 2], [usize; 2]),
    /// What is known about a bird, the size of its picture, and whether that is only round.
    Cut(u32, Result<(Box<About>, [u32; 2], bool), NoCutout>),
    Traced(u32, Result<Traced, String>),
    Joints(u32, Option<Box<Joints>>),
    Surveyed(Survey, Result<Stage, String>),
    Cutting(Event),
    Saving(Event),
    Saved(Result<Saved, String>),
    /// The area of a part of a photo, and its size in pixels.
    Excerpt(u32, Closeness, Result<(Area, [u32; 2]), String>),
}

#[cfg(test)]
mod tests {
    use std::fs;

    use beaker::detector::{self, Bird, Found};
    use beaker::geometry::{BBox, PixelRect};
    use beaker::photo::Source;
    use beaker::session::Device;
    use serde::de::DeserializeOwned;
    use serde_json::{json, Value};

    use super::*;
    use crate::collage::cutouts::Cut;
    use crate::collection::{Collection, Edit, Item};
    use crate::{kept, save};

    const FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/web/messages.json");

    /// A photo with a bird and three stars.
    fn photo() -> Collection {
        let source = Source {
            path: "image.jpg".into(),
            relative: "image.jpg".into(),
        };
        let bird = Bird {
            body: Found {
                bbox: BBox::new(50.0, 50.0, 250.0, 150.0),
                confidence: 0.9,
                angle_degrees: None,
                pose: None,
            },
            ..detector::Bird::default()
        };
        let record = Record {
            width: Some(300),
            height: Some(200),
            birds: Some(vec![bird]),
            ..Record::new(&source)
        };
        let mut collection = Collection::new(vec![source]);
        collection.note(0, record);
        collection.edit(Edit {
            stars: vec![(0, Some(3))],
            ..Edit::default()
        });
        collection
    }

    fn orders(collection: &Collection) -> Vec<Order> {
        let (path, options) = (PathBuf::from("image.jpg"), Options::default());
        let bird = collection.photos[0].birds()[0].clone();
        let cut = Cut {
            number: 0,
            path: path.clone(),
            width: 300,
            index: 0,
            bird: bird.clone(),
            habitat: None,
            has_round: false,
            has_cutout: false,
            with_joints: false,
            is_rest: false,
        };
        let wants = Wants {
            cuts: vec![cut],
            surveys: vec![Survey::new(0, path.clone(), [300, 200], &[bird])],
        };
        let plan = Plan::default();
        let area = Area {
            left: 0.0,
            top: 0.0,
            right: 1.0,
            bottom: 0.5,
        };
        vec![
            Order::Open {
                paths: vec![path.clone()],
                options: options.clone(),
                failed: Vec::new(),
                may_download: false,
                is_first: true,
                run: 1,
            },
            Order::Stop(1),
            Order::Fetch(Some((options.clone(), vec![Role::Detect]))),
            Order::LookAhead,
            Order::Tiles {
                wants: vec![(want(), path.clone())],
                seen: vec![0],
            },
            Order::Full(0, path.clone(), 300),
            Order::Block(0, path.clone(), [0, 0]),
            Order::Cut {
                wants,
                options: options.clone(),
            },
            Order::Save {
                shots: save::shots(collection, &[Item::bird(0, 0)], &plan),
                plan,
                options,
            },
            Order::StopSaving,
            Order::Excerpt(Excerpt {
                bird: 0,
                path,
                parts: vec![(Closeness::Near, area, 300.0)],
            }),
        ]
    }

    fn want() -> Want {
        Want {
            photo: 0,
            part: Some(PixelRect {
                x: 50,
                y: 50,
                width: 200,
                height: 100,
            }),
            width: 100,
            height: 50,
        }
    }

    fn answers(collection: &Collection) -> Vec<Answer> {
        let record = || collection.photos[0].record.clone();
        let entries = kept::entries(collection, &[0], &HashMap::new()).into_iter();
        // Without the folder of this computer
        let entries = entries.map(|mut entry| {
            entry.photo = "image.jpg".into();
            (entry.photo.clone(), entry)
        });
        let entries = entries.collect();
        let downloading = Event::Downloading {
            role: Role::Detect,
            done: 1,
            total: Some(2),
        };
        let opened = Event::Opened {
            role: Role::Cutout,
            device: Device::Cpu,
            seconds: 1.0,
        };
        let survey = Survey::new(0, "image.jpg".into(), [300, 200], &[]);
        let why = || "a reason".to_string();
        vec![
            Answer::Known(vec![(0, record())], entries, HashSet::from([0])),
            Answer::Doing(downloading),
            Answer::Glanced(vec![(0, Glance::default())]),
            Answer::Read(0, record()),
            Answer::Analyzed(0, Ok(record())),
            Answer::Nameless(why()),
            Answer::Ended(Ok(())),
            Answer::Fetching(downloading),
            Answer::Here(Role::Detect),
            Answer::Fetched(Ok(())),
            Answer::Tile(want(), Ok(())),
            Answer::Full(0, Ok(([300, 200], [300, 200]))),
            Answer::Block(0, [0, 0], [300, 200]),
            Answer::Cut(0, Ok((Box::default(), [200, 100], false))),
            Answer::Traced(0, Err(why())),
            Answer::Joints(0, None),
            Answer::Surveyed(survey, Err(why())),
            Answer::Cutting(opened),
            Answer::Saving(Event::Saving { done: 1, all: 2 }),
            Answer::Saved(Ok(Saved::default())),
            Answer::Excerpt(0, Closeness::Near, Err(why())),
        ]
    }

    /// The names of all kinds of a message, which serde lists when it doesn't know one.
    fn kinds<T: DeserializeOwned>() -> HashSet<String> {
        let error = serde_json::from_str::<T>("\"?\"").err().unwrap();
        let text = error.to_string();
        let names = text.split('`').skip(3).step_by(2);
        names.map(String::from).collect()
    }

    fn kind(message: &Value) -> &str {
        let name = message.as_object().and_then(|all| all.keys().next());
        name.map(String::as_str)
            .or(message.as_str())
            .expect("a message has a name")
    }

    /// The same messages after the program has read them. Without an error, it still understands all of them.
    fn read(text: &str) -> serde_json::Result<[Vec<Value>; 2]> {
        let [orders, answers]: [Vec<Value>; 2] = serde_json::from_str(text)?;
        let again = orders.into_iter().map(|order| {
            let order: Order = serde_json::from_value(order)?;
            serde_json::to_value(order)
        });
        let orders = again.collect::<Result<_, _>>()?;
        let again = answers.into_iter().map(|answer| {
            let answer: Answer = serde_json::from_value(answer)?;
            serde_json::to_value(answer)
        });
        Ok([orders, again.collect::<Result<_, _>>()?])
    }

    /// It never writes the file by itself, because then it would pass when it is repeated, and nobody would commit the file. Something
    /// new in a message that may be left out needs no new samples.
    #[test]
    fn the_tests_in_browsers_have_a_sample_of_each_message() {
        let photo = photo();
        let samples = [json!(orders(&photo)), json!(answers(&photo))];
        let samples = samples.map(|all| all.as_array().cloned().unwrap());
        for (all, kinds) in samples.iter().zip([kinds::<Order>(), kinds::<Answer>()]) {
            let has = all.iter().map(|one| kind(one).to_string()).collect();
            assert!(
                !kinds.is_empty() && kinds == has,
                "{kinds:?} and not {has:?}"
            );
        }
        if std::env::var_os("BEAKER_WRITE_MESSAGES").is_some() {
            let all = samples.clone().map(|all| {
                let lines = all.iter().map(Value::to_string);
                Vec::from_iter(lines).join(",\n")
            });
            fs::write(FILE, format!("[[\n{}\n], [\n{}\n]]\n", all[0], all[1])).unwrap();
        }
        let old = fs::read_to_string(FILE).unwrap_or_default();
        let old = read(&old).map_err(|error| error.to_string());
        assert!(
            old.as_ref() == Ok(&samples),
            "the messages have changed. Run this test with BEAKER_WRITE_MESSAGES=1 and commit {FILE}. It has {old:?}"
        );
    }
}
