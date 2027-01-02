//! Turns the lists of backgrounds and decorations into Rust, so that programs, above all the website's, contain no code
//! that reads JSON for them.

use std::path::Path;
use std::{env, fs};

use serde_json::{Map, Value};

/// A folder with pictures, and with a list of them as a JSON file.
struct List {
    folder: &'static str,
    /// The type in Rust, what its documentation says, and the role in a credit.
    pictures: &'static str,
    about: &'static str,
    role: &'static str,
    /// The fields that the other list doesn't have.
    own: &'static [&'static str],
    /// The folders in this one that have a file for each picture, which a script makes from it.
    made: &'static [&'static str],
}

const LISTS: [List; 2] = [
    List {
        folder: "backgrounds",
        pictures: "Scenery",
        about: "A picture that comes with beaker.",
        role: "Background",
        own: &[
            "focus", "size", "color", "habitats", "suits", "sky", "stage",
        ],
        made: &["small", "plates", "wind"],
    },
    List {
        folder: "decorations",
        pictures: "Decoration",
        about: "Something to put around the birds that comes with beaker.",
        role: "Decoration",
        own: &[
            "habitats", "site", "height", "motion", "offers", "pivot", "bough",
        ],
        made: &["small", "plates"],
    },
];
/// The fields that both lists have.
const IN_BOTH: [&str; 10] = [
    "title",
    "author",
    "year",
    "license",
    "source",
    "museum",
    "technique",
    "kind",
    "short",
    "group",
];
/// What is known in another way, and what only the scripts need.
const LEFT_OUT: [&str; 5] = ["name", "scan", "crop", "fold", "soft"];

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    for list in LISTS {
        let folder = list.folder;
        let file = format!("{folder}/{folder}.json");
        println!("cargo::rerun-if-changed={file}");
        let text = fs::read_to_string(&file).map_err(|error| error.to_string());
        let rust = text.and_then(|text| list.rust(&text));
        let rust = rust.unwrap_or_else(|error| panic!("beaker-collage/{file}: {error}"));
        let to = format!("{}/{folder}.rs", env::var("OUT_DIR").unwrap());
        fs::write(&to, rust).expect(&to);
    }
}

impl List {
    /// The list in Rust, for the macro `pictures!`, or what is wrong with it.
    fn rust(&self, text: &str) -> Result<String, String> {
        let entries: Vec<Map<String, Value>> =
            serde_json::from_str(text).map_err(|error| error.to_string())?;
        let entries = entries.iter().map(|entry| {
            let name = entry.get("name").and_then(Value::as_str);
            let name = name.ok_or("an entry has no name")?;
            let origin = self.origin(name, entry);
            let origin = origin.map_err(|problem| format!("the entry \"{name}\" {problem}"))?;
            let picture = in_rust(name).ok_or("an entry has an empty name")?;
            Ok(format!("{picture} {name:?} {origin}"))
        });
        let entries = entries.collect::<Result<Vec<_>, String>>()?.join(",\n");
        let Self {
            folder,
            pictures,
            about,
            role,
            ..
        } = self;
        Ok(format!(
            "pictures! {{\n/// {about}\n{pictures} in {folder:?} as {role}:\n{entries}\n}}"
        ))
    }

    fn origin(&self, name: &str, entry: &Map<String, Value>) -> Result<String, String> {
        let fields = Vec::from_iter(IN_BOTH.iter().chain(self.own).copied());
        for field in entry.keys().map(String::as_str) {
            if !fields.contains(&field) && !LEFT_OUT.contains(&field) {
                return Err(format!("has the unknown field `{field}`"));
            }
        }
        let folder = self.folder;
        for made in self.made {
            let file = format!("{made}/{name}.webp");
            if !Path::new(folder).join(&file).exists() {
                return Err(format!("has no file {file}. `just {folder}` makes it"));
            }
        }
        let values = fields.into_iter().map(|field| {
            let value = match (entry.get(field), field) {
                (None, "bough" | "offers" | "stage") => return Ok(format!("{field}: None")),
                // Each fact is only in one place.
                (Some(_), "sky") if entry.contains_key("stage") => {
                    return Err("has `sky` twice, also in its `stage`".into());
                }
                (None, "sky") => entry.get("stage").and_then(|stage| stage.get("sky")),
                (value, _) => value,
            };
            let value = value.ok_or(format!("has no `{field}`"))?;
            let value = rust(field, value)
                .ok_or_else(|| format!("has a wrong kind of value for `{field}`: {value}"))?;
            Ok(format!("{field}: {value}"))
        });
        let mut values = values.collect::<Result<Vec<_>, String>>()?;
        if self.made.contains(&"wind") {
            let folder = Path::new(&env::var("CARGO_MANIFEST_DIR").unwrap()).join(folder);
            let file = folder.join(format!("wind/{name}.webp"));
            values.push(format!("wind: include_bytes!({file:?})"));
        }
        Ok(format!("Origin {{ {} }}", values.join(", ")))
    }
}

/// The value of a field in Rust, or nothing if it is of the wrong kind.
fn rust(field: &str, value: &Value) -> Option<String> {
    Some(match field {
        "site" => name("Site", value)?,
        "kind" => name("Kind", value)?,
        "group" => name("Group", value)?,
        "motion" => name("Motion", value)?,
        "habitats" | "suits" => format!("&{}", list(value, |one| name("Habitat", one))?),
        "size" | "color" => list(value, |one| Some(one.as_u64()?.to_string()))?,
        "focus" | "pivot" => list(value, |one| Some(format!("{:?}", one.as_f64()?)))?,
        "bough" => format!("Some({})", bough(value)?),
        "offers" => {
            let count = value.get(1)?.as_u64()?;
            format!("Some(({}, {count}))", name("Offer", value.get(0)?)?)
        }
        // `beaker_animation::Stage` reads it, as it does for the photos of other people.
        "stage" => format!("Some({:?})", value.to_string()),
        "sky" => format!("{:?}", value.as_f64()?),
        "height" if value.is_null() => "None".into(),
        "height" => format!("Some({:?})", value.as_f64()?),
        "year" | "source" | "museum" | "technique" | "short" if value.is_null() => "None".into(),
        "year" | "source" | "museum" | "technique" | "short" => {
            format!("Some({:?})", value.as_str()?)
        }
        _ => format!("{:?}", value.as_str()?),
    })
}

/// The places for birds on a plant.
fn bough(value: &Value) -> Option<String> {
    let number = |value: &Value| Some(format!("{:?}", value.as_f64()?));
    let point = |value: &Value| list(value, number);
    let perch = |value: &Value| {
        let name = value.get("name")?.as_str()?;
        let holds = number(value.get("holds")?)?;
        let line = list(value.get("line")?, point)?;
        Some(format!(
            "Twig {{ name: {name:?}, holds: {holds}, line: &{line} }}"
        ))
    };
    let stand = value.get("stand")?;
    Some(format!(
        "Bough {{ height: {}, stand: Stand {{ at: {}, width: {}, turn: {} }}, perches: &{}, limbs: &{} }}",
        number(value.get("height")?)?,
        point(stand.get("at")?)?,
        number(stand.get("width")?)?,
        number(stand.get("turn")?)?,
        list(value.get("perches")?, perch)?,
        limbs(value)?,
    ))
}

/// The bones of a plant, if it has any: where each one ends and from which one it grows, and in two other lists, which of them
/// hang, and which rest on another one.
fn limbs(value: &Value) -> Option<String> {
    let all = |field: &str| match value.get(field) {
        Some(list) => list.as_array().cloned(),
        None => Some(Vec::new()),
    };
    let hanging = all("hanging")?;
    let resting = all("resting")?;
    let limbs = all("bones")?.into_iter().enumerate().map(|(k, limb)| {
        let limb = limb.as_array()?;
        let from = limb.get(2).map_or(Some(0), Value::as_u64)?;
        let its = resting.iter().find(|one| one[0] == k);
        let on = match its {
            Some(its) => format!("Some({})", its[1].as_u64()?),
            None => "None".into(),
        };
        Some(format!(
            "Limb {{ at: [{:?}, {:?}], from: {from}, hangs: {}, on: {on} }}",
            limb[0].as_f64()?,
            limb[1].as_f64()?,
            hanging.iter().any(|one| *one == k),
        ))
    });
    Some(format!(
        "[{}]",
        limbs.collect::<Option<Vec<_>>>()?.join(", ")
    ))
}

fn list(value: &Value, item: impl Fn(&Value) -> Option<String>) -> Option<String> {
    let items = value.as_array()?.iter().map(item);
    Some(format!(
        "[{}]",
        items.collect::<Option<Vec<_>>>()?.join(", ")
    ))
}

/// `open_water` of the type `Habitat` is `Habitat::OpenWater`.
fn name(kind: &str, value: &Value) -> Option<String> {
    Some(format!("{kind}::{}", in_rust(value.as_str()?)?))
}

/// `OpenWater` for `open_water`.
fn in_rust(name: &str) -> Option<String> {
    let words = name.split('_');
    let words = words.map(|word| Some(word.get(..1)?.to_uppercase() + &word[1..]));
    words.collect()
}
