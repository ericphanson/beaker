//! Turns the lists of backgrounds and decorations into Rust, so that programs, above all the website's, contain no code
//! that reads JSON for them.

use std::path::Path;
use std::{env, fs};

use serde_json::{Map, Value};

/// A folder with pictures, and with a list of them as a JSON file.
struct List {
    folder: &'static str,
    /// The type in Rust.
    pictures: &'static str,
    /// The fields that the other list doesn't have.
    own: &'static [&'static str],
    /// The folders in this one that have a file for each picture, which a script makes from it.
    made: &'static [&'static str],
}

const LISTS: [List; 2] = [
    List {
        folder: "backgrounds",
        pictures: "Scenery",
        own: &["focus", "size", "color", "habitats", "suits", "horizon"],
        made: &["small", "plates", "wind"],
    },
    List {
        folder: "decorations",
        pictures: "Decoration",
        own: &["habitats", "site", "height", "motion", "pivot", "bough"],
        made: &["small", "plates"],
    },
];
/// The fields that both lists have.
const IN_BOTH: [&str; 11] = [
    "name",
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
/// What only the scripts need.
const LEFT_OUT: [&str; 4] = ["scan", "crop", "fold", "soft"];

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    for list in LISTS {
        let folder = list.folder;
        let file = format!("{folder}/{folder}.json");
        println!("cargo::rerun-if-changed={file}");
        let text = fs::read_to_string(&file).map_err(|error| error.to_string());
        let origins = text.and_then(|text| list.origins(&text));
        let origins = origins.unwrap_or_else(|error| panic!("beaker-collage/{file}: {error}"));
        let to = format!("{}/{folder}.rs", env::var("OUT_DIR").unwrap());
        fs::write(&to, origins).expect(&to);
    }
}

impl List {
    /// The list in Rust, or what is wrong with it.
    fn origins(&self, text: &str) -> Result<String, String> {
        let entries: Vec<Map<String, Value>> =
            serde_json::from_str(text).map_err(|error| error.to_string())?;
        let entries = entries.iter().map(|entry| {
            let name = entry.get("name").and_then(Value::as_str);
            let name = name.ok_or("an entry has no name")?;
            let origin = self.origin(name, entry);
            origin.map_err(|problem| format!("the entry \"{name}\" {problem}"))
        });
        let entries = entries.collect::<Result<Vec<_>, _>>()?;
        Ok(format!("[{}]", entries.join(",\n")))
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
                (None, "bough") => return Ok("bough: None".into()),
                (value, _) => value.ok_or(format!("has no `{field}`"))?,
            };
            let value = rust(self.pictures, field, value)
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
fn rust(pictures: &str, field: &str, value: &Value) -> Option<String> {
    Some(match field {
        "name" => name(pictures, value)?,
        "site" => name("Site", value)?,
        "kind" => name("Kind", value)?,
        "group" => name("Group", value)?,
        "motion" => name("Motion", value)?,
        "habitats" | "suits" => format!("&{}", list(value, |one| name("Habitat", one))?),
        "size" | "color" => list(value, |one| Some(one.as_u64()?.to_string()))?,
        "focus" | "pivot" => list(value, |one| Some(format!("{:?}", one.as_f64()?)))?,
        "bough" => format!("Some({})", bough(value)?),
        "height" | "horizon" if value.is_null() => "None".into(),
        "height" | "horizon" => format!("Some({:?})", value.as_f64()?),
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
        "Bough {{ height: {}, stand: Stand {{ at: {}, width: {}, turn: {} }}, perches: &{} }}",
        number(value.get("height")?)?,
        point(stand.get("at")?)?,
        number(stand.get("width")?)?,
        number(stand.get("turn")?)?,
        list(value.get("perches")?, perch)?,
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
    let words = value.as_str()?.split('_');
    let words = words.map(|word| Some(word.get(..1)?.to_uppercase() + &word[1..]));
    Some(format!("{kind}::{}", words.collect::<Option<String>>()?))
}
