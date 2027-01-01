//! Turns the lists of backgrounds and decorations into Rust, so that programs, above all the website's, contain no code
//! that reads JSON for them.

use std::{env, fs};

use serde_json::{Map, Value};

const LISTS: [(&str, &str, &[&str]); 2] = [
    (
        "backgrounds",
        "Scenery",
        &["focus", "size", "color", "habitats", "suits", "horizon"],
    ),
    (
        "decorations",
        "Decoration",
        &["habitats", "site", "height", "motion", "pivot", "bough"],
    ),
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
    for (folder, pictures, own) in LISTS {
        let file = format!("{folder}/{folder}.json");
        println!("cargo::rerun-if-changed={file}");
        let text = fs::read_to_string(&file).map_err(|error| error.to_string());
        let origins = text.and_then(|text| origins(&text, pictures, own));
        let origins = origins.unwrap_or_else(|error| panic!("beaker-collage/{file}: {error}"));
        let to = format!("{}/{folder}.rs", env::var("OUT_DIR").unwrap());
        fs::write(&to, origins).expect(&to);
    }
}

/// The list in Rust, or what is wrong with it.
fn origins(text: &str, pictures: &str, own: &[&str]) -> Result<String, String> {
    let entries: Vec<Map<String, Value>> =
        serde_json::from_str(text).map_err(|error| error.to_string())?;
    let entries = entries.iter().map(|entry| {
        let of_entry = |problem| match entry.get("name") {
            Some(name) => format!("the entry {name} {problem}"),
            None => format!("an entry {problem}"),
        };
        origin(entry, pictures, own).map_err(of_entry)
    });
    let entries = entries.collect::<Result<Vec<_>, _>>()?;
    Ok(format!("[{}]", entries.join(",\n")))
}

fn origin(entry: &Map<String, Value>, pictures: &str, own: &[&str]) -> Result<String, String> {
    let fields = Vec::from_iter(IN_BOTH.iter().chain(own).copied());
    for field in entry.keys().map(String::as_str) {
        if !fields.contains(&field) && !LEFT_OUT.contains(&field) {
            return Err(format!("has the unknown field `{field}`"));
        }
    }
    let fields = fields.into_iter().map(|field| {
        let value = match (entry.get(field), field) {
            (None, "bough") => return Ok("bough: None".into()),
            (value, _) => value.ok_or(format!("has no `{field}`"))?,
        };
        let value = rust(pictures, field, value)
            .ok_or_else(|| format!("has a wrong kind of value for `{field}`: {value}"))?;
        Ok(format!("{field}: {value}"))
    });
    let fields = fields.collect::<Result<Vec<_>, String>>()?;
    Ok(format!("Origin {{ {} }}", fields.join(", ")))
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
    let words = value.as_str()?.split('_');
    let words = words.map(|word| Some(word.get(..1)?.to_uppercase() + &word[1..]));
    Some(format!("{kind}::{}", words.collect::<Option<String>>()?))
}
