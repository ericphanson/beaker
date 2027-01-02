#[path = "../../beaker/src/families.rs"]
mod families;
#[path = "../../beaker/src/traits.rs"]
mod traits;
fn main() {
    families::set(include_str!("../../beaker/src/families.txt"));
    traits::set(include_str!("../../beaker/src/traits.txt"));
    let mut all = serde_json::Map::new();
    for name in std::env::args().skip(1) {
        let t = traits::of(&name);
        let f = families::find(&name).map(|(f, _)| serde_json::json!({"family": f.scientific, "family_english": f.english, "order": f.order}));
        all.insert(name, serde_json::json!({"traits": t, "family": f, "length": t.map(|t| t.length()), "wingspan": t.map(|t| t.wingspan())}));
    }
    println!("{}", serde_json::Value::from(all));
}
