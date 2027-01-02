//! What happens in a world, as text.

use crate::{Doing, Offer, Reason, World};

/// Something that happens in a step, such as "comes, because it likes the seeds".
pub struct Event {
    /// The key of the bird that does this. `None` if food falls.
    pub bird: Option<u32>,
    pub text: String,
}

/// What has changed from one step to the next. `name` is what a bird is called by its key.
pub fn tell(before: &World, after: &World, name: impl Fn(u32) -> String) -> Vec<Event> {
    let mut lines = Vec::new();
    for thing in after.things.iter().filter(|thing| thing.key >= before.put) {
        let (key, at, left) = (thing.key, thing.at, thing.left);
        let what = match left {
            1 => String::new(),
            _ => format!(", {} for {left} bites", thing.offers.name()),
        };
        let text = format!("food {key} lies at {:.2}, {:.2}{what}", at.x, at.y);
        lines.push(Event { bird: None, text });
    }
    for (actor, old) in after.birds.iter().zip(&before.birds) {
        let (key, new) = (actor.bird.key, actor);
        let mut say = |text: String| {
            lines.push(Event {
                bird: Some(key),
                text,
            });
        };
        if let (Doing::Eat { thing, .. }, true) = (old.doing, new.eaten > old.eaten) {
            say(format!("has eaten food {thing}"));
        }
        if let (Doing::Picks { .. }, true) = (old.doing, new.eaten > old.eaten) {
            say("has eaten".into());
        }
        let food = |key: u32| {
            let mut things = before.things.iter().chain(&after.things);
            let thing = things.find(|thing| thing.key == key);
            thing.map_or("food", |thing| thing.offers.name())
        };
        let does = match (old.doing, new.doing) {
            (Doing::Away(_), Doing::Flies(_) | Doing::Goes(_)) => "comes",
            (Doing::Sits(_), Doing::Flies(_) | Doing::Goes(_)) if new.spot.is_none() => "leaves",
            (Doing::Sits(_), Doing::Flies(_) | Doing::Goes(_)) => "changes its place",
            (Doing::Sits(_), Doing::Picks { .. }) => "eats",
            (Doing::Away(_), Doing::Away(_)) if new.why != old.why => "stays away",
            (Doing::Sits(_), Doing::Sits(_)) if new.why != old.why => match new.why {
                // It can reach something else from there
                Reason::Likes { .. } => "",
                _ => "stays",
            },
            _ => "",
        };
        if !does.is_empty() {
            let why = match new.why {
                Reason::Likes { thing } => format!("it likes the {}", food(thing)),
                Reason::Waits { thing, by } => {
                    format!("it waits until {} leaves it the {}", name(by), food(thing))
                }
                Reason::GivesWay { to } => format!("{} is heavier", name(to)),
                Reason::Misses(Some(offer)) => {
                    format!("there is nothing for it, no {}", offer.name())
                }
                Reason::Misses(None) => {
                    format!("it eats none of {}", Offer::ALL.map(Offer::name).join(", "))
                }
                Reason::NoRoom => "there is no place in which it can sit".into(),
                Reason::Crowded => "enough others are there".into(),
                Reason::Full => "it has eaten enough".into(),
                Reason::Alone => "nobody else is there".into(),
                Reason::Closed => "the visits are over".into(),
                _ => String::new(),
            };
            say(format!("{does}, because {why}"));
        } else if new.why != old.why {
            match new.why {
                Reason::Best { thing, seconds } => {
                    say(format!(
                        "goes to food {thing}, which is the best for it, {seconds:.1} s away"
                    ));
                }
                Reason::Taken { thing, by } => say(format!(
                    "waits for food {thing}, because {} has it or is in the way",
                    name(by)
                )),
                Reason::OutOfReach => say("can't get to any food".into()),
                Reason::InTheAir { thing } => say(format!("flies over food {thing}")),
                Reason::New { thing } => say(format!("looks at food {thing}")),
                _ => {}
            }
        }
        if new.doing == Doing::Script && matches!(old.doing, Doing::Back(_)) {
            say("follows its script again".into());
        }
    }
    lines
}
