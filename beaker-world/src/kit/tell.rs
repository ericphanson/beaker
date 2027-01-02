//! What happens in a world, as text.

use crate::{Doing, Reason, World};

/// What has changed from one step to the next, with one line for each event.
pub fn tell(before: &World, after: &World) -> Vec<String> {
    let mut lines = Vec::new();
    for thing in after.things.iter().filter(|thing| thing.key >= before.put) {
        let (key, at) = (thing.key, thing.at);
        lines.push(format!("food {key} lies at {:.2}, {:.2}", at.x, at.y));
    }
    for (actor, old) in after.birds.iter().zip(&before.birds) {
        let (key, new) = (actor.bird.key, actor);
        let mut say = |what: String| lines.push(format!("bird {key} {what}"));
        if matches!(new.doing, Doing::Look(_))
            && new.doing != old.doing
            && old.doing == Doing::Script
        {
            say("looks".into());
        }
        if let (Doing::Eat { thing, .. }, true) = (old.doing, new.eaten > old.eaten) {
            say(format!("has eaten food {thing}"));
        }
        if new.why != old.why {
            match new.why {
                Reason::Best { thing, seconds } => {
                    say(format!(
                        "goes to food {thing}, which is the best for it, {seconds:.1} s away"
                    ));
                }
                Reason::Taken { thing, by } => say(format!(
                    "waits for food {thing}, because bird {by} has it or is in the way"
                )),
                Reason::OutOfReach => say("can't get to any food".into()),
                Reason::InTheAir { thing } => say(format!("flies over food {thing}")),
                Reason::Script => {}
            }
        }
        if new.doing == Doing::Script && matches!(old.doing, Doing::Back(_)) {
            say("follows its script again".into());
        }
    }
    lines
}
