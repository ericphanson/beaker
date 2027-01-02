//! What happens in a world, as text.

use crate::{Doing, Reason, World};

/// What has changed from one step to the next, with one line for each event.
pub fn tell(before: &World, after: &World) -> Vec<String> {
    let mut lines = Vec::new();
    for thing in after.things.iter().filter(|thing| thing.key >= before.put) {
        let (key, at) = (thing.key, thing.at);
        lines.push(format!("food {key} lies at {:.1}, {:.1}", at.x, at.y));
    }
    for (actor, old) in after.birds.iter().zip(&before.birds) {
        let (key, new, old) = (actor.bird.key, &actor.state, &old.state);
        let mut say = |what: String| lines.push(format!("bird {key} {what}"));
        if new.looks > old.looks {
            say("was tapped and looks up".into());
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
                Reason::Script => {}
            }
        }
        let home = |world: &World, pose| pose == actor.bird.scripted(&world.floor, world.step);
        if home(after, new.pose) && !home(before, old.pose) {
            say("follows its script again".into());
        }
    }
    lines
}
