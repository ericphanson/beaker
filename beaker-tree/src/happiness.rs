//! Happiness is a reading of the habitat. A player can try a change while
//! paused, see who benefited, and undo it without leaving a hidden penalty.
use super::*;
use margin::{food, need, row};
use serde_json::{json, Value};

pub struct Feeling {
    pub points: i32,
    pub reason: String,
    pub advice: String,
    pub key: String,
}

pub struct Happiness {
    pub score: i32,
    pub feelings: Vec<Feeling>,
}

impl Happiness {
    pub fn mood(&self) -> &'static str {
        match self.score {
            0..=34 => "Unhappy",
            35..=49 => "Uneasy",
            50..=64 => "Settled",
            65..=84 => "Happy",
            _ => "Thriving",
        }
    }

    pub(crate) fn line(&self) -> String {
        format!("{} · {}/100", self.mood(), self.score)
    }

    fn priority(&self) -> &Feeling {
        self.feelings
            .iter()
            .find(|f| f.points < 0)
            .unwrap_or(&self.feelings[0])
    }

    pub(crate) fn summary(&self, j: usize) -> Value {
        let f = self.priority();
        let mut r = row(
            format!("mood/{j}"),
            format!("Happiness · {}", self.line()),
            format!("{:+} {} · See all needs", f.points, f.reason),
        );
        r["score"] = json!(self.score);
        r
    }
}

fn housing(nest: &str) -> &'static str {
    match nest {
        "cup" => "Grow a branch down into shelter. Leave a gap for wings.",
        "hole" | "largeHole" => "Cut a branch once. Let the snag age into a hollow.",
        "reed" => "Dig once near a pool, then plant reeds in the shallows.",
        "platform" => "Let an open branch thicken. Keep its landing clear.",
        "burrow" => "Dig a pool beside high ground to make a steep bank.",
        _ => "Leave a dry patch of grass in the open.",
    }
}

impl World {
    /// A score belongs to a bird the player has met. Absence and migration
    /// are neutral. The habitat can still improve while the bird is away.
    pub fn happiness(&self, j: usize, cast: &[Trait]) -> Option<Happiness> {
        let b = self.birds.get(j)?;
        b.first?;
        let t = cast.get(j)?;
        let (routes, meal, shelter) = self.comfort(j, cast);
        let mut feelings = Vec::new();
        let eyes = format!("eyes/{j}");
        let mut add = |points, reason: &str, advice: &str, key: &str| {
            feelings.push(Feeling {
                points,
                reason: reason.into(),
                advice: advice.into(),
                key: key.into(),
            })
        };
        let feeding = b.seat.is_some()
            && b.source.is_some()
            && b.reason != Reason::Sleep
            && !b.fed.is_empty();
        let busy = b.missed.as_ref().is_some_and(|f| {
            f.why == Delay::Occupied && f.obstacle < BANK && self.frame - f.frame < DAY
        });
        let help = if busy {
            format!("feed/{j}")
        } else {
            eyes.clone()
        };
        if let Some(meal) = meal.or_else(|| feeding.then_some(b.fed.as_str())) {
            add(
                20,
                &format!("I can eat {}", food(meal)),
                "Tap to see my feeding places.",
                &eyes,
            );
        } else {
            add(
                -20,
                "No meal in reach",
                if busy {
                    "Tap to find another feeding spot."
                } else {
                    need(t)
                },
                &help,
            );
        }
        if routes >= 2 {
            add(
                15,
                "I have a choice of landings",
                "If one is busy I can use another.",
                &eyes,
            );
        } else if routes == 1 || feeding {
            add(
                0,
                "Only one way to feed",
                "Give me a second route for 15 more points.",
                &help,
            );
        } else {
            add(
                -15,
                "No clear route to eat",
                if busy {
                    "We can take turns. Tap to look for more food."
                } else {
                    "Tap to see where I can land. Check the gaps around my food."
                },
                &help,
            );
        }
        if let Some(h) = b.home {
            let home = format!("site/{h}");
            add(10, "I have a nest", "Keep my nesting place safe.", &home);
            if self.noise(h) > t.social {
                add(
                    -5,
                    "Too noisy at my nest",
                    "Space the next nesting place farther away.",
                    "set/Noise",
                );
            } else {
                add(
                    5,
                    "Quiet enough to rest",
                    "I can raise young here.",
                    "set/Noise",
                );
            }
        } else if shelter {
            add(
                5,
                "Room to nest",
                "Leave the nesting place open until I settle.",
                &eyes,
            );
        } else {
            add(-10, "No place for a nest", housing(&t.nest), &eyes);
        }
        let score = 50 + feelings.iter().map(|f| f.points).sum::<i32>();
        Some(Happiness { score, feelings })
    }

    pub(crate) fn feelings_page(&self, j: usize, cast: &[Trait], h: Happiness) -> Value {
        let rows: Vec<_> = h
            .feelings
            .iter()
            .map(|f| {
                let mut r = row(
                    f.key.clone(),
                    format!("{:+}  {}", f.points, f.reason),
                    &f.advice,
                );
                r["points"] = json!(f.points);
                r
            })
            .collect();
        json!({"title":cast[j].name,"detail":format!("{} · Each bird starts at 50. Happy at 65.",h.line()),"rows":rows,"back":format!("bird/{j}"),"bird":j,"focus":true,"score":h.score})
    }

    pub(crate) fn visitors(&self, cast: &[Trait]) -> Value {
        let mut birds: Vec<_> = (0..cast.len())
            .filter_map(|j| Some((j, self.happiness(j, cast)?)))
            .collect();
        birds.sort_by_key(|(_, h)| h.score);
        let rows:Vec<_>=birds.iter().map(|(j,h)|{
            let lead=h.priority();
            json!({"key":format!("mood/{j}"),"bird":j,"seen":true,"title":cast[*j].name,"score":h.score,
            "detail":format!("{} · {}",h.line(),lead.reason)})
        }).collect();
        let happy = birds.iter().filter(|(_, h)| h.score >= 65).count();
        let detail = if rows.is_empty() {
            "Meet a bird to learn what it needs.".to_string()
        } else {
            format!(
                "{happy} of {} happy or thriving. Tap a bird to see what would help.",
                rows.len()
            )
        };
        json!({"title":"Happiness","rows":rows,"detail":detail,"back":"book"})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn happiness_is_an_honest_sum_and_a_second_landing_can_help() {
        let mut cast = crate::tests::cast();
        let mut t = cast.remove(2);
        t.food = vec!["fruit".to_string()];
        let cast = [t];
        let mut w = World::new(1, &cast);
        assert!(w.happiness(0, &cast).is_none());
        w.birds[0].first = Some(0);
        let start = w.clone();
        let mut scores = vec![];
        for site in [CENTER - 4, CENTER + 4] {
            let h = w.happiness(0, &cast).unwrap();
            assert_eq!(
                h.score,
                50 + h.feelings.iter().map(|f| f.points).sum::<i32>()
            );
            scores.push(h.score);
            assert!(w.apply(
                Input {
                    site,
                    tool: Tool::Plant,
                    x: 0,
                    y: 0,
                    at: 1000
                },
                &cast
            ))
        }
        scores.push(w.happiness(0, &cast).unwrap().score);
        assert!(scores[0] < scores[1] && scores[1] < scores[2], "{scores:?}");
        let before = w.clone();
        assert_eq!(w.panel("mood/0", &cast)["score"], scores[2]);
        assert_eq!(w.panel("happiness", &cast)["rows"][0]["score"], scores[2]);
        assert_eq!(before, w);
        assert_eq!(start.happiness(0, &cast).unwrap().score, scores[0]);
    }
}
