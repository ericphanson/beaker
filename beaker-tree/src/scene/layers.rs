//! An overlay is another view of the same fields that the birds use.
use super::*;

pub(super) fn step(s: &Site, lens: &str) -> i32 {
    match lens {
        "Light" => {
            if s.light < 4 {
                0
            } else if s.light < 10 {
                1
            } else {
                2
            }
        }
        "Water" => {
            if s.depth > 36 {
                3
            } else if s.depth > 0 {
                2
            } else if s.wet >= 4 {
                1
            } else {
                0
            }
        }
        "Food" => {
            if s.stock == 0 || s.kind.offer().food.is_empty() {
                0
            } else if s.stock <= 2 {
                1
            } else {
                2
            }
        }
        "Noise" => {
            if s.noise >= 3 {
                2
            } else if s.noise > 0 {
                1
            } else {
                0
            }
        }
        "Cover" => {
            if s.cover >= 5 {
                2
            } else if s.cover >= 2 {
                1
            } else {
                0
            }
        }
        _ => 0,
    }
}
pub fn words(lens: &str) -> &'static [&'static str] {
    match lens {
        "Light" => &["Deep shade", "Dappled", "Full sun"],
        "Water" => &["Dry", "Damp", "Shallow", "Deep"],
        "Noise" => &["Quiet", "Rustling", "Loud"],
        "Food" => &["Empty", "A little", "Plenty"],
        "Cover" => &["Open", "Sheltered", "Dense"],
        "Flights" => &["Landing", "Feeding", "Blocked"],
        "Bird" => &["Perch", "Food", "Nest"],
        _ => &[],
    }
}
impl World {
    pub(crate) fn layer_marks(
        &self,
        lens: &str,
        bird: Option<usize>,
        cast: &[Trait],
    ) -> Vec<Value> {
        if lens == "Flights" {
            return self.flight_marks();
        }
        if lens == "Bird" {
            return bird
                .filter(|&j| j < cast.len())
                .map(|j| self.bird_marks(j, cast))
                .unwrap_or_default();
        }
        let mut marks = vec![];
        if lens == "Noise" {
            for i in self.birds.iter().filter_map(|b| b.home) {
                let (x, y) = self.point(i);
                let n = if self.sites[i].kind == Fork { 3 } else { 1 };
                marks.push(json!({"kind":"source","i":i,"x":x,"y":y,"n":n,"r":260,"step":0}))
            }
        }
        if lens == "Light" {
            for (i, s) in self
                .sites
                .iter()
                .enumerate()
                .filter(|(i, s)| self.open(*i) && s.radius > 0)
            {
                marks.push(
                    json!({"kind":"shadow","i":i,"x":s.shade_x,"y":s.shade_y,"r":s.radius,
                    "v":self.sites[self.ground(s.shade_x)].y,"step":0}),
                );
            }
        }
        for (i, s) in self.sites.iter().enumerate().filter(|(i, _)| self.open(*i)) {
            let (x, y) = self.point(i);
            let z = step(s, lens);
            let k = match lens {
                "Light" => "light",
                "Noise" => "noise",
                "Water" if i < BANK => {
                    marks.push(
                        json!({"kind":"water","i":i,"x":s.x,"y":s.y,"v":s.tide,"step":z,"r":42}),
                    );
                    continue;
                }
                "Food" if z == 0 => "empty",
                "Food" => s.kind.offer().food[0],
                "Cover" => "cover",
                _ => continue,
            };
            let r = if i < BANK {
                42
            } else {
                s.radius.clamp(48, 100)
            };
            marks.push(json!({"kind":k,"x":x,"y":y,"r":r,"i":i,"n":s.stock,"step":z}))
        }
        marks
    }

    pub(crate) fn reading(
        &self,
        lens: &str,
        i: usize,
        bird: Option<usize>,
        cast: &[Trait],
    ) -> String {
        let s = &self.sites[i];
        let (x, y) = self.point(i);
        let tag = words(lens)
            .get(step(s, lens) as usize)
            .copied()
            .unwrap_or("");
        let origin = |j: usize| self.sites[j].kind.offer().name.to_lowercase();
        match lens {
            "Light" => {
                let mut leaves = self.sites.iter().enumerate().filter(|(j, q)| {
                    *j != i
                        && self.open(*j)
                        && q.radius > 0
                        && q.shade_y - y > 48
                        && (q.shade_x - x).abs() < q.radius + 26
                });
                match (leaves.next(), leaves.next()) {
                    (None, _) => "Full sun. No leaves above block the light here.".into(),
                    (Some((a, _)), None) => {
                        format!("{tag}. The {} above cuts the light here.", origin(a))
                    }
                    (Some((a, _)), Some((b, _))) if origin(a) == origin(b) => {
                        format!("{tag}. Several layers of leaves overlap here.")
                    }
                    (Some((a, _)), Some((b, _))) => format!(
                        "{tag}. The {} and the {} overlap above.",
                        origin(a),
                        origin(b)
                    ),
                }
            }
            "Water" => match step(s, lens) {
                3 => "Deep water. Fish gather here. Waders need a shallower edge.".into(),
                2 => "Shallow water. Water insects feed waders here.".into(),
                1 if s.light < 4 => "Damp ground. The shade slows drying in a drought.".into(),
                1 => "Damp ground near the waterline. Seeds can take root here.".into(),
                _ => "Dry ground. Dig closer to the waterline to help seeds take root.".into(),
            },
            "Food" => {
                let meals = s
                    .kind
                    .offer()
                    .food
                    .iter()
                    .map(|m| margin::food(m))
                    .collect::<Vec<_>>()
                    .join(", ");
                if meals.is_empty() {
                    format!("Empty. No food grows on {}.", self.place(i))
                } else if s.stock == 0 {
                    format!("Empty. Look here for {meals} when food returns.")
                } else {
                    format!("{tag} · {meals} on {}.", self.place(i))
                }
            }
            "Cover" => {
                let nearby = self.sites.iter().enumerate().find(|(j, q)| {
                    i != *j
                        && self.open(*j)
                        && q.radius > 0
                        && (q.shade_x - x).abs() < q.radius + 95
                        && (q.shade_y - y).abs() < q.radius + 95
                });
                if let Some((j, _)) = nearby {
                    format!("{tag}. The nearby {} gives small birds cover.", origin(j))
                } else if s.cover > 0 {
                    format!("{tag}. The {} provides its own shelter.", origin(i))
                } else {
                    "Open. A clear approach leaves little shelter.".into()
                }
            }
            "Noise" => {
                let source = self
                    .birds
                    .iter()
                    .enumerate()
                    .filter_map(|(j, b)| b.home.map(|h| (j, h)))
                    .filter(|&(_, h)| i != h && dist((x, y), self.point(h)) < 260)
                    .max_by_key(|&(_, h)| self.sites[h].kind == Fork);
                match source {
                    Some((j, _)) => format!("{tag}. The {} nests nearby.", cast[j].in_sentence()),
                    None if self.birds.iter().any(|b| b.home == Some(i)) => {
                        "Quiet here. This nest makes noise for its neighbors.".into()
                    }
                    None => "Quiet. No other nests are close enough to disturb this place.".into(),
                }
            }
            "Flights" => self.flight_reason(i, cast),
            "Bird" if bird.is_some_and(|j| j < cast.len()) => {
                self.bird_reason(bird.unwrap(), i, cast)
            }
            _ => String::new(),
        }
    }

    pub(crate) fn inspect_layer(
        &self,
        g: &Gesture,
        lens: &str,
        bird: Option<usize>,
        cast: &[Trait],
    ) -> Value {
        let [x, y] = g.start.map(|v| v.clamp(-9000, 9000));
        let p = (x, y);
        let radius = g.radius.clamp(35, 145);
        let place = if lens == "Water" {
            let i = self.ground(x);
            (self.open(i) && y < self.sites[i].y.max(self.sites[i].tide) + radius + 50).then_some(i)
        } else {
            (0..self.sites.len())
                .filter(|&i| self.open(i) && dist(self.point(i), p) < radius)
                .min_by_key(|&i| dist(self.point(i), p))
                .or_else(|| self.branch_at(p, radius).map(|a| a.0))
        };
        match place {
            Some(i) => {
                json!({"key":format!("site/{i}"),"message":self.reading(lens,i,bird,cast),"mark":i,"step":step(&self.sites[i],lens)})
            }
            None => {
                json!({"key":"","message": if lens=="Water" {"Tap the bank to read the water depth."}else{"Tap a branch or the shore to read this layer."}})
            }
        }
    }
}
