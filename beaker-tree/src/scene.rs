//! A print at one thirtieth of a second. Only presentation uses fractional units.
//! A front end can copy this display list without knowing any bird or tree rules.
use super::*;
mod canopy;
mod economy;
mod layers;
pub use layers::words;
mod perch;
mod spring;
use serde_json::{json, Value};
pub use spring::Reading;
use std::collections::BTreeMap;
use Kind::*;

#[derive(Deserialize, Default)]
pub struct Move {
    pub duration: f32,
    pub fps: f32,
    #[serde(default)]
    pub way: Vec<[f32; 2]>,
}
#[derive(Deserialize)]
pub struct Art {
    pub faces: String,
    #[serde(rename = "pixelsPerCm")]
    pub calibration: Option<f32>,
    pub moves: BTreeMap<String, Move>,
    pub gap: Option<Gap>,
    pub cut: Option<[[f32; 2]; 2]>,
}
#[derive(Deserialize)]
pub struct Gap {
    pub line: [[f32; 2]; 2],
    pub wide: f32,
}
#[derive(Serialize, Default)]
pub struct Item {
    pub name: &'static str,
    pub x: f32,
    pub y: f32,
    pub size: f32,
    pub ax: f32,
    pub ay: f32,
    pub turn: f32,
    pub flip: bool,
    pub opacity: f32,
    pub layer: i32,
    pub near: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub grain: Option<&'static str>,
    pub wet: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bird: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub motion: Option<&'static str>,
    pub phase: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end: Option<[f32; 2]>,
    pub tip: f32,
    pub bend: f32,
}
impl Item {
    fn at(name: &'static str, x: f32, y: f32, size: f32) -> Self {
        Self {
            name,
            x,
            y,
            size,
            ax: 0.5,
            ay: 1.,
            near: 1.,
            opacity: 1.,
            ..Default::default()
        }
    }
    fn anchor(mut self, x: f32, y: f32) -> Self {
        self.ax = x;
        self.ay = y;
        self
    }
    fn turn(mut self, turn: f32, flip: bool) -> Self {
        self.turn = turn;
        self.flip = flip;
        self
    }
    fn fade(mut self, n: f32) -> Self {
        self.opacity = n;
        self
    }
    fn layer(mut self, n: i32) -> Self {
        self.layer = n;
        self
    }
    fn wood(x: f32, y: f32, u: f32, v: f32, size: f32, tip: f32, bend: f32) -> Self {
        Self {
            end: Some([u, v]),
            grain: Some(if size > 50. {
                "bark-mossy"
            } else if size > 28. {
                "bark-dead"
            } else {
                "bark-oak"
            }),
            tip,
            bend,
            ..Self::at("wood", x, y, size)
        }
    }
}
#[derive(Serialize)]
pub struct Air {
    drops: usize,
    slant: f32,
    flakes: bool,
    mist: f32,
}
#[derive(Serialize)]
pub struct Frame {
    pub air: Air,
    pub items: Vec<Item>,
    pub sky: Vec<(&'static str, f32)>,
    pub terrain: Vec<[i32; 3]>,
    pub frame: u32,
    pub season: u32,
    pub weather: Weather,
    pub night: f32,
    pub amber: f32,
    pub overlay: Vec<Value>,
    pub lens: String,
    pub routes: Vec<[i32; 5]>,
    pub preview: Option<[i32; 3]>,
}
#[derive(Deserialize, Default)]
pub struct Options {
    #[serde(default)]
    pub fraction: f32,
    #[serde(default)]
    pub lens: String,
    pub bird: Option<usize>,
    pub mark: Option<usize>,
    pub follow: Option<usize>,
    #[serde(default)]
    pub review: bool,
    #[serde(default)]
    pub progress: u32,
    pub edit: Option<Input>,
}
fn ease(t: f32) -> f32 {
    let n = t.clamp(0., 1.);
    n * n * (3. - 2. * n)
}
fn wave(t: u32, period: u32) -> f32 {
    let x = (t % period) as f32 / period as f32;
    1. - 2. * ease((2. * x - 1.).abs())
}
fn mix(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
fn wind(time: u32, x: i32) -> f32 {
    let t = time + (5000 - x) as u32 / 7;
    wave(t, 131) * 0.58 + wave(t, 61) * 0.17 + wave(t, 247) * 0.59
}
fn sprig(s: &Site, t: u32) -> (f32, f32, f32) {
    let turn = wind(t, s.x);
    (
        turn * widen(s) * 0.004,
        turn * s.facing() as f32 * widen(s) * 0.006,
        turn,
    )
}
fn widen(s: &Site) -> f32 {
    s.width() as f32
}
fn angle(s: &Site) -> f32 {
    if s.facing() < 0 {
        -1.
    } else {
        1.
    }
}
impl World {
    fn limb(&self, i: usize, out: &mut Vec<Item>) {
        let s = &self.sites[i];
        let (a, b) = (s.base.0 as f32, s.base.1 as f32);
        let (x, y) = (s.x as f32, s.y as f32);
        let d = angle(s);
        // A tree keeps the same paper cut and inclination as it grows.
        // Leave the principal perching sprig aligned with point().
        let variant = dice(self.seed, s.planted, i as u32);
        let lean = ((variant % 41) as f32 - 20.) * d;
        let spread = 0.80 + (variant / 41 % 39) as f32 * 0.01;
        let t = self.frame;
        let (_, _, turn) = sprig(s, t);
        let thick = s.thick as f32;
        let top = (thick * if s.trunk { 1.03 } else { 0.76 }).max(10.);
        let size = thick * if s.trunk { 1.45 } else { 1.21 };
        if s.trunk {
            let original = i == BANK;
            let facing = !original && variant & 1 == 1;
            let side = if facing { -1. } else { 1. };
            let scale = if original { 1. } else { spread * 0.81 };
            let mut base = Item::at(
                "trunk-mossy",
                a - 4. * side,
                b - 31.,
                (size * 1.64 * scale).clamp(78., 265.),
            )
            .anchor(0.35, 1.)
            .turn(0., facing);
            let leader = self.sites[BANK..]
                .iter()
                .filter(|v| v.parent == Some(i) && v.kind != Snag && (v.x - s.x).abs() < 135)
                .map(|v| v.y - s.y)
                .max()
                .unwrap_or(0)
                .max(0);
            base.height =
                Some((y - b + 43.) * 1.55 + (leader as f32).min((thick - 62.).max(0.) * 2.35));
            if original || variant % 3 == 0 {
                out.push(base.layer(1))
            }
            let mut foot = Item::at(
                "beech-foot",
                a + 10. * side,
                b - 18.,
                (size * 3.3 * scale).clamp(127., 470.),
            )
            .anchor(0.67, 0.87)
            .turn(0., facing);
            foot.height = Some(
                (y - b)
                    * if original {
                        0.99 + (thick - 62.).max(0.) * 0.003
                    } else {
                        1.19 * spread
                    },
            );
            out.push(foot.layer(1));
            out.push(
                Item::at("grass", a + 8., b - 28., 111.)
                    .turn(turn, false)
                    .layer(6),
            );
            out.push(
                Item::at("fern", a - 35. * side, b - 8., 42. * spread)
                    .turn(-16. * side + turn, facing)
                    .layer(6),
            );
        }
        let foot = if s.trunk {
            (size * 0.51 - 17.).max(0.)
        } else {
            0.
        };
        let mut limb = Item::wood(a, b + foot, x, y, size, top, s.bend as f32).layer(0);
        if size > 50. && (!s.trunk || i != BANK) && (s.wet < 5 || variant % 3 != 0) {
            limb.grain = Some(if variant & 2 == 0 {
                "bark-dead"
            } else {
                "bark-oak"
            });
        }
        out.push(limb);
        if !s.trunk {
            let mut collar = Item::at("collar", a, b, (size * 1.95).clamp(27., 92.))
                .anchor(0.5, 0.5)
                .turn(-(y - b).atan2(x - a).to_degrees(), d < 0.);
            collar.height = Some(size * 1.65);
            out.push(collar.layer(0));
        }
        if s.kind == Snag && s.hole == 0 {
            let (u, v) = s.wood(800);
            let tilt = (x - u as f32).atan2(y - v as f32).to_degrees();
            let mut end = Item::at("stump", x, y, top * 1.50)
                .anchor(0.52, 0.37)
                .turn(tilt, false);
            end.height = Some(top * 1.42);
            out.push(end.layer(0));
        }
        self.foliage(i, out, variant, lean, spread, turn);
        if let Some(spur) = self.fruit_spur(i) {
            let [a, b] = spur.end.unwrap();
            let width = spur.size;
            out.push(spur);
            out.push(
                Item::at("collar", x, y, width * 1.72)
                    .anchor(0.5, 0.5)
                    .turn(-48. * d, d < 0.)
                    .layer(4),
            );
            out.push(
                Item::at("collar", a, b, width * 1.35)
                    .anchor(0.5, 0.5)
                    .turn(15. * d, d < 0.)
                    .layer(4),
            );
            out.push(
                Item::at("protium", a, b, 99.)
                    .anchor(0.79, 0.988)
                    .turn((18. + turn) * d, d < 0.)
                    .layer(4),
            );
        }
        if s.hole == 2 {
            out.push(perch::rim(s, "hollow").layer(3));
            out.push(perch::rim(s, "hollow-front").layer(4));
        } else if s.hole > 0 {
            let mut hole = Item::at("hollow", x, y, (thick * 1.6).clamp(38., 64.))
                .anchor(0.56, 0.49)
                .turn(lean, variant & 1 == 1);
            if let Some(at) = s.deep_at() {
                hole.size *=
                    0.74 + 0.51 * ease(1. - at.saturating_sub(self.frame) as f32 / DEEP as f32);
            }
            hole.height = Some(hole.size * 1.25);
            out.push(hole.layer(3));
        }
    }
    fn shore(&self, i: usize, out: &mut Vec<Item>) {
        let s = &self.sites[i];
        let (x, y) = (s.x as f32, s.y as f32);
        let r = dice(self.seed, 16, i as u32);
        let flip = r & 1 == 1;
        let turn = wind(self.frame, s.x);
        if s.carrier.is_some() {
            let grown = s.growth as f32 / ROOTED as f32;
            out.push(
                Item::at("manzanita", x, y - 4., 76. + 212. * grown)
                    .anchor(0.52, 0.97)
                    .turn(turn, flip)
                    .layer(1),
            );
        }
        let stage = if s.planted == 0 {
            1.
        } else {
            0.4 + 0.6 * ease((self.frame - s.planted) as f32 / 150.)
        };
        match s.kind {
            Log => {
                out.push(Item::at("log", x, y - 8., 151.).anchor(0.5, 0.82).layer(3));
                if s.age > 24 {
                    out.push(Item::at("mushrooms", x - 40., y - 6., 48.).layer(6))
                }
            }
            Reeds => {
                out.push(
                    Item::at("reeds", x, s.tide as f32 - 8., 127. * stage)
                        .turn(turn, flip)
                        .layer(3),
                );
                out.push(
                    Item::at("iris", x + 27., s.tide as f32 - 6., 42. * stage)
                        .turn(-5. + turn, !flip)
                        .layer(6),
                );
            }
            Meadow | Thicket => self.undergrowth(i, out, stage, r, turn),
            Pool | Shallows => {
                if s.depth > 36 && s.stock > 0 {
                    for k in 0..s.stock.min(2) {
                        let time = self.frame + i as u32 * 37 + u32::from(k) * 96;
                        let turn = wave(time, 145);
                        let depth = 13. + k as f32 * 11. + 3. * wave(time, 82);
                        let mut fish = Item::at(
                            "minnow",
                            x + 19. * turn,
                            s.tide as f32 - depth,
                            34. - k as f32 * 6.,
                        )
                        .anchor(0.5, 0.5)
                        .turn(wave(time, 94) * 7., time % 145 < 72)
                        .fade(0.72)
                        .layer(1);
                        fish.height = Some(7.);
                        fish.size *= 1. - 0.67 * turn.abs().powi(10);
                        out.push(fish)
                    }
                }
                if r % 2 == 0 {
                    out.push(
                        Item::at("lilies", x + turn * 3., s.tide as f32 - 4., 69.)
                            .turn(0., flip)
                            .layer(6),
                    )
                }
            }
            _ => {
                if i != CENTER && r % 3 == 0 {
                    out.push(
                        Item::at("rock", x, y - 16., 86. + (r % 60) as f32)
                            .turn(-4., flip)
                            .layer(1),
                    );
                }
            }
        }
    }
    fn body(&self, j: usize, t: &Trait, art: &Art, fraction: f32) -> Option<Item> {
        let b = &self.birds[j];
        let i = b.seat?;
        let s = &self.sites[i];
        let (x, y) = self.point(i);
        let mut x = x as f32;
        let mut y = y as f32;
        let a = ((self.frame - b.since) as f32 + fraction) / SECOND as f32;
        let left = ((b.until - self.frame) as f32 - fraction) / SECOND as f32;
        let near = if t.level == "sky" {
            0.34
        } else if i < BANK {
            0.67
        } else {
            1.
        };
        let size = art
            .calibration
            .map(|px| 320. / px * 5.15 * near)
            .unwrap_or(128.)
            .clamp(38., if i < BANK { 184. } else { 195. });
        let mut p = Item::at("bird", x, y, size).layer(5);
        p.bird = Some(j);
        p.near = near;
        let sign = if i < BANK {
            if x > 0. {
                1.
            } else {
                -1.
            }
        } else {
            angle(s)
        };
        let facing = if t.guild == "climb" {
            if s.x > s.base.0 {
                -1.
            } else {
                1.
            }
        } else {
            -sign
        };
        p.flip = (art.faces == "right") != (facing > 0.);
        let span = |key: &str| art.moves.get(key).map(|k| k.duration).unwrap_or(0.6);
        let (motion, phase);
        if t.level == "sky" {
            let part = a / (a + left);
            p.x = x + sign * (1. - part * 2.) * 820.;
            p.y = y + 230. + 130. * wave(self.frame + 83 * j as u32, 640);
            motion = "fly";
            phase = a;
            p.opacity = ease(a * 2.) * ease(left * 2.);
        } else {
            let (dx, dy, _) = sprig(s, self.frame);
            x += dx;
            y += dy;
            if t.guild == "climb" {
                x += sign * s.thick as f32 * 0.4;
                y -= 15.
            }
            if t.night && t.guild == "hunt" {
                y -= 18.
            }
            if matches!(s.kind, Pool | Shallows | Reeds)
                && matches!(t.guild.as_str(), "walk" | "wade")
            {
                y = s.tide as f32 - 8.;
                p.wet = true;
            }
            if s.kind == Meadow && t.guild == "walk" {
                y -= 2.;
            }
            p.x = x;
            p.y = y;
            let landing = span("land");
            let takeoff = span("takeoff");
            if a < landing || left < takeoff {
                let arrive = a < landing;
                motion = if arrive { "land" } else { "takeoff" };
                phase = if arrive { a } else { takeoff - left };
                let f = if arrive {
                    1. - a / landing
                } else {
                    1. - left / takeoff
                };
                if let Some(m) = art.moves.get(motion) {
                    if let Some(q) = m.way.get((phase * m.fps) as usize) {
                        p.x += q[0] * size * if p.flip { -1. } else { 1. };
                        p.y -= q[1] * size;
                    }
                }
                if art.moves.contains_key(motion) {
                    p.x += sign * if arrive { 1. } else { -1. } * f * f * size * 2.4;
                    p.y += size * f * 0.85;
                }
                p.opacity = ease((1. - f) * 1.8);
            } else {
                let elapsed = a - landing;
                let action = if b.reason == Reason::Sleep {
                    "sleep"
                } else if t.guild == "climb" {
                    "drum"
                } else if t.guild == "wade" || t.guild == "walk" {
                    "eat"
                } else {
                    "look_down"
                };
                let extra = match dice(self.seed, b.since, j as u32) % 4 {
                    0 => "fluff",
                    1 => "look_at_us",
                    2 => "preen",
                    _ => "look_up",
                };
                if elapsed < span(action) {
                    motion = action;
                    phase = elapsed;
                } else if elapsed >= 4. && elapsed < 4. + span(extra) {
                    motion = extra;
                    phase = elapsed - 4.;
                } else {
                    motion = "idle";
                    phase = a;
                }
                if art.moves.is_empty() {
                    p.turn = wave(self.frame, 97) * 1.5;
                }
            }
        }
        p.motion = Some(motion);
        p.phase = phase;
        // A bird photographed behind wood can only appear behind the
        // corresponding part of this tree. Sleepers inside holes stay hidden.
        if let Some(gap) = &art.gap {
            return gap.behind(p, self.fruit_spur(i)?);
        }
        if art.cut.is_some() {
            return perch::in_hollow(p, s);
        }
        // Use the two ends of the chosen trip. A wader only leans, a diver
        // returns to its lookout, and a delivery ends at the actual nest.
        let flight = if art.moves.contains_key("fly") {
            Some("fly")
        } else if art.moves.contains_key("dart") {
            Some("dart")
        } else {
            None
        };
        if let Some(fly) = flight.filter(|_| t.level != "sky") {
            let dive = t.guild == "dive" && (2.1..3.68).contains(&a) && b.source != b.seat;
            let delivery = b.reason == Reason::Brood && left < 1.6 && b.home != b.seat;
            let target = if dive {
                b.source
            } else if delivery {
                b.home
            } else {
                None
            };
            if let Some(dest) = target.filter(|&h| self.open(h)) {
                let (u, v) = self.point(dest);
                let u = u as f32;
                let v = v as f32;
                let f = if dive {
                    (a - 2.1) / 1.58
                } else {
                    (1.6 - left) / 1.6
                };
                let back = dive && f >= 0.5;
                let k = if dive { 1. - (f * 2. - 1.).abs() } else { f };
                if dive {
                    // A fishing trip turns back at the surface of the pool.
                    p.x = mix(x, u, ease(k));
                    p.y = mix(y, v, ease(k)) - 28. * k * 4. * (1. - k);
                } else {
                    // Use the ordinary visitor flight for deliveries. Tree coordinates
                    // have y up and the opening spans about a thousand units.
                    let height = 1000.;
                    let flyer = beaker_world::Flyer {
                        size: size / height,
                        half: 0.5,
                        grams: t.mass as f32,
                    };
                    let [across, down] = beaker_world::Flight::between_perches(
                        [x / height, -y / height],
                        [u / height, -v / height],
                        k,
                        flyer,
                    );
                    p.x = across * height;
                    p.y = -down * height;
                }
                let right = (u > x) != back;
                p.flip = (art.faces == "right") != right;
                p.turn = if dive {
                    if back {
                        -24.
                    } else {
                        24.
                    }
                } else {
                    -9.
                } * if right { 1. } else { -1. };
                p.motion = Some(if fly == "dart" && dive {
                    if back {
                        "dart_up"
                    } else {
                        "dart_down"
                    }
                } else {
                    fly
                });
                p.phase = f * 1.6;
                p.opacity = if dive { 1. } else { ease(left * 4.) };
            }
        }
        Some(p)
    }
    pub fn picture(&self, cast: &[Trait], art: &[Art], o: &Options) -> Frame {
        let hr = (self.frame % DAY) as f32 / 90.;
        let night = ease((hr - 12.) / 2.5) * ease((24. - hr) / 2.1);
        let amber = (1. - ease((hr - 12.).abs() / 2.9))
            .max(1. - ease(hr / 2.6))
            .max(1. - ease((24. - hr) / 2.4));
        let sky = vec![
            ("sea", 1.),
            ("clouds", 0.46 - amber * 0.24),
            ("dusk", 0.34 * amber),
            ("sunset", 0.44 * amber),
            ("night", night * 0.93),
        ];
        let mut out = vec![];
        let mut terrain = vec![];
        let overlay = if o.lens.is_empty() {
            vec![]
        } else {
            self.layer_marks(&o.lens, o.bird, cast)
        };
        let mut routes = vec![];
        for (i, s) in self.sites.iter().enumerate() {
            if !self.open(i) {
                continue;
            }
            let (x, y) = self.point(i);
            if i < BANK {
                terrain.push([s.x, s.y, s.tide]);
                self.shore(i, &mut out)
            } else {
                self.limb(i, &mut out)
            }

            self.gifts(i, &mut out);
            if i >= BANK && self.season() == 2 && s.radius > 0 && i % 4 == 0 {
                let drift = (self.frame + i as u32 * 47) % 276;
                let t = drift as f32 / 276.;
                let turn = wave(self.frame + i as u32, 75);
                let mut leaf = Item::at(
                    "maple",
                    x as f32 + turn * 27. - t * 89.,
                    y as f32 * (1. - t) + 15.,
                    28.,
                )
                .turn(turn * 78., false)
                .fade(ease(t * 8.) * ease((1. - t) * 6.))
                .layer(6);
                leaf.height = Some(7. + 16. * turn.abs());
                out.push(leaf);
            }
            if o.edit.is_some() && o.mark == Some(i) && i >= BANK {
                let dx = if x > 0 { 232 } else { -232 };
                routes.push([x + dx, y + 87, x, y, if s.lane >= 4 { 1 } else { 0 }]);
            }
        }
        for (j, b) in self.birds.iter().enumerate() {
            if let Some(h) = b.home {
                let (x, y) = self.point(h);
                if !matches!(cast[j].nest.as_str(), "burrow" | "hole" | "largeHole") {
                    out.push(
                        Item::at(
                            "nest",
                            x as f32,
                            y as f32 - 4.,
                            if cast[j].mass > 250 { 106. } else { 64. },
                        )
                        .anchor(0.53, 0.81)
                        .layer(4),
                    )
                }
            }
            if let Some(m) = art.get(j) {
                if let Some(p) = self
                    .body(j, &cast[j], m, o.fraction.clamp(0., 0.999))
                    .filter(|_| o.follow != Some(j))
                {
                    out.push(p)
                }
            }
            if o.edit.is_some() && o.lens.is_empty() {
                if let (Some(a), Some(b)) = (b.seat, b.source.filter(|q| Some(*q) != b.seat)) {
                    let p = self.point(a);
                    let q = self.point(b);
                    routes.push([p.0, p.1, q.0, q.1, 1]);
                }
                if let (Some(a), Some(z)) = (
                    b.target.filter(|&a| self.open(a) && b.wait > 0),
                    b.blocked.filter(|&a| self.open(a)),
                ) {
                    let p = self.point(a);
                    let q = self.point(z);
                    routes.push([p.0, p.1, q.0, q.1, 0]);
                }
            }
        }
        self.miss(&mut out, &mut routes, art, o);
        out.sort_by_key(|p| p.layer);
        let preview = o.mark.filter(|&i| self.open(i)).map(|i| {
            let p = self.point(i);
            [p.0, p.1, 1]
        });
        let (drops, slant, mist) = match self.weather {
            Weather::Storm => (380, 0.19, 0.18),
            Weather::Rain => (190, 0.085, 0.11),
            Weather::Frost => (130, 0.02, 0.19),
            _ => (0, 0., 0.),
        };
        Frame {
            air: Air {
                drops,
                slant,
                flakes: self.weather == Weather::Frost,
                mist,
            },
            items: out,
            terrain,
            sky,
            night,
            amber,
            frame: self.frame,
            weather: self.weather,
            season: self.season(),
            routes,
            overlay,
            lens: o.lens.clone(),
            preview,
        }
    }
}
#[derive(Deserialize)]
pub struct Gesture {
    pub start: [i32; 2],
    pub end: [i32; 2],
    pub radius: i32,
    pub tool: Option<Tool>,
    #[serde(default)]
    pub lens: String,
    pub bird: Option<usize>,
}
impl World {
    // Tool handles are positions, not another habitat overlay.
    pub fn handles(&self, tool: Tool) -> Vec<(i32, i32)> {
        self.sites
            .iter()
            .enumerate()
            .filter(|(i, s)| {
                self.open(*i)
                    && if tool == Tool::Grow {
                        *i >= BANK && s.kind != Snag
                    } else {
                        self.price(Input {
                            tool,
                            site: *i,
                            at: 1000,
                            x: 0,
                            y: 0,
                        })
                        .is_ok()
                    }
            })
            .map(|(i, s)| if i < BANK { self.point(i) } else { s.wood(940) })
            .collect()
    }
    fn branch_at(&self, q: (i32, i32), radius: i32) -> Option<(usize, i32)> {
        let mut best = radius.clamp(30, 110);
        let mut hit = None;
        for (i, s) in self.sites.iter().enumerate().skip(BANK) {
            if s.kind == Empty {
                continue;
            }
            let at = s.project(q.0, q.1);
            let d = dist(q, s.wood(at)).min(dist(q, self.point(i)));
            if d < best {
                best = d;
                hit = Some((i, at))
            }
        }
        hit.or_else(|| {
            (BANK..self.sites.len())
                .filter(|&i| self.open(i))
                .find(|&i| {
                    let s = self.sites[i];
                    dist(q, (s.shade_x, s.shade_y)) < s.radius + 36
                })
                .map(|i| (i, 1000))
        })
    }
    pub fn gesture(&self, g: Gesture, cast: &[Trait], art: &[Art]) -> Value {
        let [x, y] = g.start.map(|v| v.clamp(-9000, 9000));
        let [mut u, mut v] = g.end.map(|v| v.clamp(-9000, 9000));
        let d = g.radius.clamp(22, 105);
        let branch = if g.tool == Some(Tool::Grow) && (x, y) == (u, v) {
            // A single point in the sky grows from nearby living wood.
            self.sites
                .iter()
                .enumerate()
                .skip(BANK)
                .filter(|(_, s)| !matches!(s.kind, Snag | Empty))
                .map(|(i, s)| {
                    let k = s.project(x, y);
                    (i, k, dist((x, y), s.wood(k)))
                })
                .filter(|a| (90..=360).contains(&a.2))
                .min_by_key(|a| a.2)
                .map(|a| (a.0, a.1))
        } else {
            self.branch_at((x, y), d)
        };
        let shore = self.ground(x);
        let Some(tool) = g.tool else {
            if !g.lens.is_empty() {
                return self.inspect_layer(&g, &g.lens, g.bird, cast);
            }
            for (j, m) in art.iter().enumerate().take(cast.len()).rev() {
                if let Some(p) = self.body(j, &cast[j], m, 0.) {
                    if dist((x, y), (p.x as i32, (p.y + p.size * 0.33) as i32))
                        < d.max((p.size * 0.51) as i32)
                    {
                        return json!({"key":format!("bird/{j}")});
                    }
                }
            }
            if let Some((i, _)) = branch {
                return json!({"key":format!("site/{i}")});
            }
            if y < 140 && self.open(shore) {
                return json!({"key":format!("site/{shore}")});
            }
            return json!({"key":""});
        };
        let (site, at) = match tool {
            Tool::Grow => {
                if let Some((i, k)) = branch {
                    (i, k)
                } else {
                    return json!({"message":"Begin on a branch and draw into the sky."});
                }
            }
            Tool::Dig | Tool::Raise => (self.ground(u), 1000),
            _ => branch.unwrap_or((shore, 1000)),
        };
        let s = &self.sites[site];
        let start = s.wood(at);
        if tool == Tool::Grow {
            let side = (self.reach + 2) * 84;
            u = u.clamp(-side, side);
            v = v.clamp(96, self.ceiling());
            let length = dist(start, (u, v));
            if length > 360 {
                u = start.0 + (u - start.0) * 358 / length;
                v = start.1 + (v - start.1) * 358 / length;
            }
        } else if site < BANK && v > s.y + 165 {
            return json!({"message":match tool{
                Tool::Cut=>"Touch a branch to cut it, or a plant to clear it.",
                Tool::Plant=>"Choose a leafy branch or open soil.",
                _=>"Choose a spot on the shore."
            }});
        }
        let input = Input {
            tool,
            site,
            x: u,
            y: v,
            at,
        };
        let pin = if tool == Tool::Grow {
            (u, v)
        } else if site < BANK {
            self.point(site)
        } else {
            start
        };
        match self.price(input) {
            Err(message) => json!({"message":message,"pin":pin}),
            Ok(price) if price > self.sap => {
                json!({"cost":price,"pin":pin,"message":format!("{} sap short. Let leaves make more.",price-self.sap)})
            }
            Ok(price) => {
                let mut next = self.clone();
                next.apply(input, cast);
                let focus = if next.limb_count() > self.limb_count() {
                    (BANK..next.sites.len())
                        .find(|&i| !self.open(i) && next.open(i))
                        .unwrap_or(site)
                } else {
                    site
                };
                let n = next.sites[focus];
                let before = self.limb_count();
                let after = next.limb_count();
                let text = match tool {
                    Tool::Grow => n.kind.offer().name.to_owned(),
                    Tool::Cut if before == after + 1 => "One limb will come down.".into(),
                    Tool::Cut if before > after => {
                        format!("{} limbs will come down.", before - after)
                    }
                    Tool::Cut if site >= BANK => "A snag will take its place.".into(),
                    Tool::Plant if price == 26 => "A new tree will take root.".into(),
                    _ => n.kind.offer().name.to_owned(),
                };
                let hint = next.prospect(cast, focus);
                let lost = self
                    .birds
                    .iter()
                    .zip(&next.birds)
                    .filter(|(p, q)| p.home.is_some() && q.home.is_none())
                    .count();
                let message = if lost > 0 {
                    format!(
                        "{} · {} {}",
                        text,
                        lost,
                        if lost == 1 {
                            "nest at risk"
                        } else {
                            "nests at risk"
                        }
                    )
                } else if let Some(j) = hint.filter(|_| price > 0 && price != 26) {
                    format!(
                        "{} · {} sap · {} may visit.",
                        n.kind.offer().name,
                        price,
                        cast[j].name
                    )
                } else if price > 0 {
                    format!("{text} · {price} sap")
                } else {
                    text.clone()
                };
                let label = match tool {
                    Tool::Grow => layers::words("Light")[layers::step(&n, "Light") as usize],
                    Tool::Dig | Tool::Raise => {
                        layers::words("Water")[layers::step(&n, "Water") as usize]
                    }
                    Tool::Plant if price == 26 => "New tree",
                    Tool::Plant => n.kind.offer().name,
                    Tool::Cut if lost > 0 => "Nest at risk",
                    Tool::Cut if before > after => "Remove",
                    Tool::Cut if site >= BANK => "Leave snag",
                    Tool::Cut => "Clear",
                };
                let sap_path = (tool == Tool::Grow).then(|| {
                    let mut path: Vec<_> = (0..=8).map(|k| s.wood(at * k / 8)).collect();
                    path.extend((1..=8).map(|k| n.wood(125 * k)));
                    path
                });
                json!({"input":input,"message":message,"mark":focus,"cost":price,"pin":pin,"risk":lost,"result":text,"path":sap_path,"label":label.to_lowercase()})
            }
        }
    }
    pub fn portrait(&self, cast: &[Trait], art: &[Art], aspect: f32, bird: Option<usize>) -> Value {
        let Some(p) = bird.and_then(|j| self.body(j, &cast[j], &art[j], 0.)) else {
            return self.camera(aspect, "fit");
        };
        let width = (p.size * 2.15).max(325.);
        let height = (p.size * 2.20).max(350.);
        let span = height.max(width / aspect.clamp(0.25, 4.0));
        json!({"x":p.x+if p.flip { -15. } else {15.}, "y":p.y+0.29*p.size,"span":span})
    }

    pub fn camera(&self, aspect: f32, focus: &str) -> Value {
        let aspect = aspect.clamp(0.25, 4.);
        let (x, y, span);
        let n = focus
            .split_once('/')
            .and_then(|(_, v)| v.parse::<usize>().ok());
        if focus.starts_with("trace/") {
            if let Some(f) = n
                .and_then(|j| self.birds.get(j))
                .and_then(|b| b.missed.as_ref())
            {
                let (a, b) = f.from;
                let (u, v) = f.to;
                let x = (a + u) / 2;
                let y = (b + v) / 2 + 48;
                let span =
                    (v.abs_diff(b) as f32 + 360.).max((u.abs_diff(a) as f32 + 265.) / aspect);
                return json!({"x":x,"y":y,"span":span});
            }
        }
        let site = if focus.starts_with("bird/") {
            n.and_then(|i| self.birds.get(i))
                .and_then(|b| b.seat.or(b.last))
        } else {
            n
        };
        if let Some(i) = site.filter(|&i| self.open(i)) {
            let p = self.point(i);
            x = p.0 as f32;
            y = p.1 as f32 + 45.;
            span = if i < BANK { 440. } else { 355. };
        } else if focus == "opening" {
            let p = self.point(BANK + 1);
            x = p.0 as f32 - 36.;
            y = p.1 as f32 + 14.;
            span = if aspect > 1. { 338. } else { 407. }
        } else if focus == "shore" {
            x = -180.;
            y = 126.;
            span = 540.
        } else {
            let mut lo = -555;
            let mut hi = 555;
            let mut top = 742;
            for s in &self.sites[BANK..] {
                if s.kind != Empty {
                    top = top.max(s.y + s.width() * 69 / 100 + 85);
                    lo = lo.min(s.shade_x - s.radius - 45);
                    hi = hi.max(s.shade_x + s.radius + 45);
                }
            }
            if self.limb_count() > 9 {
                for s in &self.sites[BANK..] {
                    if matches!(s.kind, Empty | Snag) {
                        continue;
                    }
                    let margin = if s.kind == Fork { 440 } else { 480 };
                    top = top.max(s.y + margin + 62);
                    lo = lo.min(s.x - margin);
                    hi = hi.max(s.x + margin);
                }
            }
            x = (lo + hi) as f32 / 2.;
            y = (top - 135) as f32 / 2.;
            let crop = if self.limb_count() > 9 {
                1.03
            } else if aspect < 1. {
                0.77
            } else {
                1.
            };
            span = ((top + 155) as f32).max((hi - lo) as f32 / aspect * crop);
        }
        json!({"x":x,"y":y,"span":span})
    }
}

impl World {
    /// A failed inbound trip or delivery bends away at the first obstruction.
    /// The path is schematic. The tree and occupants are from that very pulse.
    fn miss(&self, out: &mut Vec<Item>, routes: &mut Vec<[i32; 5]>, art: &[Art], o: &Options) {
        let find = |j: usize| {
            self.birds
                .get(j)
                .and_then(|b| b.missed.as_ref())
                .map(|f| (j, f))
        };
        let replay = o.follow.is_some();
        let Some((j, flight)) = o.follow.and_then(find).or_else(|| {
            if self.pulse() % 4 != 0 {
                return None;
            }
            (0..self.birds.len()).filter_map(find).find(|&(j, f)| {
                f.frame + PULSE > self.frame
                    && self.birds[j].seat.is_none()
                    && self.birds[j].wait == 1
            })
        }) else {
            return;
        };
        let (x, y) = flight.from;
        let (u, v) = flight.to;
        let (a, b) = flight.hit;
        let t = if replay {
            (o.progress as f32 / 90.).min(1.)
        } else {
            (self.frame - flight.frame) as f32 / 55.
        };
        let wing = if t < 0.56 {
            ease(t / 0.56)
        } else {
            1. - ease((t - 0.56) / 0.44)
        };
        let end = |m, n| mix(m as f32, n as f32, wing);
        if replay {
            routes.push([x, y, a, b, 0]);
            if flight.to != flight.hit {
                routes.push([a, b, u, v, 0]);
            }
            let progress = ease((t * 1.83).min(1.));
            routes.push([
                x,
                y,
                mix(x as f32, a as f32, progress) as i32,
                mix(y as f32, b as f32, progress) as i32,
                1,
            ]);
        }
        let Some(m) = art.get(j) else { return };
        if m.gap.is_some() || m.cut.is_some() {
            return;
        }
        let motion = if m.moves.contains_key("fly") {
            "fly"
        } else if m.moves.contains_key("dart") {
            "dart"
        } else {
            return;
        };
        if t >= 1. {
            return;
        }
        let right = if t < 0.56 { a > x } else { x > a };
        let size = m
            .calibration
            .map(|px| 320. / px * 4.)
            .unwrap_or(110.)
            .clamp(42., 148.);
        let mut p = Item::at(
            "bird",
            end(x, a),
            end(y, b) + 53. + 40. * wing * (1. - wing),
            size,
        )
        .layer(5);
        p.flip = (m.faces == "right") != right;
        p.bird = Some(j);
        p.motion = Some(motion);
        p.phase = t * 1.8;
        p.turn = if t < 0.56 { 9. } else { -18. } * if right { 1. } else { -1. };
        p.opacity = ease(t * 7.) * ease((1. - t) * 7.);
        out.push(p);
    }
}
