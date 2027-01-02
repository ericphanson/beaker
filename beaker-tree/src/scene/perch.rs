// The tree supplies the foreground, even in an empty picture. The arched
// fruiting spur has a range of slopes. Fit a photograph to a tangent on
// that spur. Never fit a new piece of wood to the photograph.
use super::*;

impl World {
    pub(super) fn fruit_spur(&self, i: usize) -> Option<Item> {
        let s = &self.sites[i];
        if s.kind != Berries {
            return None;
        }
        let d = angle(s);
        let len = (widen(s) * 0.68).max(178.);
        let width = (22. + s.thick as f32 * 0.52).min(41.);
        let mut spur = Item::wood(
            s.x as f32,
            s.y as f32,
            s.x as f32 + 0.8 * d * len,
            s.y as f32 + 0.6 * len,
            width,
            width * 0.74,
            -0.19 * len * d,
        )
        .layer(4);
        spur.grain = Some("bark-dead");
        Some(spur)
    }
}

impl Gap {
    pub(super) fn behind(&self, mut p: Item, spur: Item) -> Option<Item> {
        // Positive y points up on the tree and down in the photograph.
        let [[x, y], [a, b]] = self.line;
        let delta = a - x;
        let rise = y - b;
        let [u, v] = spur.end?;
        let sign = (u - spur.x).signum();
        let dx = (u - spur.x).abs();
        let dy = v - spur.y;
        let len = dx.hypot(dy);
        let (c, s) = (dx / len, dy / len);
        let (run, rise) = (delta.abs(), rise.abs());
        let slope = (rise * c - run * s) / (run * c + rise * s);
        let bend = -spur.bend * sign;
        let t = 0.5 * (1. - slope * len / (4. * bend));
        if !(0. ..=1.).contains(&t) {
            return None;
        }
        let lift = 4. * bend * t * (1. - t);
        let center = (
            spur.x + sign * (dx * t - s * lift),
            spur.y + dy * t + c * lift,
        );
        // Keep the entire gap under bark. Account for the curve under
        // the ends of the line, the grain, taper and a little breathing.
        let half = run.hypot(rise) * 0.5;
        let projection = slope.hypot(1.);
        let room = len * t.min(1. - t);
        let fits = |size: f32| {
            let r = size * (half + self.wide * 0.5 * slope.abs()) / projection;
            let sag = 4. * bend * (r / len).powi(2);
            r < room
                && size * self.wide * projection + sag + 1.5
                    <= 0.89 * mix(spur.size, spur.tip, t + r / len)
        };
        while !fits(p.size) {
            p.size *= 0.95;
            if p.size < 60. {
                return None;
            }
        }
        let r = p.size * (half + self.wide * 0.5 * slope.abs()) / projection;
        let inset = 2. * bend * (r / len).powi(2);
        p.flip = (delta * (y - b) < 0.) != (sign < 0.);
        p.x = center.0 + sign * s * inset - (x + a) * 0.5 * p.size * if p.flip { -1. } else { 1. };
        p.y = center.1 - c * inset + (y + b) * 0.5 * p.size;
        p.layer = 3;
        p.turn = 0.;
        Some(p)
    }
}

fn mouth(s: &Site) -> f32 {
    (s.thick as f32 * 2.7).clamp(96., 132.)
}

pub(super) fn rim(s: &Site, name: &'static str) -> Item {
    Item::at(name, s.x as f32, s.y as f32, mouth(s)).anchor(0.55, 0.49)
}

pub(super) fn in_hollow(mut p: Item, s: &Site) -> Option<Item> {
    if s.hole < 2 {
        return None;
    }
    let width = mouth(s);
    p.size = p.size.min(width * 0.65);
    p.x = s.x as f32 + if p.flip { -0.10 } else { 0.04 } * width;
    p.y = s.y as f32 - width * 0.36;
    p.turn = 0.;
    p.layer = 3;
    Some(p)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cast() -> (Vec<Trait>, Vec<Art>) {
        let birds = crate::tests::cast();
        let art = (0..birds.len())
            .map(|i| Art {
                faces: if i % 2 == 0 { "left" } else { "right" }.into(),
                calibration: None,
                moves: Default::default(),
                gap: (i < 2).then_some(Gap {
                    line: [[-0.18, 0.02], [0.18, -0.02]],
                    wide: 0.04,
                }),
                cut: (i == 2).then_some([[-0.2, 0.1], [0.2, 0.1]]),
            })
            .collect();
        (birds, art)
    }

    fn landscape(w: &World, cast: &[Trait], art: &[Art]) -> Vec<u8> {
        let mut frame = w.picture(cast, art, &Options::default());
        frame.items.retain(|p| p.bird.is_none());
        serde_json::to_vec(&frame).unwrap()
    }

    #[test]
    fn every_visitor_leaves_the_landscape_identical() {
        let (cast, art) = cast();
        let mut w = World::new(4, &cast);
        w.frame = PULSE;
        w.sites[BANK + 1].graft = true;
        w.sites[BANK + 3].graft = true;
        w.sites[BANK + 4].hole = 2;
        w.fields();
        let empty = landscape(&w, &cast, &art);
        // Try every bird at every open perch, even the places it refuses.
        for j in 0..cast.len() {
            for i in 0..w.sites.len() {
                if !w.open(i) {
                    continue;
                }
                let b = &mut w.birds[j];
                b.seat = Some(i);
                b.source = Some(i);
                b.until = 5 * PULSE;
                assert!(empty == landscape(&w, &cast, &art), "bird {j}, site {i}");
                w.birds[j] = Bird::default();
            }
        }
    }

    #[test]
    fn every_gap_is_inside_wood_on_both_sides_of_the_tree() {
        let (cast, art) = cast();
        let mut w = World::new(2, &cast);
        w.frame = PULSE;
        for (j, m) in art.iter().enumerate() {
            let Some(g) = &m.gap else { continue };
            for i in [BANK + 1, BANK + 3] {
                w.birds[j].seat = Some(i);
                w.birds[j].until = 6 * PULSE;
                assert!(w.body(j, &cast[j], m, 0.).is_none());
                let original = w.sites[i];
                for age in [0, 5, 12, 100] {
                    for thick in [15, 19, 29, 53] {
                        let s = &mut w.sites[i];
                        s.age = age;
                        s.kind = Berries;
                        s.thick = thick;
                        let p = w.body(j, &cast[j], m, 0.).unwrap();
                        let spur = w.fruit_spur(i).unwrap();
                        assert!(p.layer < spur.layer);
                        let [u, v] = spur.end.unwrap();
                        let (dx, dy) = (u - spur.x, v - spur.y);
                        let len = dx.hypot(dy);
                        let [[x, y], [a, b]] = g.line;
                        let width = g.wide * 0.5 / (a - x).hypot(b - y);
                        for side in [-width, width] {
                            for n in 0..=32 {
                                let t = n as f32 / 32.;
                                let q = mix(x, a, t) + side * (b - y);
                                let r = mix(y, b, t) - side * (a - x);
                                let px = p.x + q * p.size * if p.flip { -1. } else { 1. } - spur.x;
                                let py = p.y - r * p.size - spur.y;
                                let at = (px * dx + py * dy) / (len * len);
                                let off =
                                    (px * dy - py * dx) / len - 4. * at * (1. - at) * spur.bend;
                                // The narrowest possible painted edge after roughening.
                                assert!(
                                    (0. ..=1.).contains(&at)
                                        && off.abs() < 0.445 * mix(spur.size, spur.tip, at)
                                );
                            }
                        }
                    }
                }
                w.sites[i] = original;
            }
        }
    }
}
