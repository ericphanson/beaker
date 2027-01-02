// The art shares the center of the perch and the root of the spray with
// the simulation. The same two points give the size and angle for any cut.
use super::*;

struct Spray {
    name: &'static str,
    base: [f32; 2],
    seat: [f32; 2],
    aspect: f32, // height / width
}
const FANS: [Spray; 5] = [
    Spray {
        name: "plum",
        base: [0.929, 0.967],
        seat: [0.461, 0.670],
        aspect: 1242. / 1350.,
    },
    Spray {
        name: "evergreen",
        base: [0.985, 0.939],
        seat: [0.443, 0.484],
        aspect: 1110. / 1350.,
    },
    Spray {
        name: "rumphia",
        base: [0.982, 0.879],
        seat: [0.652, 0.779],
        aspect: 1081. / 1350.,
    },
    Spray {
        name: "scutia",
        base: [0.933, 0.983],
        seat: [0.434, 0.493],
        aspect: 1030. / 1350.,
    },
    Spray {
        name: "guatteria",
        base: [0.729, 0.987],
        seat: [0.631, 0.725],
        aspect: 1243. / 1350.,
    },
];

impl Spray {
    fn perch(&self, s: &Site, seat: (i32, i32), breeze: f32) -> Item {
        let u = self.base[0] - self.seat[0];
        let v = (self.base[1] - self.seat[1]) * self.aspect;
        let x = (seat.0 - s.x).abs() as f32;
        let y = (seat.1 - s.y) as f32;
        let angle = (y.atan2(x) - v.atan2(u)).to_degrees();
        let size = ((x * x + y * y) / (u * u + v * v)).sqrt();
        let right = s.facing() > 0;
        Item::at(self.name, s.x as f32, s.y as f32, size)
            .anchor(self.base[0], self.base[1])
            .turn(if right { -angle } else { angle } + breeze, right)
    }
    fn spray(&self, at: (i32, i32), width: f32, turn: f32, right: bool) -> Item {
        Item::at(self.name, at.0 as f32, at.1 as f32, width)
            .anchor(self.base[0], self.base[1])
            .turn(turn, right)
    }
}
impl World {
    pub(super) fn foliage(
        &self,
        i: usize,
        out: &mut Vec<Item>,
        variant: u32,
        lean: f32,
        spread: f32,
        wind: f32,
    ) {
        let s = &self.sites[i];
        if s.kind == Snag {
            return;
        }
        let (x, y) = (s.x as f32, s.y as f32);
        let right = s.facing() > 0;
        let d = angle(s);
        let t = self.season();
        let drift = if self.weather == Weather::Storm {
            wind * 1.85
        } else {
            wind * 0.68
        };
        let w = widen(s);
        let start = i == BANK + 1 && s.kind == Leaves;
        // Hold the original low lookout clear. On old wood a pale second
        // spray breaks up the sky, but only where there is live growth.
        let growth = ease((s.age as f32 - 15.) / 70.);
        let aged = ease((self.year() as f32 - 1.) / 5.);
        let fill = growth * aged * (0.62 + 0.078 * s.vigor as f32);
        let side = (variant / 7841 % 5) as usize;
        let below = s.y < 315;
        if fill > 0.07 && !s.trunk && (!below || w > 0. && !start) {
            let from = s.wood(850);
            let near = if s.kind == Fork { 478. } else { w * 1.15 };
            let size = near * fill * spread;
            if t != 3 || variant & 1 == 0 {
                out.push(
                    FANS[side]
                        .spray(
                            from,
                            size,
                            lean + if side % 2 == 0 { -18. } else { 24. } * d,
                            right,
                        )
                        .fade(if t == 3 { 0.54 } else { 0.89 })
                        .layer(-2),
                );
            }
            if !below && s.kind == Fork && t != 3 {
                out.push(
                    FANS[(side + 2) % 5]
                        .spray(s.wood(640), size * 0.97, -27. * d - lean, !right)
                        .fade(0.74)
                        .layer(-2),
                );
            }
            // Small fully saturated sprays can cross in front of returning
            // birds, well back from the feeding seat and the hollow.
            if t != 3 && variant % 4 == 0 && !below {
                out.push(
                    FANS[(side + 1) % 5]
                        .spray(s.wood(275), 202. * fill, lean + drift + 33. * d, right)
                        .layer(7),
                );
            }
        }
        if s.kind == Fork && !s.trunk && (t == 0 || variant % 4 == 0) {
            let mut blossom = Item::at("moonplum", x, y, (132. + s.thick as f32) * spread)
                .anchor(0.018, 0.295)
                .turn((-42. + wind) * d + lean, d < 0.);
            blossom.height = Some(blossom.size * 0.56);
            out.push(blossom.layer(2))
        }
        if s.kind == Fork || s.graft {
            let size = if s.trunk { 122. } else { 184. * spread };
            if i >= BANK + 5 && side < 4 {
                out.push(
                    FANS[(side + 3) % 5]
                        .spray((s.x, s.y), size, lean + drift, !right)
                        .layer(2),
                )
            } else {
                out.push(
                    Item::at("protium", x, y, size)
                        .anchor(0.79, 0.988)
                        .turn((15. + wind) * d - lean, !right)
                        .layer(2),
                )
            }
        }
        if w == 0. {
            return;
        }
        let fade = if t == 3 { 0.75 } else { 1. };
        // Alternate neighboring tips even when the player grows two at a
        // time. The food crop is legible by its flowers and fruiting spur.
        let n = (i + ((self.seed % 23) as usize)) % 5;
        let primary = match s.kind {
            Leaves if i < BANK + 5 || n == 4 => Item::at("ardisia", x, y, w)
                .anchor(0.96, 1.)
                .turn(22. * d + drift, right),
            Screen if i < BANK + 5 || n == 3 => Item::at("protium", x, y, w)
                .anchor(0.79, 0.988)
                .turn(8. * d + drift, right),
            Berries if n == 0 => Item::at("nutmeg", x, y, w)
                .anchor(0.985, 0.93)
                .turn(16. * d + drift, right),
            _ => FANS[if s.kind == Berries {
                if n % 2 == 0 {
                    3
                } else {
                    1
                }
            } else {
                n % 4
            }]
            .perch(s, self.point(i), drift),
        };
        out.push(primary.fade(fade).layer(2));
        if s.kind == Leaves && y > 350. && i < BANK + 5 {
            out.push(
                Item::at("nutmeg", x, y, w * 0.62 * spread)
                    .anchor(0.985, 0.93)
                    .turn((-21. + wind) * d + lean, right)
                    .layer(2),
            )
        }
        if s.kind == Screen || s.kind == Berries {
            let crop = s.graft && s.stock > 0;
            let name = if crop {
                if n % 2 == 0 {
                    "apple"
                } else {
                    "winterberry"
                }
            } else {
                "nutmeg"
            };
            out.push(
                Item::at(name, x, y, w * if crop { 0.27 } else { 0.57 } * spread)
                    .anchor(if crop { 0.5 } else { 0.985 }, 0.95)
                    .turn((-26. + wind) * d + lean, right)
                    .layer(2),
            )
        }
        if t == 2 && variant % 3 != 1 {
            out.push(
                Item::at("maple", x, y, 104. * spread)
                    .turn(38. * d + wind, right)
                    .layer(2),
            );
        }
    }

    pub(super) fn undergrowth(&self, i: usize, out: &mut Vec<Item>, stage: f32, r: u32, wind: f32) {
        let s = &self.sites[i];
        let (x, y) = (s.x as f32, s.y as f32);
        let flip = r & 1 == 1;
        let scale = (0.79 + (r / 41 % 45) as f32 * 0.01) * stage;
        let lean = (r % 27) as f32 - 13.;
        if s.kind == Thicket && s.carrier.is_none() {
            let k = (i + (self.seed % 7) as usize) % 6;
            let (name, size, ax, ay) = match k {
                1 => ("alder", 106., 0.21, 0.99),
                2 => ("apple", 78., 0.51, 0.99),
                3 => ("jessamine", 121., 0.55, 0.90),
                4 => ("willow", 78., 0.465, 0.985),
                5 => ("scutia", 170., 0.933, 0.983),
                _ => ("winterberry", 111., 0.50, 0.98),
            };
            out.push(
                Item::at(name, x, y - 4., size * scale)
                    .anchor(ax, ay)
                    .turn(wind + lean, flip)
                    .layer(1),
            );
        }
        out.push(
            Item::at("grass", x - 18., y - 17., (78. + (r % 52) as f32) * stage)
                .turn(wind, flip)
                .layer(1),
        );
        let flower = match (i + (self.seed % 5) as usize) % 5 {
            0 => "poppies",
            1 => "marigold",
            2 => "fern",
            3 => "phlox",
            _ => "campion",
        };
        out.push(
            Item::at(
                flower,
                x + 22.,
                y - 9.,
                (if flower == "fern" {
                    30.
                } else if flower == "campion" {
                    87.
                } else {
                    67.
                }) * scale,
            )
            .turn(wind * 1.45, !flip)
            .layer(6),
        );
    }
}
