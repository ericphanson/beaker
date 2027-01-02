// Earned plants. Tendrils start on the same living perch as a bird's feet.
// A rain garden belongs to the reed site. Only its pads travel over the pool.
use super::*;

impl World {
    pub(super) fn gifts(&self, i: usize, out: &mut Vec<Item>) {
        let s = &self.sites[i];
        if s.ivy && matches!(s.kind, Berries | Thicket) {
            let winter = self.season() == 3;
            let turn = wind(self.frame, s.x);
            let d = angle(s);
            let (x, y) = (s.x as f32, s.y as f32);
            let twist = dice(self.seed, s.planted, i as u32) % 26;
            let bias = twist as f32 - 13.;
            let right = d > 0.;
            let crop = s.stock > 0;
            if s.kind == Berries {
                let (u, v) = self.point(i);
                let (dx, dy, _) = sprig(s, self.frame);
                let (a, b) = (u as f32 + dx, v as f32 + dy);
                let ground = self.sites[self.ground(u)];
                let gap = (b - ground.tide.max(ground.y) as f32).max(64.);
                let size = (widen(s) * 0.68 + bias).min(gap * 0.72);
                let sway = turn * 1.35;
                // Two trailing lengths on the underside of a fruiting limb.
                out.push(
                    Item::at("evergreen", a, b, size)
                        .anchor(0.985, 0.939)
                        .turn((133. + bias) * d + sway, right)
                        .layer(3),
                );
                out.push(
                    Item::at("scutia", x, y, (size * 0.93).min(y * 0.72))
                        .anchor(0.933, 0.983)
                        .turn((115. - bias) * d + turn, right)
                        .layer(3),
                );
                if crop {
                    out.push(
                        Item::at(
                            "winterberry",
                            x,
                            y,
                            (size * if winter { 0.58 } else { 0.43 }).min(y * 0.49),
                        )
                        .anchor(0.55, 0.979)
                        .turn(180. + 8. * d + bias + turn, right)
                        .layer(4),
                    );
                }
            } else {
                // In the low thicket the same vine has to climb first.
                let flip = i % 2 == 1;
                let side = if flip { 1. } else { -1. };
                out.push(
                    Item::at("plum", x, y - 4., 133. + bias * 2.)
                        .anchor(0.929, 0.967)
                        .turn(-32. * side + turn + bias, flip)
                        .layer(2),
                );
                out.push(
                    Item::at("evergreen", x, y - 4., 116. + bias)
                        .anchor(0.985, 0.939)
                        .turn(12. * side + turn, !flip)
                        .layer(2),
                );
                if crop {
                    out.push(
                        Item::at("winterberry", x, y - 4., if winter { 111. } else { 77. })
                            .anchor(0.55, 0.979)
                            .turn(-8. * side + turn + bias, flip)
                            .layer(3),
                    );
                }
            }
        }
        if s.marsh && s.kind == Reeds {
            let x = s.x as f32;
            let y = s.tide as f32;
            let turn = wind(self.frame, s.x);
            let pool = [i.saturating_sub(1), (i + 1).min(BANK - 1)]
                .into_iter()
                .map(|j| self.sites[j])
                .find(|p| p.kind == Pool);
            let right = pool.is_some_and(|p| p.x > s.x);
            let d = if right { 1. } else { -1. };
            let height = 96. + (dice(self.seed, 16, i as u32) % 24) as f32;
            let flower = if self.season() == 3 { 0.64 } else { 1. };
            out.push(
                Item::at("iris", x - d * 16., y - 6., height * flower)
                    .turn(-9. * d + turn, right)
                    .layer(2),
            );
            out.push(
                Item::at("marigold", x + d * 9., y - 6., height * 0.82 * flower)
                    .turn(12. * d + turn, !right)
                    .layer(4),
            );
            if let Some(p) = pool {
                out.push(
                    Item::at(
                        "lilies",
                        p.x as f32 - d * 29. + turn * 3.,
                        p.tide as f32 - 5.,
                        89.,
                    )
                    .turn(turn * 0.6, right)
                    .layer(4),
                );
            }
        }
    }
}
