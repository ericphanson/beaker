//! Draw the tree's display list. Coordinates in the habitat grow upward.
//! The camera also maps a finger on the screen back into that habitat.
use std::collections::HashMap;

use beaker_tree::{scene::Frame, SECOND};
use beaker_world::{Begun, Gesture, State};
use egui::{
    emath::Rot2, epaint::Vertex, pos2, vec2, Color32, Mesh, Painter, Pos2, Rect, Stroke,
    TextureHandle, Vec2,
};
use serde::Deserialize;

use super::cast::{decode, upload, Cast, PLATES};

const WHITE: Color32 = Color32::WHITE;
const PAPER: Color32 = Color32::from_rgb(255, 248, 217);
const INK: Color32 = Color32::from_rgb(67, 55, 33);

#[derive(Clone, Copy, Deserialize)]
pub struct Camera {
    pub x: f32,
    pub y: f32,
    pub span: f32,
}

impl Camera {
    pub fn view(self, area: Rect) -> View {
        let scale = area.height() / self.span;
        View {
            area,
            scale,
            origin: area.center() + vec2(-self.x, self.y) * scale,
        }
    }
}

#[derive(Clone, Copy)]
pub struct View {
    pub area: Rect,
    pub scale: f32,
    origin: Pos2,
}

impl View {
    fn at(self, x: f32, y: f32) -> Pos2 {
        self.origin + vec2(x, -y) * self.scale
    }

    pub fn point(self, [x, y]: [i32; 2]) -> Pos2 {
        self.at(x as f32, y as f32)
    }

    pub fn habitat(self, at: Pos2) -> [i32; 2] {
        let p = (at - self.origin) / self.scale;
        [p.x.round() as i32, -p.y.round() as i32]
    }
}

#[derive(Default)]
pub struct Plates(HashMap<&'static str, TextureHandle>);

impl Plates {
    fn get(&mut self, p: &Painter, name: &'static str) -> &TextureHandle {
        self.0.entry(name).or_insert_with(|| {
            let source = if name == "collar" { "trunk-dead" } else { name };
            let bytes = PLATES
                .iter()
                .find(|b| b.0 == source)
                .unwrap_or_else(|| panic!("missing tree plate {source}"))
                .1;
            let mut image = decode(bytes);
            // Feather both ends of a trunk and the knots where branches meet.
            if name == "collar" || name == "trunk-mossy" {
                let (w, h) = image.dimensions();
                if name == "collar" {
                    image = image::imageops::crop_imm(&image, w * 2 / 5, h * 3 / 20, w / 2, w / 2)
                        .to_image();
                }
                let (w, h) = image.dimensions();
                for (x, y, pixel) in image.enumerate_pixels_mut() {
                    let x = x as f32 / w as f32;
                    let y = y as f32 / h as f32;
                    let fade = if name == "collar" {
                        (0.5 - (x - 0.5).hypot(y - 0.5)) * 4.
                    } else {
                        (5. * y).min(15. * (1. - y))
                    };
                    pixel[3] = (pixel[3] as f32 * fade.clamp(0., 1.)) as u8;
                }
            }
            upload(p.ctx(), name, &image)
        })
    }

    pub fn draw(&mut self, p: &Painter, view: View, frame: &Frame, cast: &mut Cast) {
        let area = view.area;
        for &(name, opacity) in &frame.sky {
            if opacity < 0.004 {
                continue;
            }
            let tex = self.get(p, name);
            let width = (area.height() * tex.aspect_ratio()).max(area.width());
            let bounds = Rect::from_center_size(area.center(), vec2(width, area.height()));
            let uv = Rect::from_min_max(
                Pos2::ZERO,
                pos2(1., if name == "night" { 0.34 } else { 1. }),
            );
            p.image(tex.id(), bounds, uv, WHITE.gamma_multiply(opacity));
        }
        if frame.night > 0. {
            let moon = self.get(p, "moon");
            let bounds = Rect::from_center_size(
                area.lerp_inside(vec2(0.21, 0.24)),
                Vec2::splat(area.height() * 0.14),
            );
            p.image(
                moon.id(),
                bounds,
                Rect::from_min_max(Pos2::ZERO, pos2(1., 1.)),
                WHITE.gamma_multiply(frame.night * 0.83),
            );
        }
        let horizon = view.at(0., 52.).y;
        if horizon < area.bottom() {
            let water = self.get(p, "sea");
            p.image(
                water.id(),
                area.with_min_y(horizon),
                Rect::from_min_max(pos2(0., 0.82), pos2(1., 0.93)),
                WHITE.gamma_multiply(0.8 - 0.54 * frame.night),
            );
            let lake = self.get(p, "lake");
            let mut mesh = Mesh::with_texture(lake.id());
            let height = view.scale * 180.;
            for (v, alpha) in [(0., 0.), (0.64, 0.59), (1., 0.)] {
                let y = horizon + height * (v - 0.64);
                strip(
                    &mut mesh,
                    [pos2(area.left(), y), pos2(area.right(), y)],
                    [pos2(0., 0.37 + 0.43 * v), pos2(1., 0.37 + 0.43 * v)],
                    [WHITE.gamma_multiply(alpha * (1. - frame.night)); 2],
                );
            }
            p.add(mesh);
        }
        let sea = self.get(p, "sea");
        let pools = coast(p, view, frame, sea);
        for item in &frame.items {
            let anchor = view.at(item.x, item.y);
            let margin = item.size * 2. + item.height.unwrap_or_default();
            if item.opacity <= 0.
                || (item.end.is_none() && !area.expand(margin * view.scale).contains(anchor))
            {
                continue;
            }
            let tint = WHITE.gamma_multiply(item.opacity);
            let rot = Rot2::from_angle(item.turn.to_radians());
            let width = item.size * view.scale;
            let flip = if item.flip { -1. } else { 1. };
            if let Some([x, y]) = item.end {
                let bark = self.get(p, item.grain.unwrap_or("bark-oak"));
                let mut mesh = Mesh::with_texture(bark.id());
                let axis = view.at(x, y) - anchor;
                let unit = axis.normalized();
                let normal = vec2(-unit.y, unit.x);
                for i in -1..=25 {
                    let t = (i as f32 / 24.).clamp(0., 1.);
                    let base = (1. - t) * item.size + t * item.tip;
                    let swell = 1. + 0.21 * (1. - t).powi(8) + 0.29 * t.powi(9);
                    let cap = match i {
                        -1 => -0.5,
                        25 => 0.5,
                        _ => 0.,
                    };
                    let half = if cap == 0. { base * swell / 2. } else { 0. };
                    let center = anchor
                        + axis * t
                        + unit * cap * base * view.scale
                        + normal * (4. * t * (1. - t) * item.bend * view.scale);
                    let edge = |side: f32| {
                        center
                            + normal
                                * (side
                                    * half
                                    * view.scale
                                    * (1. + 0.07 * (item.x + side + 23. * t).sin()))
                    };
                    strip(
                        &mut mesh,
                        [edge(-1.), edge(1.)],
                        [pos2(0.92, t), pos2(0.08, t)],
                        [
                            tint,
                            Color32::from_rgb(155, 132, 111).gamma_multiply(item.opacity),
                        ],
                    );
                }
                p.add(mesh);
            } else if let Some(j) = item.bird {
                let motion = item.motion.unwrap_or("idle");
                let duration = cast.art[j]
                    .moves
                    .get(motion)
                    .map(|m| m.duration)
                    .unwrap_or(0.6);
                let sprite = cast.sprite(p.ctx(), j);
                let time = frame.frame as f32 / SECOND as f32 + j as f32;
                let mut state = State::new(Default::default(), item.near);
                state.clock = time;
                state.head = [3. * (1.7 * time).sin(), 5. * (0.87 * time).cos()];
                let nod = |n| Gesture::Look {
                    nod: n,
                    turn: 5.,
                    reach: 0.03,
                };
                let gesture = match motion {
                    "preen" => Some(Gesture::Preen),
                    "look_at_us" => Some(Gesture::Glance { nod: 3., turn: 14. }),
                    "look_up" => Some(nod(-18.)),
                    "look_down" | "sleep" => Some(nod(17.)),
                    "eat" | "drum" => Some(nod(21. + 10. * (item.phase * 12.).sin())),
                    "fluff" => Some(Gesture::Flick),
                    "land" | "takeoff" => Some(Gesture::Lean(5.)),
                    _ => None,
                };
                if let Some(gesture) = gesture {
                    state.begun.push(Begun {
                        gesture,
                        since: item.phase,
                        long: duration,
                        ease: [0.3, 0.3],
                    });
                }
                let mut mesh = Mesh::with_texture(sprite.texture.id());
                let visitor = &sprite.visitor;
                let points = visitor.vertices(&state);
                mesh.vertices
                    .extend(points.iter().zip(&visitor.uv).map(|(v, uv)| Vertex {
                        pos: anchor + rot * (vec2(v.x * flip, v.y) * width),
                        uv: pos2(uv.x, uv.y),
                        color: tint,
                    }));
                mesh.indices.extend(visitor.skin.triangles.iter().flatten());
                p.add(mesh);
            } else {
                let tex = self.get(p, item.name);
                let height = item
                    .height
                    .map(|h| h * view.scale)
                    .unwrap_or(width / tex.aspect_ratio());
                let size = vec2(width, height);
                let top =
                    anchor - size * vec2(if item.flip { 1. - item.ax } else { item.ax }, item.ay);
                let mut mesh = Mesh::with_texture(tex.id());
                let mut uv = Rect::from_min_max(Pos2::ZERO, pos2(1., 1.));
                if item.flip {
                    std::mem::swap(&mut uv.min.x, &mut uv.max.x);
                }
                mesh.add_rect_with_uv(Rect::from_min_size(top, size), uv, tint);
                mesh.rotate(rot, anchor);
                p.add(mesh);
            }
        }
        p.add(pools);
        p.rect_filled(
            area,
            0.,
            Color32::from_rgb(245, 144, 63).gamma_multiply(frame.amber * 0.08),
        );
        p.rect_filled(
            area,
            0.,
            Color32::from_rgb(19, 31, 60).gamma_multiply(frame.night * 0.46),
        );
        weather(p, frame, area);
        for &[x, y, u, v, open] in &frame.routes {
            let color = if open == 1 { PAPER } else { Color32::DARK_RED };
            p.line_segment([view.point([x, y]), view.point([u, v])], (1.5, color));
        }
        for mark in &frame.overlay {
            let value = |k: &str| mark[k].as_f64().unwrap_or_default() as f32;
            let at = view.at(value("x"), value("y"));
            let step = value("step") as usize;
            let color = [
                Color32::from_rgb(95, 73, 55),
                Color32::from_rgb(95, 168, 142),
                Color32::from_rgb(255, 198, 62),
                Color32::from_rgb(57, 118, 167),
            ][step.min(3)];
            if mark["kind"] == "flight" {
                p.arrow(at, view.at(value("u"), value("v")) - at, (2.5, color));
            } else if mark["kind"] == "shadow" {
                let r = value("r") * view.scale;
                let bottom = view.at(value("x"), value("v"));
                let rect = Rect::from_two_pos(at - vec2(r, 0.), bottom + vec2(r, 0.));
                p.rect_filled(rect, 6., INK.gamma_multiply(0.22));
            } else {
                p.circle(at, 7., color, (1.6, PAPER));
            }
        }
    }
}

/// A strip of triangles between successive pairs of vertices.
fn strip(mesh: &mut Mesh, points: [Pos2; 2], uv: [Pos2; 2], colors: [Color32; 2]) {
    let n = mesh.vertices.len() as u32;
    for i in 0..2 {
        mesh.vertices.push(Vertex {
            pos: points[i],
            uv: uv[i],
            color: colors[i],
        });
    }
    if n > 0 {
        mesh.indices.extend([n - 2, n - 1, n, n, n - 1, n + 1]);
    }
}

/// Soil goes behind reeds and birds. Paint the water up to the same bank
/// after the birds, so a wader's feet disappear below its surface.
fn coast(p: &Painter, view: View, frame: &Frame, sea: &TextureHandle) -> Mesh {
    let mut land = Mesh::with_texture(sea.id());
    let mut water = Mesh::with_texture(sea.id());
    for (k, pair) in frame.terrain.windows(2).enumerate() {
        let [x, y, t] = pair[0];
        let [u, v, w] = pair[1];
        for i in (if k == 0 { 0 } else { 1 })..=16 {
            let f = i as f32 / 16.;
            let s = f * f * (3. - 2. * f);
            let x = x as f32 + (u - x) as f32 * f;
            let rough = 2. * (0.15 * x).sin() + 1.4 * (0.39 * x).cos();
            let top = y as f32 + (v - y) as f32 * s + rough;
            let tide = (t as f32 + (w - t) as f32 * s).max(top);
            let shore = (-72. + 6. * (x * 0.04).sin() + rough).min(top - 5.);
            let uv = 0.5 + 0.5 * (0.004 * x).sin();
            strip(
                &mut land,
                [view.at(x, top), view.at(x, shore)],
                [pos2(uv, 0.93), pos2(uv, 0.995)],
                [Color32::from_rgb(172, 159, 124), PAPER],
            );
            let level = view.at(x, tide);
            let bed = view.at(x, top);
            strip(
                &mut water,
                [level, bed],
                [pos2(uv, 0.82), pos2(uv, 0.87)],
                [
                    WHITE.gamma_multiply(0.44),
                    Color32::from_rgb(43, 94, 107).gamma_multiply(0.88),
                ],
            );
            if tide > top + 2. && i % 4 == 0 {
                let wave = (x * 0.1 + frame.frame as f32 * 0.08).sin();
                let at = level + vec2(wave, 1.);
                p.line_segment([at, at + vec2(12., 0.)], (1., PAPER.gamma_multiply(0.8)));
            }
        }
    }
    p.add(land);
    water
}

fn weather(p: &Painter, frame: &Frame, area: Rect) {
    let air = serde_json::to_value(&frame.air).unwrap();
    let mist = air["mist"].as_f64().unwrap_or_default() as f32;
    if mist == 0. {
        return;
    }
    let flakes = air["flakes"] == true;
    let slant = air["slant"].as_f64().unwrap_or_default() as f32;
    let fog = if flakes {
        WHITE
    } else {
        Color32::from_rgb(64, 85, 110)
    };
    p.rect_filled(area, 0., fog.gamma_multiply(mist));
    let t = frame.frame as f32 * if flakes { 0.003 } else { 0.038 };
    for k in 0..air["drops"].as_u64().unwrap_or_default() {
        let y = (t * (1. + (k % 4) as f32 * 0.09) + 0.2537 * k as f32).fract();
        let x = (0.419 * k as f32 + 1. - slant * y).fract();
        let at = area.lerp_inside(vec2(x, y));
        if flakes {
            p.circle_filled(at, 1.7, WHITE.gamma_multiply(0.65));
        } else {
            p.line_segment(
                [at, at + vec2(-slant, 1.) * 10.],
                Stroke::new(0.7, WHITE.gamma_multiply(0.55)),
            );
        }
    }
}
