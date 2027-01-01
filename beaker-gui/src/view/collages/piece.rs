//! The piece of a photo that flowers and kaleidoscopes repeat. `Original` brings the photo to the studio, and remembers
//! which pieces the studio has found. The picker shows the piece in the photo, where a person drags it around.

use std::collections::{BTreeMap, HashMap};

use beaker::collage::geometry::wrap;
use beaker::collage::ground::{self, suiting};
use beaker::collage::pattern::best_head;
use beaker::collage::pattern::kaleidoscope::{Head, Kaleidoscope};
use beaker::collage::{Bird, Point, Rect as Area};
use beaker::overlay::shrunk;
use egui::epaint::{Mesh, Vertex};
use egui::{
    pos2, vec2, Color32, ColorImage, Context, CursorIcon, Key, Painter, Pos2, Rect, Role, Sense,
    Shape, Stroke, TextureHandle, Ui, Vec2, WidgetInfo,
};

use super::stage::SMOOTH;
use super::Collages;
use crate::collage::studio::Desk;
use crate::collage::{Choice, Closeness, Detail, Kind, Knob, Paper, Plan, SMALLEST};
use crate::collection::Photo;
use crate::style::field;
use crate::widgets;
use crate::work::Excerpt;

/// Pixels on the longest side of what is around the bird, and of the whole photo.
const NEAR: f32 = 1400.0;
const WHOLE: f32 = 640.0;
/// The picker shows this many times as much as the bird takes.
const AROUND: f32 = 2.0;
/// Pixels on the longest side of the picture in the picker.
const PICTURE: u32 = 900;

/// The photo from which pieces are cut. There is one at a time, because photos take much memory.
#[derive(Default)]
pub struct Original {
    /// The number of its bird.
    bird: Option<u32>,
    /// Among which birds it was chosen.
    of: Vec<u32>,
    head: Option<Head>,
    /// Its size in widths of the photo, and its width in pixels.
    size: Point,
    width: f32,
    /// All that is needed to drag the piece, and the pictures of it for the picker.
    details: BTreeMap<Closeness, (Detail, TextureHandle)>,
    /// The sharp part that the large studio has, and its pixels per width of the photo.
    sharp: Option<(Area, f32)>,
    /// What is being read, and since when.
    asked: Vec<Closeness>,
    since: f64,
    /// It cannot be read. Then the bird is on a color instead.
    is_gone: bool,
    /// Which studios have it: the large one and the one for previews.
    is_there: [bool; 2],
    /// The pieces that the studio has found, by bird, whether they are for wallpaper, and seed. They stay the same on
    /// another paper.
    found: HashMap<(u32, bool, u64), Kaleidoscope>,
    /// The bird without its photo, the area that it has there, and a color that suits it.
    cutout: Option<(u32, TextureHandle, Area, [u8; 3])>,
    /// The middle of what the picker shows.
    middle: Option<Point>,
}

/// Which studio.
#[derive(Clone, Copy)]
pub enum Place {
    Large,
    Previews,
}

impl Original {
    /// Chooses the bird: the one from which a person has cut a piece, the one that they want to use, or the best one.
    /// While more birds are coming, it stays the same.
    pub fn choose(&mut self, choice: &Choice, birds: &[(u32, u32)], known: &[Bird], stays: bool) {
        let is_there = |own: u32| birds.iter().any(|(_, bird)| *bird == own);
        let mut own = choice.pieces.values().map(|(bird, _)| *bird);
        let star = |star: &u32| birds.iter().find(|(seat, _)| seat == star);
        let star = choice.stars.iter().find_map(star).map(|(_, bird)| *bird);
        let all = Vec::from_iter(birds.iter().map(|(_, bird)| *bird));
        let bird = own.find(|own| is_there(*own)).or(star).or_else(|| {
            let last = self.bird.filter(|last| is_there(*last));
            if last.is_some() && (stays || self.of == all) {
                return last;
            }
            let birds = Vec::from_iter(all.iter().map(|bird| known[*bird as usize].clone()));
            (!birds.is_empty()).then(|| all[best_head(&birds)])
        });
        self.of = all;
        if bird != self.bird {
            *self = Self {
                bird,
                of: std::mem::take(&mut self.of),
                found: std::mem::take(&mut self.found),
                ..Self::default()
            };
        }
    }

    /// The picture of these birds in a design. A design that is cut from a photo has only its bird, and the piece as soon as
    /// the studio has found one.
    pub fn plan(&self, choice: &Choice, kind: Kind, birds: &[(u32, u32)], size: [u32; 2]) -> Plan {
        let own = self.bird.filter(|_| kind.is_from_photo());
        let own = own.and_then(|own| birds.iter().find(|(_, bird)| *bird == own));
        let mut plan = choice.plan(kind, own.map_or(birds, std::slice::from_ref), size);
        if kind.is_from_photo() {
            plan.is_from_photo &= !self.is_gone;
            let found = key(&plan).and_then(|key| self.found.get(&key));
            plan.choices.piece = plan.choices.piece.or(found.copied());
        }
        plan
    }

    /// Takes the piece that the studio has found for a plan without one. The plan gets it, too, because its picture is
    /// already there.
    pub fn find(&mut self, plan: &mut Plan, piece: Kaleidoscope) {
        if let Some(key) = key(plan).filter(|_| plan.choices.piece.is_none()) {
            self.found.entry(key).or_insert(piece);
            plan.choices.piece = Some(piece);
        }
    }

    /// Whether everything is there for a piece to be dragged.
    pub fn is_ready(&self) -> bool {
        !self.details.is_empty() && self.asked.iter().all(|asked| *asked == Closeness::Sharp)
    }

    pub fn is_waiting(&self) -> bool {
        !self.asked.is_empty()
    }

    /// Since when somebody waits for the first picture.
    pub fn since(&self) -> Option<f64> {
        (self.is_waiting() && !self.is_ready()).then_some(self.since)
    }

    pub fn bird(&self) -> Option<u32> {
        self.bird
    }

    /// Remembers what is known about the photo without reading it.
    pub fn look_at(&mut self, photo: &Photo, known: &Bird) {
        if let Some([width, height]) = photo.size().filter(|_| self.head.is_none()) {
            self.head = Some(Head::in_photo(known));
            self.width = width as f32;
            self.size = Point::new(1.0, height as f32 / width as f32);
        }
    }

    /// What has to be read before a piece can be dragged, unless it is there or on its way.
    pub fn read(&mut self, photo: &Photo, known: &Bird, time: f64) -> Option<Excerpt> {
        let is_known = !self.details.is_empty() || self.is_waiting() || self.is_gone;
        let (bird, head) = self.bird.filter(|_| !is_known).zip(self.head)?;
        let whole = Area::of_size(self.size);
        let (box_, needed) = (known.part(), head.surroundings());
        // A little more than the picker shows.
        let half = 0.65 * AROUND * box_.size().x.max(box_.size().y);
        let near = Area::around([box_.center()]).grown(half);
        let near = Area::around(near.corners().into_iter().chain(needed.corners()));
        let near = near.folded(self.size);
        let longest = |area: &Area| area.size().x.max(area.size().y);
        let is_large = near.size().x * near.size().y > 0.5 * self.size.y;
        let near = if is_large { whole } else { near };
        let mut parts = vec![(Closeness::Near, near, NEAR / longest(&near))];
        if !is_large {
            parts.push((Closeness::Whole, whole, WHOLE / longest(&whole)));
        }
        Some(self.ask(photo, bird, parts, time))
    }

    fn ask(
        &mut self,
        photo: &Photo,
        bird: u32,
        parts: Vec<(Closeness, Area, f32)>,
        time: f64,
    ) -> Excerpt {
        self.asked = parts.iter().map(|(closeness, ..)| *closeness).collect();
        self.since = time;
        let path = photo.source.path.clone();
        Excerpt { bird, path, parts }
    }

    /// Whether the large studio has all the pixels of the photo that a picture of this size needs. This is not known as long
    /// as there is no piece.
    pub fn has_all(&self, plan: &Plan, size: [u32; 2]) -> bool {
        let piece = plan.piece();
        !plan.is_from_photo || piece.is_some_and(|piece| self.suffices(&piece, size))
    }

    fn suffices(&self, piece: &Kaleidoscope, size: [u32; 2]) -> bool {
        let area = piece.area(size).folded(self.size);
        let density = 0.95 * piece.density(size).min(self.width);
        let details = self.details.values();
        let details = details.map(|(detail, _)| (detail.area, detail.density()));
        let is_enough = |(there, pixels): (Area, f32)| {
            pixels >= density && area.corners().iter().all(|corner| there.contains(*corner))
        };
        self.sharp.into_iter().chain(details).any(is_enough)
    }

    /// The part of the photo that a sharp picture of this size needs, unless it is there or something is on its way.
    pub fn sharpen(
        &mut self,
        photo: &Photo,
        piece: &Kaleidoscope,
        size: [u32; 2],
        time: f64,
    ) -> Option<Excerpt> {
        let bird = self
            .bird
            .filter(|_| self.is_ready() && !self.is_waiting())?;
        if self.suffices(piece, size) {
            return None;
        }
        let part = (Closeness::Sharp, piece.area(size), piece.density(size));
        Some(self.ask(photo, bird, vec![part], time))
    }

    /// Takes a part of the photo.
    pub fn take(
        &mut self,
        ctx: &Context,
        bird: u32,
        closeness: Closeness,
        detail: Result<Detail, String>,
        large: Option<&Desk>,
    ) {
        let is_asked = self.bird == Some(bird) && self.asked.contains(&closeness);
        let Some(head) = self.head.filter(|_| is_asked) else {
            return;
        };
        self.asked.retain(|asked| *asked != closeness);
        match (closeness, detail) {
            (Closeness::Sharp, Ok(detail)) => {
                if let Some(large) = large.filter(|_| self.is_there[Place::Large as usize]) {
                    self.sharp = Some((detail.area, detail.density()));
                    large.show(bird, head, closeness, &detail);
                }
            }
            // It could be read before, so this browser has no more room. What is there has to do.
            (Closeness::Sharp, Err(_)) => {
                self.sharp = Some((Area::of_size(self.size), f32::INFINITY));
            }
            (_, Ok(detail)) => {
                let picture = shrunk(&detail.pixels, PICTURE);
                let size = [picture.width() as usize, picture.height() as usize];
                let picture = ColorImage::from_rgb(size, &picture);
                let texture = ctx.load_texture("original", picture, SMOOTH);
                self.details.insert(closeness, (detail, texture));
            }
            (_, Err(_)) => self.is_gone = true,
        }
    }

    /// Before a studio makes a picture: gives it the photo if it needs it. The large one forgets the photo when it makes
    /// something else.
    pub fn bring(&mut self, desk: &Desk, place: Place, is_from_photo: bool) {
        let is_there = &mut self.is_there[place as usize];
        if let (Place::Large, false) = (place, is_from_photo) {
            (*is_there, self.sharp) = (false, None);
        } else if let (true, false, Some(bird), Some(head)) =
            (is_from_photo, *is_there, self.bird, self.head)
        {
            for (closeness, (detail, _)) in &self.details {
                desk.show(bird, head, *closeness, detail);
            }
            *is_there = true;
        }
    }

    /// The studios were opened again.
    pub fn forget_studios(&mut self) {
        (self.is_there, self.sharp) = ([false; 2], None);
    }

    /// Takes the bird on which pieces are cut on a color.
    pub fn take_cutout(
        &mut self,
        ctx: &Context,
        bird: &Bird,
        number: u32,
        area: Area,
        [width, height]: [u32; 2],
        bytes: &[u8],
    ) {
        let picture = ColorImage::from_rgba_premultiplied([width as usize, height as usize], bytes);
        let texture = ctx.load_texture("cutout", picture, SMOOTH);
        let color = suiting(&[bird]).first().copied();
        self.cutout = Some((number, texture, area, color.unwrap_or(ground::PAPER)));
    }
}

/// What a piece that the studio finds depends on.
fn key(plan: &Plan) -> Option<(u32, bool, u64)> {
    Some((*plan.birds.first()?, plan.is_wallpaper(), plan.choices.seed))
}

/// The part of the photo that the picker shows: around `middle`, but so that the piece is in it, and nothing beyond the
/// edges of the photo. `size` is its size, and `photo` that of the photo.
fn window(middle: Point, size: Point, piece: Area, photo: Point) -> Area {
    let along = |middle: f32, size: f32, low: f32, high: f32, long: f32| {
        let (first, last) = (low, high - size);
        let start = match first < last {
            // The piece is larger.
            true => 0.5 * (first + last),
            false => (middle - 0.5 * size).clamp(last, first),
        };
        start.clamp(0.0, (long - size).max(0.0))
    };
    let left = along(middle.x, size.x, piece.left, piece.right, photo.x);
    let top = along(middle.y, size.y, piece.top, piece.bottom, photo.y);
    Area {
        left,
        top,
        right: left + size.x,
        bottom: top + size.y,
    }
}

impl Collages {
    /// The bird from whose photo the shown design is cut, the piece, and the one that beaker has found.
    pub fn piece_now(&self) -> Option<(u32, Kaleidoscope, Kaleidoscope)> {
        let kind = self.kind();
        let bird = self.original.bird.filter(|_| kind.is_from_photo())?;
        let birds = [(bird, bird)];
        let mut choice = self.choice.clone();
        let now = self.original.plan(&choice, kind, &birds, self.size);
        choice.pieces.remove(&kind);
        let first = self.original.plan(&choice, kind, &birds, self.size);
        Some((bird, now.piece()?, first.piece().or(now.piece())?))
    }

    /// The value of a knob for the piece, and whether somebody has set it.
    pub fn piece_value(&self, knob: Knob) -> (f32, bool) {
        let Some((_, now, first)) = self.piece_now() else {
            return (0.0, false);
        };
        match knob {
            Knob::Angle => {
                let turned = wrap(now.angle - first.angle);
                (turned, turned.abs() > 0.05)
            }
            _ => ((now.side / SMALLEST).log2(), now.side != first.side),
        }
    }

    /// Turns a knob for the piece, or puts it back. The middle of the piece stays where it is.
    pub fn shape_piece(&mut self, knob: Knob, value: Option<f32>) {
        let Some((bird, now, first)) = self.piece_now() else {
            return;
        };
        let piece = match knob {
            Knob::Angle => Kaleidoscope {
                angle: wrap(first.angle + value.unwrap_or(0.0)),
                ..now
            },
            _ => Kaleidoscope {
                side: value.map_or(first.side, |value| SMALLEST * value.exp2()),
                ..now
            },
        };
        self.keep_piece(bird, piece.moved_to(now.middle()));
    }

    /// The middle of the piece stays in the photo.
    fn keep_piece(&mut self, bird: u32, piece: Kaleidoscope) {
        let Point { x, y } = piece.middle();
        let size = self.original.size;
        let piece = piece.moved_to(Point::new(x.clamp(0.0, size.x), y.clamp(0.0, size.y)));
        // A symmetry that somebody has chosen does not belong to the piece.
        let plan = self
            .original
            .plan(&self.choice, self.kind(), &[(bird, bird)], self.size);
        let way = plan.choices.piece.map_or(piece.way, |own| own.way);
        let piece = Kaleidoscope { way, ..piece };
        self.choice.pieces.insert(self.kind(), (bird, piece));
    }

    /// The photo with the piece in it, or the bird on its color. The piece moves as far as a finger on it, and comes to where
    /// somebody touches the photo.
    pub fn picker(&mut self, ui: &mut Ui, most: Vec2) {
        let (place, response) = ui.allocate_exact_size(most, Sense::click_and_drag());
        response.widget_info(|| {
            WidgetInfo::labeled(Role::Image, true, "The piece of the photo that is repeated")
        });
        let now = self.piece_now();
        let known = now.and_then(|(bird, ..)| self.cast.birds.get(bird as usize));
        let (Some((bird, piece, _)), Some(known)) = (now, known) else {
            ui.painter().rect_filled(place, 6.0, field());
            return;
        };

        // How much of the photo a point of the screen is.
        let photo = self.original.size;
        let needed = |size: Point| (size.x / most.x).max(size.y / most.y);
        let box_ = Area::around(piece.corners());
        let margin = 0.08 * needed(photo) * most.y;
        let around = (AROUND * needed(known.part().size())).max(needed(box_.grown(margin).size()));
        let scale = around.min(needed(photo));
        let size = Point::new(photo.x.min(most.x * scale), photo.y.min(most.y * scale));
        let middle = self.original.middle.unwrap_or(known.part().center());
        let shown = window(middle, size, box_.grown(margin.min(0.1 * size.y)), photo);
        self.original.middle = Some(shown.center());
        let rect = Rect::from_min_size(place.min, vec2(size.x, size.y) / scale);
        let on_screen = |at: Point| rect.min + vec2(at.x - shown.left, at.y - shown.top) / scale;

        self.drag_piece(ui, &response, bird, piece, |at: Pos2| {
            let at = (at - rect.min) * scale;
            Point::new(shown.left + at.x, shown.top + at.y)
        });
        let piece = self.piece_now().map_or(piece, |(_, piece, _)| piece);

        // What is not in the piece is darker.
        let painter = ui.painter().with_clip_rect(rect.intersect(ui.clip_rect()));
        let corners = Vec::from_iter(piece.corners().into_iter().map(on_screen));
        let dark = Color32::from_gray(150);
        let paper = self.choice.recipe.paper;
        let on_area = |area: Area| {
            Rect::from_min_max(
                on_screen(Point::new(area.left, area.top)),
                on_screen(Point::new(area.right, area.bottom)),
            )
        };
        let own = self.original.cutout.as_ref();
        let own = own.filter(|(number, ..)| *number == bird);
        let is_photo = paper.is_of_photo() && !self.original.is_gone;
        if is_photo {
            for (detail, texture) in self.original.details.values() {
                show(&painter, texture, on_area(detail.area), &corners, dark);
            }
        } else if let Some((_, texture, area, suiting)) = own {
            let [r, g, b] = match paper {
                Paper::Color(color) => color,
                _ => *suiting,
            };
            let color = Color32::from_rgb(r, g, b);
            painter.rect_filled(rect, 0.0, color * dark);
            painter.add(Shape::convex_polygon(corners.clone(), color, Stroke::NONE));
            show(&painter, texture, on_area(*area), &corners, dark);
        }
        for (width, color) in [(3.5, Color32::from_black_alpha(150)), (1.5, Color32::WHITE)] {
            painter.add(Shape::closed_line(
                corners.clone(),
                Stroke::new(width, color),
            ));
        }
        widgets::focus_ring(ui, &response, rect);
        response.on_hover_cursor(match self.is_dragging {
            true => CursorIcon::Grabbing,
            false => CursorIcon::Grab,
        });
    }

    /// What a finger, a mouse or a key does in the picker. `in_photo` tells where a point of the screen is in the photo.
    fn drag_piece(
        &mut self,
        ui: &Ui,
        response: &egui::Response,
        bird: u32,
        piece: Kaleidoscope,
        in_photo: impl Fn(Pos2) -> Point,
    ) {
        let start = response.id.with("start");
        let at = ui.input(|input| input.pointer.interact_pos());
        if response.drag_started() {
            let origin = ui.input(|input| input.pointer.press_origin());
            if let Some(origin) = origin {
                ui.data_mut(|data| data.insert_temp(start, (piece, origin)));
                self.begin();
                self.is_dragging = true;
            }
        }
        if self.is_dragging {
            let from = ui.data(|data| data.get_temp::<(Kaleidoscope, Pos2)>(start));
            if let Some(((piece, origin), at)) = from.zip(at) {
                let moved = in_photo(at) - in_photo(origin);
                self.keep_piece(bird, piece.moved_to(piece.middle() + moved));
            }
            if !response.dragged() {
                self.is_dragging = false;
                self.commit(|_| {});
            }
        } else if let Some(at) = response
            .interact_pointer_pos()
            .filter(|_| response.clicked())
        {
            self.begin();
            self.keep_piece(bird, piece.moved_to(in_photo(at)));
            self.commit(|_| {});
        }
        let step = in_photo(pos2(6.0, 6.0)) - in_photo(pos2(0.0, 0.0));
        let across = widgets::steps(ui, response, [Key::ArrowLeft], [Key::ArrowRight]);
        let down = widgets::steps(ui, response, [Key::ArrowUp], [Key::ArrowDown]);
        if (across, down) != (0.0, 0.0) {
            self.begin();
            let by = Point::new(across * step.x, down * step.y);
            self.keep_piece(bird, piece.moved_to(piece.middle() + by));
            self.commit(|_| {});
        }
    }
}

/// Shows a picture in this place, darker outside of the piece with these corners.
fn show(painter: &Painter, texture: &TextureHandle, place: Rect, corners: &[Pos2], dark: Color32) {
    let whole = Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0));
    painter.image(texture.id(), place, whole, dark);
    let mut mesh = Mesh::with_texture(texture.id());
    mesh.vertices.extend(corners.iter().map(|&pos| Vertex {
        pos,
        uv: ((pos - place.min) / place.size()).to_pos2(),
        color: Color32::WHITE,
    }));
    for k in 2..corners.len() as u32 {
        mesh.add_triangle(0, k - 1, k);
    }
    // The piece can reach beyond the picture.
    let inside = painter.with_clip_rect(place.intersect(painter.clip_rect()));
    inside.add(Shape::mesh(mesh));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_picker_follows_the_piece() {
        let photo = Point::new(1.0, 0.75);
        let size = Point::new(0.4, 0.3);
        let piece = |x: f32, y: f32| Area::around([Point::new(x, y)]).grown(0.05);
        let start = |middle: Point, piece: Area| {
            let Area { left, top, .. } = window(middle, size, piece, photo);
            [left, top].map(|side| (side * 100.0).round() / 100.0)
        };
        let middle = Point::new(0.5, 0.4);
        // It stays as long as the piece is in it.
        assert_eq!(start(middle, piece(0.5, 0.4)), [0.3, 0.25]);
        assert_eq!(start(middle, piece(0.64, 0.31)), [0.3, 0.25]);
        assert_eq!(start(middle, piece(0.8, 0.2)), [0.45, 0.15]);
        // It never shows what is beyond the photo.
        assert_eq!(start(middle, piece(1.0, 0.0)), [0.6, 0.0]);
        // The middle of a large piece is in its middle.
        let large = Area::around([middle]).grown(0.3);
        assert_eq!(start(Point::new(0.1, 0.1), large), [0.3, 0.25]);
    }
}
