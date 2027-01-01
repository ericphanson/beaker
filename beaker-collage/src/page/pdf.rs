//! The page as a PDF: pictures in JPEG, text that can be selected, and links. It contains only the letters that it needs.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;

use ab_glyph::{Font, GlyphId};
use flate2::write::ZlibEncoder;
use flate2::Compression;
use image::codecs::jpeg::JpegEncoder;
use image::RgbaImage;
use pdf_writer::types::{
    ActionType, AnnotationType, CidFontType, FontFlags, SystemInfo, UnicodeCmap,
};
use pdf_writer::{Content, Filter, Finish, Name, Pdf, Rect as Area, Ref, Str, TextStr};
use subsetter::{subset, GlyphRemapper};

use super::letters::{Face, Run, POINT};
use super::{flat, is_opaque, Item, Page};
use crate::geometry::{Point, Rect};

/// The file starts with an object of this many spaces, which nothing refers to. A program can write a note there.
pub const ROOM: usize = 64;
/// Pixels per inch of the pictures.
const DENSITY: f32 = 300.0;
const QUALITY: u8 = 90;

fn packed(bytes: &[u8]) -> Vec<u8> {
    let mut to = ZlibEncoder::new(Vec::new(), Compression::new(6));
    let written = to.write_all(bytes).and_then(|()| to.finish());
    written.expect("memory can always be written")
}

/// A font, and which letters of it the page has.
struct Used {
    face: Face,
    glyphs: GlyphRemapper,
    letters: BTreeMap<u16, char>,
}

impl Used {
    fn write(&mut self, to: &mut Content, run: &Run, at: [f32; 2]) {
        to.begin_text();
        to.set_font(Name(name(self.face)), run.size);
        to.next_line(at[0], at[1]);
        let mut show = to.show_positioned();
        let mut items = show.items();
        let mut pen = 0.0;
        for (glyph, letter, x) in self.face.glyphs(&run.text).0 {
            let closer = 1000.0 * (pen - x);
            if closer.abs() > 0.5 {
                items.adjust(closer);
            }
            pen = x + self.face.font().h_advance_unscaled(glyph) / self.face.per_em();
            let glyph = self.glyphs.remap(glyph.0);
            self.letters.insert(glyph, letter);
            items.show(Str(&glyph.to_be_bytes()));
        }
        items.finish();
        show.finish();
        to.end_text();
    }

    fn embed(&self, pdf: &mut Pdf, all: Ref, next: &mut Ref) {
        let [one, about, file, unicode] = [(); 4].map(|()| next.bump());
        let (font, em) = (self.face.font(), self.face.per_em());
        let scaled = |units: f32| 1000.0 * units / em;
        // The letters are a tag for a font that isn't complete.
        let name = format!("BEAKER+{}", self.face.family());
        let name = Name(name.as_bytes());
        let info = SystemInfo {
            registry: Str(b"Adobe"),
            ordering: Str(b"Identity"),
            supplement: 0,
        };
        let mut outer = pdf.type0_font(all);
        outer
            .base_font(name)
            .encoding_predefined(Name(b"Identity-H"));
        outer.descendant_font(one).to_unicode(unicode);
        outer.finish();
        let mut inner = pdf.cid_font(one);
        inner
            .subtype(CidFontType::Type2)
            .base_font(name)
            .system_info(info);
        inner.font_descriptor(about).default_width(0.0);
        inner.cid_to_gid_map_predefined(Name(b"Identity"));
        let glyphs = self.glyphs.remapped_gids();
        let widths = glyphs.map(|glyph| scaled(font.h_advance_unscaled(GlyphId(glyph))));
        inner.widths().consecutive(0, widths);
        inner.finish();
        let [up, down] = [font.ascent_unscaled(), font.descent_unscaled()].map(scaled);
        let mut flags = FontFlags::SYMBOLIC;
        let slant = if self.face == Face::Italic {
            -10.0
        } else {
            0.0
        };
        flags.set(FontFlags::ITALIC, slant != 0.0);
        let mut descriptor = pdf.font_descriptor(about);
        descriptor.name(name).flags(flags).italic_angle(slant);
        descriptor.bbox(Area::new(-500.0, down, 1500.0, up));
        descriptor
            .ascent(up)
            .descent(down)
            .cap_height(700.0)
            .stem_v(80.0);
        descriptor.font_file2(file);
        descriptor.finish();
        let small = subset(self.face.file(), 0, &self.glyphs);
        let small = packed(&small.expect("a font of beaker is valid"));
        pdf.stream(file, &small).filter(Filter::FlateDecode);
        let mut map = UnicodeCmap::new(Name(b"Custom"), info);
        for (glyph, letter) in &self.letters {
            map.pair(*glyph, *letter);
        }
        pdf.cmap(unicode, &map.finish());
    }
}

fn name(face: Face) -> &'static [u8] {
    match face {
        Face::Serif => b"F0",
        Face::Italic => b"F1",
        Face::Sans => b"F2",
        Face::Other => b"F3",
    }
}

/// The colors of transparent pixels become those of their neighbors, so that no dark rim appears in a JPEG.
fn filled(mut picture: RgbaImage) -> RgbaImage {
    let width = picture.width() as usize;
    let mut last = [0; 3];
    for row in picture.chunks_exact_mut(4 * width) {
        let row = row.as_chunks_mut::<4>().0;
        let first = row.iter().find(|pixel| pixel[3] > 0);
        last = first.map_or(last, |[r, g, b, _]| [*r, *g, *b]);
        for pixel in row {
            let [r, g, b, alpha] = *pixel;
            match alpha {
                0 => pixel[..3].copy_from_slice(&last),
                _ => last = [r, g, b],
            }
        }
    }
    picture
}

fn embed(pdf: &mut Pdf, id: Ref, mask: Ref, picture: RgbaImage) {
    let [width, height] = [picture.width(), picture.height()].map(|side| side as i32);
    let opaque = is_opaque(&picture);
    let alpha = Vec::from_iter(picture.pixels().map(|pixel| pixel.0[3]));
    let mut jpeg = Vec::new();
    let encoder = JpegEncoder::new_with_quality(&mut jpeg, QUALITY);
    let encoded = flat(&filled(picture)).write_with_encoder(encoder);
    encoded.expect("a picture of a page is small enough for a JPEG");
    let mut image = pdf.image_xobject(id, &jpeg);
    image.filter(Filter::DctDecode);
    image.width(width).height(height).bits_per_component(8);
    image.color_space().device_rgb();
    if !opaque {
        image.s_mask(mask);
    }
    image.finish();
    if !opaque {
        let alpha = packed(&alpha);
        let mut image = pdf.image_xobject(mask, &alpha);
        image.filter(Filter::FlateDecode);
        image.width(width).height(height).bits_per_component(8);
        image.color_space().device_gray();
    }
}

impl Page<'_> {
    pub fn pdf(&self) -> Vec<u8> {
        let mut next = Ref::new(1);
        let [catalog, tree, about] = [(); 3].map(|()| next.bump());
        let mut pdf = Pdf::new();
        pdf.stream(next.bump(), &[b' '; ROOM]);
        let mut fonts = Face::ALL.map(|face| {
            let used = Used {
                face,
                glyphs: GlyphRemapper::new(),
                letters: BTreeMap::new(),
            };
            (used, next.bump())
        });
        let in_points = |at: Point| [at.x / POINT, (self.size.y - at.y) / POINT];
        let area = |area: &Rect| {
            let [left, top] = in_points(Point::new(area.left, area.top));
            let [right, bottom] = in_points(Point::new(area.right, area.bottom));
            Area::new(left, bottom, right, top)
        };
        let paper = area(&Rect::of_size(self.size));
        let color = |color: [u8; 3]| color.map(|value| f32::from(value) / 255.0);
        let mut pages = Vec::new();
        for side in &self.sides {
            let mut content = Content::new();
            let [r, g, b] = color(self.colors.paper);
            if self.colors.paper != [255; 3] {
                content.set_fill_rgb(r, g, b);
                content.rect(0.0, 0.0, paper.x2, paper.y2).fill_nonzero();
            }
            let (mut pictures, mut links, mut faces) = (Vec::new(), Vec::new(), BTreeSet::new());
            for item in side {
                match item {
                    Item::Picture(source, at) => {
                        for (picture, at) in self.drawn(*source, at, DENSITY) {
                            let [id, mask] = [(); 2].map(|()| next.bump());
                            embed(&mut pdf, id, mask, picture);
                            let name = format!("P{}", pictures.len());
                            let Area { x1, y1, x2, y2 } = area(&at);
                            content.save_state();
                            content.transform([x2 - x1, 0.0, 0.0, y2 - y1, x1, y1]);
                            content.x_object(Name(name.as_bytes())).restore_state();
                            pictures.push((name, id));
                        }
                    }
                    Item::Text(run) => {
                        let [r, g, b] = color(self.ink(run));
                        content.set_fill_rgb(r, g, b);
                        fonts[run.face as usize]
                            .0
                            .write(&mut content, run, in_points(run.at));
                        faces.insert(run.face);
                        links.extend(run.link.as_ref().map(|link| {
                            let high = run.size * POINT;
                            let at = Rect {
                                left: run.at.x,
                                top: run.at.y - 0.8 * high,
                                right: run.at.x + run.width,
                                bottom: run.at.y + 0.3 * high,
                            };
                            (next.bump(), area(&at), link)
                        }));
                    }
                }
            }
            for (id, area, link) in &links {
                let mut note = pdf.annotation(*id);
                note.subtype(AnnotationType::Link)
                    .rect(*area)
                    .border(0.0, 0.0, 0.0, None);
                note.action()
                    .action_type(ActionType::Uri)
                    .uri(Str(link.as_bytes()));
            }
            let [me, text] = [(); 2].map(|()| next.bump());
            let mut page = pdf.page(me);
            page.media_box(paper).parent(tree).contents(text);
            page.annotations(links.iter().map(|(id, ..)| *id));
            page.group().transparency().color_space().device_rgb();
            let mut resources = page.resources();
            let names = pictures
                .iter()
                .map(|(name, id)| (Name(name.as_bytes()), *id));
            resources.x_objects().pairs(names);
            let names = faces
                .iter()
                .map(|face| (Name(name(*face)), fonts[*face as usize].1));
            resources.fonts().pairs(names);
            resources.finish();
            page.finish();
            pdf.stream(text, &packed(&content.finish()))
                .filter(Filter::FlateDecode);
            pages.push(me);
        }
        for (used, id) in fonts.iter().filter(|(used, _)| !used.letters.is_empty()) {
            used.embed(&mut pdf, *id, &mut next);
        }
        pdf.pages(tree).count(pages.len() as i32).kids(pages);
        pdf.document_info(about)
            .title(TextStr(&self.title))
            .producer(TextStr("beaker"));
        pdf.catalog(catalog).pages(tree).lang(TextStr("en"));
        pdf.finish()
    }
}
