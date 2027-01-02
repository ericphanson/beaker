//! What the page says. What nobody knows is left out.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use super::letters::{can_write, short, Block, Face, Paragraph};
use super::{Piece, Sheet, Sitter};
use crate::credit::{Credit, Kind, Role};
use crate::pattern::Pattern;
use crate::{Design, Layout};

const NUMBERS: [&str; 13] = [
    "no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve",
];
/// From this many photos of one website, the page names it once, and below each bird is only the number of its photo.
const MANY: usize = 6;
/// With more birds than this, their scientific names are left out.
const WITH_SCIENTIFIC: usize = 7;
/// With more birds than this, the lower end of the page says that the photographers are below the birds.
const FEW: usize = 12;
/// A title with more letters stands below the short name.
const LONG: usize = 45;
pub(super) const SITE: &str = "https://ericphanson.github.io/beaker/";
/// The sizes of the fonts in points, and the distances of their lines.
const LEAST: f32 = 6.2;
const SMALL: f32 = 0.78;
const TIGHT: f32 = 1.2;

fn number(count: usize) -> String {
    let word = NUMBERS.get(count);
    word.map_or_else(|| count.to_string(), ToString::to_string)
}

fn capital(text: &str) -> String {
    let mut letters = text.chars();
    let first = letters.next().into_iter().flat_map(char::to_uppercase);
    first.collect::<String>() + letters.as_str()
}

/// Lower case for the first letter, unless the word is a name such as `X-ray`.
fn small(text: &str) -> String {
    let mut letters = text.chars();
    match (letters.next(), letters.clone().next()) {
        (Some(first), Some(second)) if second.is_lowercase() => {
            first.to_lowercase().collect::<String>() + letters.as_str()
        }
        _ => text.into(),
    }
}

/// `a`, `a and b`, `a, b, and c`
fn list(parts: &[String]) -> String {
    match parts {
        [] => String::new(),
        [one] => one.clone(),
        [one, two] => format!("{one} and {two}"),
        [others @ .., last] => format!("{}, and {last}", others.join(", ")),
    }
}

fn with_article(name: &str) -> String {
    let is_vowel = name.starts_with(|c: char| "AEIOUaeiou".contains(c));
    format!("{} {name}", if is_vowel { "an" } else { "a" })
}

/// Typographic apostrophes.
fn curly(text: &str) -> String {
    text.replace('\'', "’")
}

impl Sitter {
    fn names(&self) -> [Option<String>; 2] {
        let names = self.bird.about.names.as_ref();
        let writable =
            |name: &str| (!name.trim().is_empty() && can_write(name)).then(|| curly(name));
        let english = names.and_then(|names| writable(names.english.as_deref()?));
        let scientific = names.and_then(|names| writable(&names.scientific));
        match english {
            // Some genera have no English name.
            None => [scientific, None],
            english => [english, scientific],
        }
    }

    fn name(&self) -> Option<String> {
        let [name, _] = self.names();
        name
    }
}

/// What the page says about all parts together.
pub(super) struct Sayings<'a> {
    piece: &'a Piece,
    /// The website of the photos, up to their numbers, and the license that most of them have.
    site: Option<(String, Option<Cow<'static, str>>)>,
    /// The person who made the piece took all photos.
    is_own: bool,
}

/// The address of a photo without its number, and the number.
fn numbered(credit: &Credit) -> Option<(&str, &str)> {
    let (site, number) = credit.source.as_deref()?.rsplit_once('/')?;
    let is_number = !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit());
    is_number.then_some((site, number))
}

impl<'a> Sayings<'a> {
    pub fn new(piece: &'a Piece) -> Self {
        let photos = BTreeMap::from_iter(piece.birds.iter().map(|one| (one.photo, &one.credit)));
        let sites = BTreeSet::from_iter(
            photos
                .values()
                .map(|credit| numbered(credit).map(|(site, _)| site)),
        );
        let site = match Vec::from_iter(sites)[..] {
            [Some(site)] if photos.len() >= MANY => Some(site),
            _ => None,
        };
        let mut counts = BTreeMap::new();
        for license in photos.values().filter_map(|credit| credit.license.as_ref()) {
            *counts.entry(license).or_insert(0) += 1;
        }
        // Without this, the page would claim the license of most photos also for one whose license isn't known.
        let site = site.filter(|_| [0, photos.len()].contains(&counts.values().sum()));
        let usual = || {
            counts
                .iter()
                .max_by_key(|(_, count)| **count)
                .map(|(name, _)| (*name).clone())
        };
        Self {
            piece,
            site: site.map(|site| (site.to_string(), usual())),
            is_own: !photos.is_empty() && photos.values().all(|credit| is_unknown(credit)),
        }
    }

    /// How many birds there are. Some cutouts show several.
    fn count(&self) -> usize {
        let birds = self.piece.birds.iter().filter(|one| !one.is_large);
        birds.map(|one| 1 + one.bird.about.others).sum()
    }

    /// The title that the person has chosen, or one that says what is in the picture.
    pub fn title(&self) -> String {
        let chosen = self.piece.words.title.as_deref().map(str::trim);
        if let Some(title) = chosen.filter(|title| !title.is_empty() && can_write(title)) {
            return curly(title);
        }
        let birds = &self.piece.birds;
        if let Some(large) = birds.iter().find(|one| one.is_large) {
            let name = large.name().unwrap_or("bird".into());
            return format!("{} made of birds", capital(&with_article(&name)));
        }
        let count = self.count();
        let names = Vec::from_iter(birds.iter().filter_map(Sitter::name));
        let counted = || {
            let noun = if count == 1 { "bird" } else { "birds" };
            capital(&format!("{} {noun}", number(count)))
        };
        let who = match &names[..] {
            [one] if birds.len() == 1 => one.clone(),
            [one, two] if birds.len() == 2 && one != two && one.len() + two.len() < 32 => {
                format!("{one} and {two}")
            }
            _ => counted(),
        };
        match &self.piece.design {
            Some(Design::Layout(Layout::Branch)) => {
                let boughs = self
                    .piece
                    .sheets
                    .iter()
                    .filter(|sheet| sheet.holds_birds)
                    .count();
                format!("{who} on {}", if boughs > 1 { "boughs" } else { "a bough" })
            }
            Some(Design::Layout(Layout::Wires)) => format!("{who} on the wire"),
            _ => who,
        }
    }

    /// The line about the technique, as on a label in a museum.
    fn made_of(&self) -> String {
        let photos = BTreeSet::from_iter(self.piece.birds.iter().map(|one| one.photo)).len();
        let of_kind = |kind: Kind| {
            let sheets = self.piece.sheets.iter();
            sheets
                .filter(|sheet| sheet.credit.kind == Some(kind))
                .count()
        };
        let counted = |count: usize, noun: &str| match count {
            0 => None,
            1 => Some(with_article(noun)),
            _ => Some(format!("{} {noun}s", number(count))),
        };
        let others = of_kind(Kind::Photo);
        let mut parts = Vec::new();
        match self.author().filter(|_| self.is_own) {
            Some(name) => {
                parts.extend(counted(photos, "photo").map(|photos| format!("{photos} by {name}")));
                parts.extend(match others {
                    0 => None,
                    1 => Some("another photo".into()),
                    _ => Some(format!("{} other photos", number(others))),
                });
            }
            None => parts.extend(counted(photos + others, "photo")),
        }
        parts.extend(counted(of_kind(Kind::Painting), "painting"));
        parts.extend(counted(of_kind(Kind::Print), "print"));
        parts.extend(counted(of_kind(Kind::Drawing), "drawing"));
        let large = self.piece.birds.iter().find(|one| one.is_large);
        let large = large.and_then(|one| Some((written(&one.credit.author)?, one.name()?)));
        let large = large.map(|(author, name)| {
            format!(". The large bird was made after {author}’s photo of the {name}.")
        });
        capital(&list(&parts)) + &large.unwrap_or_default()
    }

    fn author(&self) -> Option<String> {
        let name = self.piece.words.name.as_deref()?.trim();
        (!name.is_empty() && can_write(name)).then(|| curly(name))
    }

    /// The title and what belongs to it.
    pub fn label(&self, width: f32) -> Block {
        let size = match width {
            width if width > 140.0 => 25.0,
            width if width > 80.0 => 21.0,
            _ => 15.0,
        };
        let mut all = vec![Paragraph::new(size, 1.15).text(&self.title(), Face::Serif)];
        let note = self.piece.words.note.as_deref().map(str::trim);
        if let Some(note) = note.filter(|note| !note.is_empty() && can_write(note)) {
            all.push(
                Paragraph::new(11.0, 1.35)
                    .below(0.8)
                    .text(&curly(note), Face::Italic),
            );
        }
        let made_of = self.made_of();
        if !made_of.is_empty() {
            all.push(
                Paragraph::new(8.6, 1.35)
                    .soft()
                    .below(1.0)
                    .text(&made_of, Face::Sans),
            );
        }
        Block(all)
    }

    /// What is above or below a bird.
    pub fn bird(&self, one: &Sitter, size: f32) -> Block {
        let little = || Paragraph::new((size * SMALL).max(LEAST), TIGHT).soft();
        let mut all = Vec::new();
        let [name, scientific] = one.names();
        if let Some(name) = &name {
            all.push(Paragraph::new(size, 1.16).text(name, Face::Serif));
        }
        let number = self.site.as_ref().and_then(|_| numbered(&one.credit));
        if let (Some((_, number)), Some((_, usual))) = (number, &self.site) {
            if let Some(author) = written(&one.credit.author) {
                // Without a name above it, this would look like the name of the bird.
                let is_clear = name.is_some() && self.piece.birds.len() > FEW;
                let by = if is_clear { "" } else { "Photo by " };
                let line = little().below(0.3);
                all.push(line.text(&format!("{by}{author}"), Face::Sans));
            }
            all.push(little().linked(number, Face::Sans, one.credit.source.as_deref()));
            if one.credit.license != *usual {
                all.extend(license(little(), &one.credit));
            }
            return Block(all);
        }
        let has_room = self.piece.birds.len() <= WITH_SCIENTIFIC;
        if let Some(scientific) = scientific.filter(|_| has_room) {
            let line = Paragraph::new(size * 0.8, 1.25).soft();
            all.push(line.text(&scientific, Face::Italic));
        }
        let by = match is_unknown(&one.credit) {
            // The line below the title says it once for all.
            true if self.is_own => None,
            true => self.author(),
            false => written(&one.credit.author),
        };
        match by {
            Some(by) => all.push(
                little()
                    .below(0.6)
                    .text(&format!("Photo by {by}"), Face::Sans),
            ),
            // In a script that the fonts don't have
            None if one.credit.author.is_some() && one.credit.source.is_some() => {
                all.push(
                    little()
                        .below(0.6)
                        .text("The photographer is named at", Face::Sans),
                );
            }
            None => {}
        }
        all.extend(license(little(), &one.credit));
        if let Some(source) = &one.credit.source {
            all.push(little().address(source));
        }
        Block(all)
    }

    /// What is below a plate or a painting.
    pub fn sheet(&self, sheet: &Sheet, size: f32) -> Block {
        let little = || Paragraph::new((size * SMALL).max(LEAST), TIGHT).soft();
        let credit = &sheet.credit;
        let [short, title] = [&credit.short, &credit.title].map(written);
        let is_same = |short: &String, title: &String| {
            title.chars().count() <= LONG && title.to_lowercase().starts_with(&short.to_lowercase())
        };
        let (name, whole) = match (short, title) {
            (Some(short), Some(title)) if !is_same(&short, &title) => (Some(short), Some(title)),
            (short, title) => (title.or(short), None),
        };
        // Somebody's own picture has only the name of its file, which is private.
        let name = name.unwrap_or("The background".into());
        let mut all = vec![scientific_slanted(Paragraph::new(size, TIGHT), &name)];
        let author = written(&credit.author);
        let author = author.map(|author| match credit.is_photo() {
            true => format!("Photo by {author}"),
            false => author,
        });
        let kind = credit
            .kind
            .filter(|kind| *kind != Kind::Photo)
            .map(Kind::name);
        let technique = written(&credit.technique).or(kind.map(Into::into));
        let facts = [
            author,
            written(&credit.year),
            technique.map(|how| small(&how)),
        ];
        let facts = Vec::from_iter(facts.into_iter().flatten()).join(", ");
        if !facts.is_empty() {
            all.push(little().below(0.6).text(&capital(&facts), Face::Sans));
        }
        if let Some(whole) = whole {
            all.push(little().text(&format!("From “{whole}”"), Face::Sans));
        }
        let museum = written(&credit.museum);
        if let Some(museum) = &museum {
            let line = little().text(museum, Face::Sans);
            all.push(match credit.license {
                Some(_) => linked_license(line.text(" · ", Face::Sans), credit),
                None => line,
            });
        } else {
            all.extend(license(little(), credit));
        }
        if let Some(source) = &credit.source {
            all.push(little().address(source));
        }
        Block(all)
    }

    /// The lower end of a page: what is true of several parts, and what beaker did. `number` is that of the page, if there are
    /// several.
    pub fn foot(&self, has_birds: bool, number: Option<[usize; 2]>) -> Block {
        let little = || Paragraph::new(6.9, 1.35).soft();
        let mut all = Vec::new();
        if let Some((site, usual)) = self.site.as_ref().filter(|_| has_birds) {
            let photos = || self.piece.birds.iter().map(|one| &one.credit);
            let what = match photos().any(|credit| written(&credit.author).is_some()) {
                true => "the name of its photographer and the number of its photo",
                false => "the number of its photo",
            };
            let line = little().text(&format!("Each bird has {what} at "), Face::Sans);
            let line = line.linked(&short(site), Face::Sans, Some(site));
            let line = line.text(".", Face::Sans);
            all.push(match usual {
                Some(usual) => {
                    let is_other = |credit: &Credit| credit.license.as_ref() != Some(usual);
                    let end = match photos().any(is_other) {
                        true => ", unless another one is named.",
                        false => ".",
                    };
                    let credit = Credit {
                        license: Some(usual.clone()),
                        ..self.piece.birds[0].credit.clone()
                    };
                    let line = line.text(" The license of these photos is ", Face::Sans);
                    linked_license(line, &credit).text(end, Face::Sans)
                }
                None => line,
            });
        }
        if let Some(font) = &self.piece.font {
            let line = little().text("The title in the picture is set in ", Face::Sans);
            let family = written(&font.title).unwrap_or_default();
            let line = line.linked(&family, Face::Sans, font.source.as_deref());
            let author = written(&font.author).map(|author| format!(" by {author}"));
            let line = line.text(&author.unwrap_or_default(), Face::Sans);
            all.push(linked_license(line.text(", ", Face::Sans), font).text(".", Face::Sans));
        }
        // These licenses ask for their address, which should also be there on paper.
        let birds = self.piece.birds.iter().map(|one| &one.credit);
        let credits = birds.chain(self.piece.sheets.iter().map(|sheet| &sheet.credit));
        let asking = credits.filter(|credit| {
            let license = credit.license.as_deref();
            license.is_some_and(|license| license.starts_with("CC BY"))
        });
        let asking =
            asking.filter_map(|credit| Some((credit.license.as_deref()?, credit.license_page()?)));
        for (name, page) in BTreeMap::from_iter(asking) {
            let more = match name.contains("-SA") {
                true => " (what is made from it needs the same license)",
                false => "",
            };
            let line = little().text(&format!("{name}{more}: "), Face::Sans);
            all.push(line.linked(&short(&page), Face::Sans, Some(&page)));
        }
        let line = little().text("Made with ", Face::Sans);
        let line = line
            .linked("beaker", Face::Sans, Some(SITE))
            .text(" (", Face::Sans);
        let line = line.linked(&short(SITE), Face::Sans, Some(SITE));
        all.push(line.text(&format!("){}.", self.changes()), Face::Sans));
        if let Some([number, count]) = number {
            let text = format!("Page {number} of {count}");
            all.push(little().below(0.8).text(&text, Face::Sans));
        }
        Block(all)
    }

    /// What beaker did with the parts. Some licenses ask for this.
    fn changes(&self) -> String {
        let Piece {
            birds,
            sheets,
            design,
            ..
        } = self.piece;
        let is_from_photo =
            matches!(design, Some(Design::Pattern(pattern)) if pattern.is_from_photo());
        if is_from_photo {
            return ", which repeated a part of the photo".into();
        }
        let mut done = Vec::new();
        let plants = sheets
            .iter()
            .filter(|sheet| sheet.credit.role == Role::Decoration);
        let plants = Vec::from_iter(plants.map(|sheet| format!("the {}", sheet.credit.name)));
        let the_birds = match birds.len() {
            0 => None,
            1 => Some("the bird".to_string()),
            _ => Some("the birds".to_string()),
        };
        let around = match plants.len() {
            0..=2 => plants,
            _ => vec!["the decorations".into()],
        };
        let cut = Vec::from_iter(the_birds.into_iter().chain(around));
        if !cut.is_empty() {
            let them = if cut.len() > 1 || birds.len() > 1 {
                "them"
            } else {
                "it"
            };
            done.push(format!("cut out {}", list(&cut)));
            done.push(match design {
                Some(Design::Pattern(Pattern::Mosaic)) => "made one large bird of them".into(),
                Some(Design::Pattern(_)) => format!("repeated {them}"),
                _ => format!("arranged {them}"),
            });
        }
        if sheets
            .iter()
            .any(|sheet| sheet.credit.role == Role::Background)
        {
            done.push("cropped the background".into());
        }
        if self.piece.is_print {
            done.push("made it look like a print".into());
        }
        if self.piece.moves {
            done.push(match birds.len() {
                1 => "made the bird move".into(),
                _ => "made the birds move".into(),
            });
        }
        match done.is_empty() {
            true => String::new(),
            false => format!(", which {}", list(&done)),
        }
    }
}

/// A text that is known, and that the page can show.
fn written(text: &Option<Cow<'static, str>>) -> Option<String> {
    let text = text.as_deref()?.trim();
    (!text.is_empty() && can_write(text)).then(|| curly(text))
}

/// Nobody has said anything about where the photo comes from.
fn is_unknown(credit: &Credit) -> bool {
    credit.author.is_none() && credit.license.is_none() && credit.source.is_none()
}

fn license(line: Paragraph, credit: &Credit) -> Option<Paragraph> {
    credit
        .license
        .as_ref()
        .map(|_| linked_license(line, credit))
}

fn linked_license(line: Paragraph, credit: &Credit) -> Paragraph {
    let license = written(&credit.license).unwrap_or_default();
    line.linked(
        &license.replace(' ', "\u{a0}"),
        Face::Sans,
        credit.license_page().as_deref(),
    )
}

/// Adds a title, in which a scientific name in parentheses is in italics.
fn scientific_slanted(line: Paragraph, title: &str) -> Paragraph {
    let inside = title.split_once('(').and_then(|(before, rest)| {
        let (name, after) = rest.split_once(')')?;
        let mut words = name.split(' ');
        let is_name = name.starts_with(char::is_uppercase)
            && words.clone().count() == 2
            && words.nth(1)?.chars().all(char::is_lowercase);
        is_name.then(|| (before, name.replace(' ', "\u{a0}"), after))
    });
    match inside {
        Some((before, name, after)) => {
            let line = line
                .text(&format!("{before}("), Face::Serif)
                .text(&name, Face::Italic);
            line.text(&format!("){after}"), Face::Serif)
        }
        None => line.text(title, Face::Serif),
    }
}
