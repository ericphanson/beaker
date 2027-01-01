//! Where the parts of a picture come from. [`credits`] lists them once for a picture, so that everything that names them
//! says the same: a line in a GUI, the JSON of a command, and a document beside the picture.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// How museums mark old works to which nobody has rights any more.
pub const PUBLIC_DOMAIN: &str = "Public Domain Mark 1.0";
/// Those of the pictures that come with beaker. Everybody may use them for anything.
#[cfg(test)]
pub const FREE: [&str; 2] = ["CC0 1.0", PUBLIC_DOMAIN];

/// What a part is in a picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Role {
    /// The photo of a bird.
    Photo,
    Background,
    Decoration,
    Font,
}

impl Role {
    const ALL: [Self; 4] = [Self::Photo, Self::Background, Self::Decoration, Self::Font];

    pub fn name(self) -> &'static str {
        match self {
            Self::Photo => "photo",
            Self::Background => "background",
            Self::Decoration => "decoration",
            Self::Font => "font",
        }
    }
}

/// How a picture was made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Painting,
    Print,
    Drawing,
    Photo,
}

impl Kind {
    const ALL: [Self; 4] = [Self::Painting, Self::Print, Self::Drawing, Self::Photo];

    pub fn name(self) -> &'static str {
        match self {
            Self::Painting => "painting",
            Self::Print => "print",
            Self::Drawing => "drawing",
            Self::Photo => "photo",
        }
    }
}

type Text = Cow<'static, str>;

/// Where one part comes from. What nobody knows is missing, also in JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct Credit {
    pub role: Role,
    /// Its name in beaker, or that of a file.
    pub name: Text,
    pub kind: Option<Kind>,
    /// What one sees in it, if the title says something else, such as that of the plate that a plant was cut out of.
    pub short: Option<Text>,
    pub title: Option<Text>,
    pub author: Option<Text>,
    pub year: Option<Text>,
    pub technique: Option<Text>,
    pub museum: Option<Text>,
    pub license: Option<Text>,
    /// The page of the museum, the photo or the font.
    pub source: Option<Text>,
}

/// The website's program contains this, and what serde derives is several times as large.
impl Serialize for Credit {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let fields = [
            ("role", Some(self.role.name())),
            ("name", Some(&*self.name)),
            ("kind", self.kind.map(Kind::name)),
            ("short", self.short.as_deref()),
            ("title", self.title.as_deref()),
            ("author", self.author.as_deref()),
            ("year", self.year.as_deref()),
            ("technique", self.technique.as_deref()),
            ("museum", self.museum.as_deref()),
            ("license", self.license.as_deref()),
            ("source", self.source.as_deref()),
        ];
        let known = fields.into_iter().filter(|(_, value)| value.is_some());
        serializer.collect_map(known)
    }
}

impl<'de> Deserialize<'de> for Credit {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut fields = BTreeMap::<String, Option<String>>::deserialize(deserializer)?;
        let mut take = |field| fields.remove(field).flatten().map(Text::from);
        let role =
            take("role").and_then(|name| Role::ALL.into_iter().find(|role| role.name() == name));
        let kind = take("kind");
        Ok(Self {
            // People write only what they know about their photos.
            role: role.unwrap_or(Role::Photo),
            name: take("name").unwrap_or_default(),
            kind: kind.and_then(|name| Kind::ALL.into_iter().find(|kind| kind.name() == name)),
            short: take("short"),
            title: take("title"),
            author: take("author"),
            year: take("year"),
            technique: take("technique"),
            museum: take("museum"),
            license: take("license"),
            source: take("source"),
        })
    }
}

impl Credit {
    /// A part of which only the name is known, such as a photo of one's own.
    pub fn of(role: Role, name: impl Into<Text>) -> Self {
        Self {
            role,
            name: name.into(),
            kind: None,
            short: None,
            title: None,
            author: None,
            year: None,
            technique: None,
            museum: None,
            license: None,
            source: None,
        }
    }

    pub fn is_photo(&self) -> bool {
        self.role == Role::Photo || self.kind == Some(Kind::Photo)
    }

    /// The license in a word or two, for everybody: `public domain` for an old painting. Photographers who give a photo
    /// away say how.
    pub fn terms(&self) -> Option<&str> {
        match self.license.as_deref()? {
            "CC0 1.0" if self.is_photo() => Some("CC0"),
            "CC0 1.0" | PUBLIC_DOMAIN => Some("public domain"),
            license => Some(license),
        }
    }

    /// The page with the text of the license, if it is one that the parts of a picture often have.
    pub fn license_page(&self) -> Option<String> {
        let license = self.license.as_deref()?;
        let page = match license {
            "CC0 1.0" => "https://creativecommons.org/publicdomain/zero/1.0/".into(),
            "SIL Open Font License" => "https://openfontlicense.org".into(),
            "Apache License 2.0" => "https://www.apache.org/licenses/LICENSE-2.0".into(),
            _ => {
                let (kind, version) = license.strip_prefix("CC ")?.split_once(' ')?;
                let is_known =
                    kind.starts_with("BY") && version.starts_with(|c: char| c.is_ascii_digit());
                let kind = is_known.then(|| kind.to_lowercase())?;
                format!("https://creativecommons.org/licenses/{kind}/{version}/")
            }
        };
        Some(page)
    }

    /// Who made it, when, and the license: `Gustave Courbet, 1866 · public domain`, or `Photo by Peter Heeling · CC0`.
    /// Empty if nothing is known.
    pub fn by(&self) -> String {
        let author = self.author.as_deref();
        let who = match (author, self.is_photo()) {
            (Some(author), true) => format!("Photo by {author}"),
            (author, _) => {
                let known = author.into_iter().chain(self.year.as_deref());
                Vec::from_iter(known).join(", ")
            }
        };
        let known = Some(who.as_str()).filter(|who| !who.is_empty());
        let known = known.into_iter().chain(self.terms());
        Vec::from_iter(known).join(" · ")
    }
}

/// In one line, as below a picture: `Calm Sea, Gustave Courbet, 1866 · public domain`. A photo needs no title.
impl fmt::Display for Credit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let by = self.by();
        match &self.title {
            Some(title) if !self.is_photo() || by.is_empty() => {
                f.write_str(title)?;
                // Without an artist and a year, only the license follows.
                let has_maker = self.author.is_some() || self.year.is_some();
                if !by.is_empty() {
                    f.write_str(if has_maker { ", " } else { " · " })?;
                }
                f.write_str(&by)
            }
            _ if by.is_empty() => f.write_str(&self.name),
            _ => f.write_str(&by),
        }
    }
}

/// The parts of a picture in the order of [`Role`], each of them once. Only the program knows where its photos come from,
/// so it gives their origins, and that of a background of its own. The others have a method `credit`.
pub fn credits(all: impl IntoIterator<Item = Credit>) -> Vec<Credit> {
    let mut credits = Vec::new();
    for credit in all {
        if !credits.contains(&credit) {
            credits.push(credit);
        }
    }
    credits.sort_by_key(|credit| credit.role);
    credits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Decoration, Scenery, Typeface};

    #[test]
    fn a_line_says_who_made_it_and_what_others_may_do_with_it() {
        for (credit, line) in [
            (
                Scenery::Sea.credit(),
                "Calm Sea, Gustave Courbet, 1866 · public domain",
            ),
            (Scenery::Dunes.credit(), "Photo by Peter Heeling · CC0"),
            (
                Scenery::Ferns.credit(),
                "Photo by N. Lewis, National Park Service · public domain",
            ),
            // Nobody knows the artist or the year.
            (
                Decoration::Fern.credit(),
                "Three fern fronds · public domain",
            ),
            (
                Typeface::Hand.credit(),
                "Caveat, the Caveat Project Authors · SIL Open Font License",
            ),
            (Credit::of(Role::Photo, "heron.jpg"), "heron.jpg"),
        ] {
            assert_eq!(credit.to_string(), line);
        }
        let mut photo = Credit::of(Role::Photo, "heron.jpg");
        photo.license = Some("CC BY 4.0".into());
        assert_eq!(photo.to_string(), "CC BY 4.0");
        photo.author = Some("Ada".into());
        assert_eq!(photo.to_string(), "Photo by Ada · CC BY 4.0");
        let page = "https://creativecommons.org/licenses/by/4.0/";
        assert_eq!(photo.license_page().as_deref(), Some(page));
        // It has a title, but no page and no year.
        photo.title = Some("A pond".into());
        photo.license = Some("CC0 1.0".into());
        assert_eq!(photo.to_string(), "Photo by Ada · CC0");
    }

    #[test]
    fn every_part_is_named_once() {
        let photo = || Credit::of(Role::Photo, "heron.jpg");
        let all = credits([
            Typeface::Book.credit(),
            Decoration::Reeds.credit(),
            photo(),
            Decoration::Kite.credit(),
            Decoration::Reeds.credit(),
            Scenery::River.credit(),
            photo(),
        ]);
        let names = Vec::from_iter(all.iter().map(|credit| &*credit.name));
        assert_eq!(names, ["heron.jpg", "river", "reeds", "kite", "book"]);
    }

    #[test]
    fn a_credit_in_json_has_only_what_is_known() {
        let text = serde_json::to_string(&Decoration::Reeds.credit()).unwrap();
        assert!(text.contains(r#""short":"Reeds","title":"Yellow-breasted Rail""#));
        assert!(!text.contains("null"), "{text}");
        let credit: Credit = serde_json::from_str(&text).unwrap();
        assert_eq!(credit, Decoration::Reeds.credit());
    }
}
