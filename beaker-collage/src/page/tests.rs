use image::Rgba;

use super::*;
use crate::credit::Role;
use crate::{made_up, Decoration, Names, Scenery, Typeface};

/// A piece with this many birds, of which every third is from somebody else.
fn piece(birds: usize, sheets: Vec<Credit>, size: [u32; 2]) -> Piece {
    let sitter = |(k, mut bird): (usize, Bird)| {
        bird.about.names = (k % 4 > 0).then(|| Names {
            english: Some(["Dunlin", "Lesser Black-backed Gull", "Atlantic Puffin"][k % 3].into()),
            scientific: "Larus fuscus".into(),
            ..Names::default()
        });
        let mut credit = Credit::of(Role::Photo, "private/DSC_0001.jpg");
        if k % 3 == 2 {
            credit.author = Some(format!("Ada Example {k}").into());
            credit.license = Some("CC BY 4.0".into());
            credit.source =
                Some(format!("https://photos.example.org/people/ada/{k}-a-bird").into());
        }
        Sitter {
            bird,
            photo: k,
            credit,
            is_large: false,
        }
    };
    let sheet = |(k, credit)| Sheet {
        credit,
        picture: RgbaImage::from_pixel(300 + 90 * (k as u32 % 3), 420, Rgba([200, 190, 160, 255])),
        holds_birds: k == 0,
    };
    Piece {
        picture: RgbaImage::from_pixel(size[0], size[1], Rgba([150, 180, 220, 255])),
        birds: made_up::birds(birds)
            .into_iter()
            .enumerate()
            .map(sitter)
            .collect(),
        sheets: sheets.into_iter().enumerate().map(sheet).collect(),
        font: Some(Typeface::Hand.credit()),
        design: None,
        is_print: false,
        moves: false,
        words: Words {
            title: Some("All the birds that we saw in the garden and on the way to the sea".into()),
            note: Some("For Grandmother, who feeds them every day.".into()),
            ..Words::default()
        },
    }
}

/// The area of a line of text.
fn area(run: &letters::Run) -> Rect {
    let high = run.size * letters::POINT;
    Rect {
        left: run.at.x,
        top: run.at.y - 0.68 * high,
        right: run.at.x + run.width,
        bottom: run.at.y + 0.2 * high,
    }
}

fn overlap(a: &Rect, b: &Rect) -> bool {
    a.left + 0.05 < b.right && b.left + 0.05 < a.right && a.top < b.bottom && b.top < a.bottom
}

#[test]
fn everything_has_a_place_of_its_own_and_everybody_is_named() {
    let plates = || {
        let plants = Decoration::ALL.iter().map(|plant| plant.credit());
        Vec::from_iter([Scenery::Sunset.credit()].into_iter().chain(plants))
    };
    let (wide, tall) = ([1500, 500], [500, 1000]);
    for (birds, sheets, size) in [
        (1, 0, wide),
        (1, 1, tall),
        (2, 4, wide),
        (5, 2, tall),
        (7, 3, [900, 600]),
        (8, 0, wide),
        (20, 3, tall),
        (45, 1, [900, 600]),
        (70, 27, wide),
        (0, 2, tall),
    ] {
        let sheets = Vec::from_iter(plates().into_iter().take(sheets));
        let piece = piece(birds, sheets, size);
        for paper in Paper::ALL {
            let page = piece.page(paper);
            let what = format!(
                "{birds} birds, {} plates, {}",
                piece.sheets.len(),
                paper.name()
            );
            let whole = Rect::of_size(page.size).grown(-4.0);
            let mut shown = Vec::new();
            for side in &page.sides {
                let (mut texts, mut pictures) = (Vec::new(), Vec::new());
                for item in side {
                    let area = match item {
                        Item::Text(run) => {
                            texts.push((area(run), &run.text));
                            area(run)
                        }
                        Item::Picture(source, at) => {
                            shown.push(*source);
                            // Birds have empty corners.
                            let is_bird = matches!(source, Source::Bird(_));
                            let edge = if is_bird {
                                -0.12 * at.size().length()
                            } else {
                                0.0
                            };
                            pictures.push(at.grown(edge));
                            *at
                        }
                    };
                    let is_inside = area.left >= whole.left
                        && area.right <= whole.right
                        && area.top >= whole.top
                        && area.bottom <= whole.bottom;
                    assert!(is_inside, "{what}: {item:?}");
                }
                for (k, (area, text)) in texts.iter().enumerate() {
                    let other = texts[..k].iter().find(|(other, _)| overlap(area, other));
                    assert_eq!(other, None, "{what}: {text}");
                    let covered = pictures.iter().find(|picture| overlap(area, picture));
                    assert_eq!(covered, None, "{what}: {text}");
                }
            }
            shown.sort();
            let all = [Source::Finished].into_iter();
            let all = all.chain((0..birds).map(Source::Bird));
            let all = all.chain((0..piece.sheets.len()).map(Source::Sheet));
            assert_eq!(shown, Vec::from_iter(all), "{what}");

            let runs = page.sides.iter().flatten().filter_map(|item| match item {
                Item::Text(run) => Some(run),
                _ => None,
            });
            let runs = Vec::from_iter(runs);
            let bare = |text: &str| {
                text.replace('\'', "’")
                    .replace(char::is_whitespace, "")
                    .to_lowercase()
            };
            let text = bare(&String::from_iter(runs.iter().map(|run| &*run.text)));
            assert!(
                !text.contains("private") && !text.contains("dsc_0001"),
                "{what}"
            );
            let links = Vec::from_iter(runs.iter().filter_map(|run| run.link.as_deref()));
            let sitters = piece.birds.iter().map(|one| &one.credit);
            for credit in sitters.chain(piece.sheets.iter().map(|sheet| &sheet.credit)) {
                for known in [
                    &credit.author,
                    &credit.year,
                    &credit.museum,
                    &credit.license,
                ] {
                    let known = bare(known.as_deref().unwrap_or_default());
                    assert!(text.contains(&known), "{what}: {known}");
                }
                let source = credit.source.as_deref();
                assert!(
                    source.is_none_or(|source| links.contains(&source)),
                    "{what}"
                );
            }
        }
    }
}

#[test]
fn a_pdf_has_its_pages_links_and_room_for_a_note() {
    let piece = piece(50, vec![Decoration::Reeds.credit()], [60, 40]);
    let page = piece.page(Paper::Letter);
    let pdf = page.pdf();
    assert!(pdf.starts_with(b"%PDF-1.7") && pdf.trim_ascii_end().ends_with(b"%%EOF"));
    let count = |what: &[u8]| pdf.windows(what.len()).filter(|part| *part == what).count();
    assert_eq!(count(&[b' '; ROOM]), 1);
    assert!(page.sides.len() > 1);
    assert_eq!(count(b"/Type /Page\n"), page.sides.len());
    assert!(count(b"(https://photos.example.org/people/ada/2-a-bird)") >= 1);
    assert_eq!(count(b"DSC_0001"), 0);
    assert!(pdf == piece.page(Paper::Letter).pdf());
    assert_eq!(page.picture(0, 20.0).dimensions(), (170, 220));
}

#[test]
fn addresses_are_short_and_readable() {
    for (link, text) in [
        (
            "https://www.nga.gov/artworks/32470/",
            "nga.gov/artworks/32470",
        ),
        ("https://example.org/D%C3%BCrer", "example.org/Dürer"),
        ("https://example.org/100%25%20x", "example.org/100%25%20x"),
        ("https://example.org/%E4%B8%AD", "example.org/%E4%B8%AD"),
    ] {
        assert_eq!(letters::short(link), text);
    }
}
