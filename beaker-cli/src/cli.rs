//! Command-line arguments.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use beaker::detector::Class;
use beaker::models::{Choice, Role};
use beaker::photo::{has_extension, is_photo, is_unreadable, Place, INPUT};
use beaker::pipeline::cores;
use beaker::session::{Device, Options};
use beaker::{series, species};
use clap::builder::{PathBufValueParser, PossibleValue, PossibleValuesParser, TypedValueParser};
use clap::error::{ContextKind, ContextValue, ErrorKind};
use clap::{Args, CommandFactory, Error, Parser, Subcommand};
use clap_verbosity_flag::{Verbosity, WarnLevel};

/// Shown at the end of `beaker --help`.
const EXAMPLES: &str = "\
Examples:
  beaker detect photos/             List the birds in each photo
  beaker identify photos/           Identify the species
  beaker crop --part head photos/   Save a crop of each head
  beaker cutout photo.jpg           Remove the background

Run 'beaker help <command>' to see the options of a command. For more documentation, see
https://github.com/ericphanson/beaker";

#[derive(Parser)]
#[command(
    name = "beaker",
    version,
    about = "Detect, identify, crop and cut out birds in photos, and pick the sharpest shots",
    after_help = EXAMPLES,
    arg_required_else_help = true
)]
pub struct Cli {
    #[command(flatten)]
    pub general: General,

    #[command(subcommand)]
    pub command: Command,
}

/// Parses the command line. If no photos are given and stdin `is_fed`, the command reads them from stdin.
pub fn parse(mut line: Vec<OsString>, is_fed: bool) -> Result<Cli, Error> {
    let error = match Cli::try_parse_from(&line) {
        Err(error) => error,
        cli => return cli,
    };
    let about = |kind| match error.get(kind) {
        Some(ContextValue::String(text)) => text.clone(),
        Some(ContextValue::Strings(texts)) => texts.join(" "),
        _ => String::new(),
    };
    let mut beaker = Cli::command();
    beaker.build();
    match error.kind() {
        ErrorKind::MissingRequiredArgument if about(ContextKind::InvalidArg) == "<PHOTOS>..." => {
            if is_fed {
                line.push(INPUT.into());
                return Cli::try_parse_from(line);
            }
            let mut words = line.iter().skip(1).filter_map(|word| word.to_str());
            let name = words.find(|word| beaker.find_subcommand(word).is_some());
            let command = name.and_then(|name| beaker.find_subcommand_mut(name));
            let command = command.expect("only a subcommand can lack photos");
            let name = command.get_name();
            let text =
                format!("no photos given. To process the current directory, run: beaker {name} .");
            Err(command.error(error.kind(), text))
        }
        ErrorKind::InvalidSubcommand
            if Path::new(&about(ContextKind::InvalidSubcommand)).exists() =>
        {
            let photos = about(ContextKind::InvalidSubcommand);
            let quote = if photos.contains(' ') { "\"" } else { "" };
            let text = format!(
                "'{photos}' is not a command. To detect the birds in it, run: \
                 beaker detect {quote}{photos}{quote}"
            );
            Err(beaker.error(error.kind(), text))
        }
        _ => Err(error),
    }
}

#[derive(Subcommand)]
pub enum Command {
    /// Detect birds, heads, eyes and beaks, measure how sharp each head is, and predict poses and the habitat
    ///
    /// For each photo, this prints the number of birds and how sharp the head is that shows the most: a label (sharp,
    /// soft or blurred), the blur score from 0 (sharp) to 100 (very blurry), and the detail, which is low for blurry
    /// heads as well as for small ones. It also prints whether the birds are flying, in water, on the ground, in
    /// vegetation or on a structure, and the habitat, unless they are uncertain.
    Detect(Detect),
    /// Group shots taken in quick succession into series, and pick the best shot of each
    ///
    /// Shots are ranked by how much detail the bird's head shows, which depends on both its sharpness and its size.
    /// Shots without a visible head come last, and photos without a bird are never kept. Without --output, --xmp or
    /// --sheet, this only prints the results. It never moves or deletes your photos.
    Cull(Cull),
    /// Identify the species of each bird
    Identify(Identify),
    /// Save crops of the birds, or of their heads, eyes or beaks
    ///
    /// Crops are saved as square JPEGs. If the photo is too small for a square, the crop is a rectangle. If the input
    /// is an image with a transparent background, the background is filled with gray. To keep it transparent, save a
    /// single crop as a PNG, for example with -o bird.png.
    Crop(Crop),
    /// Save copies of the photos with bounding boxes drawn on them
    ///
    /// To label the boxes with species names, identify the birds first: beaker identify --json photos/ | beaker
    /// boxes. The copies are saved as JPEGs, scaled down to at most 2048 pixels on the longer side. Transparent
    /// areas are filled with gray.
    Boxes(Boxes),
    /// Remove the background, keeping only the birds
    Cutout(Cutout),
    /// Arrange the birds of many photos in one picture
    ///
    /// Cutouts, which have transparent parts, are used as they are.
    Collage(Collage),
    /// Score the technical quality of whole photos from 0 to 100 (higher is better)
    Quality(Quality),
    /// List the models that beaker uses, or download them for offline use
    Models(Models),
    /// Show the version, the default models, and settings from environment variables
    Version,
}

/// Options shared by all commands.
#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "General options")]
pub struct General {
    /// Device to run the models on
    #[arg(long, global = true, default_value = "auto", value_parser = device())]
    pub device: Device,

    /// Maximum number of CPU threads for running the models; reading and saving photos uses a few more
    /// [default: all cores]
    #[arg(long, global = true, value_name = "N", value_parser = threads)]
    pub threads: Option<usize>,

    /// Disable colored output
    #[arg(long, global = true)]
    pub no_color: bool,

    #[command(flatten)]
    pub verbosity: Verbosity<WarnLevel>,
}

fn device() -> impl TypedValueParser<Value = Device> {
    let auto = PossibleValue::new("auto").help("The fastest available device");
    let names = [auto, "cpu".into(), "coreml".into(), "cuda".into()];
    PossibleValuesParser::new(names).map(|name| match name.as_str() {
        "cpu" => Device::Cpu,
        "coreml" => Device::Coreml,
        "cuda" => Device::Cuda,
        _ => Device::Auto,
    })
}

/// Limited to the number of cores, since thousands of threads would bring the machine to a halt.
fn threads(text: &str) -> Result<usize, String> {
    match text.parse() {
        Ok(0) | Err(_) => Err("expected a whole number of at least 1".into()),
        Ok(threads) => Ok(cores().min(threads)),
    }
}

impl General {
    pub fn session(&self) -> Options {
        Options {
            device: self.device,
            threads: self.threads,
        }
    }
}

/// The photos to process, and how to report the results.
#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Input and output")]
pub struct Photos {
    /// Photos, directories, glob patterns such as "*.jpg", or JSON Lines files written with --json. Use - to read
    /// a photo or JSON Lines from stdin
    #[arg(required = true, value_name = "PHOTOS", help_heading = None)]
    pub photos: Vec<PathBuf>,

    /// Search directories recursively
    #[arg(short, long)]
    pub recursive: bool,

    /// Print the results as JSON Lines, with one record per photo
    #[arg(long)]
    pub json: bool,

    /// Only exit with status 1 if all photos fail (default: if any of them fails)
    #[arg(long)]
    pub permissive: bool,
}

/// Where to save the images that a command creates for each photo.
#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Input and output")]
pub struct Output {
    /// Output directory (default: next to each photo). With --recursive, the subdirectory structure is preserved.
    /// If there is only one image to save, this can also be a .png or .jpg file, or - for stdout
    #[arg(short, long, value_name = "PATH", value_parser = PathBufValueParser::new().try_map(target))]
    pub output: Option<Target>,
}

/// The destination given with `-o`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    Folder(PathBuf),
    File(PathBuf),
    StandardOutput,
}

impl Target {
    /// Whether it can only hold one image.
    pub fn is_single(&self) -> bool {
        !matches!(self, Target::Folder(_))
    }

    pub fn is_png(&self) -> bool {
        matches!(self, Target::File(path) if has_extension(path, &["png"]))
    }

    pub fn is_jpeg(&self) -> bool {
        matches!(self, Target::File(_)) && !self.is_png()
    }
}

/// Options to replace the default model.
#[derive(Args, Debug, Clone, Default)]
#[command(next_help_heading = "Model options")]
pub struct ModelArgs {
    /// Use this ONNX file instead of the default model
    #[arg(long, value_name = "FILE", conflicts_with = "model_url")]
    pub model_path: Option<PathBuf>,

    /// Download an ONNX file from this URL and use it instead of the default model
    #[arg(long, value_name = "URL")]
    pub model_url: Option<String>,

    /// Expected MD5 checksum of the file at --model-url
    #[arg(long, value_name = "MD5", requires = "model_url")]
    pub model_checksum: Option<String>,
}

impl ModelArgs {
    /// Options on the command line take precedence over environment variables.
    pub fn choice(&self, role: Role) -> Choice {
        let from_env = Choice::from_env(role);
        if self.model_path.is_none() && self.model_url.is_none() {
            return from_env;
        }
        Choice {
            path: self.model_path.clone(),
            url: self.model_url.clone(),
            md5: self.model_checksum.clone(),
            names: [
                "--model-path",
                "--model-url",
                "--model-checksum",
                &from_env.names[3],
            ]
            .map(String::from),
            cache: from_env.cache,
        }
    }
}

/// Options for the bird detector.
#[derive(Args, Debug, Clone, Copy)]
pub struct Search {
    /// Minimum confidence for birds, from 0 to 1. Birds below 0.7 are marked as doubtful [default: 0.5]
    #[arg(long, value_name = "FRACTION", value_parser = fraction)]
    pub confidence: Option<f32>,

    /// Also run the detector on overlapping tiles of the photo, to find birds that are small in the frame. This
    /// is slower and gives more false positives. It has no effect if the longer side of the photo is 1035 pixels
    /// or less
    #[arg(long)]
    pub small_birds: bool,

    /// Run the detector again on close-ups of the 8 largest birds, to find more of their eyes (slower)
    #[arg(long)]
    pub close_ups: bool,
}

impl Search {
    pub fn options(&self) -> beaker::detector::Options {
        beaker::detector::Options {
            confidence: self.confidence,
            tiles: self.small_birds,
            close_ups: if self.close_ups { 8 } else { 0 },
        }
    }
}

#[derive(Args, Debug, Clone)]
pub struct Detect {
    #[command(flatten)]
    pub search: Search,

    #[command(flatten)]
    pub photos: Photos,

    #[command(flatten)]
    pub model: ModelArgs,
}

#[derive(Args, Debug, Clone)]
pub struct Crop {
    /// What to crop: bird, head, eye, beak or all. Separate several parts with commas
    #[arg(long, value_name = "PARTS", value_delimiter = ',', value_parser = parts, default_value = "bird")]
    pub part: Vec<Parts>,

    /// Margin to add on each side of the bounding box, as a fraction of its longer side
    #[arg(long, value_name = "FRACTION", default_value_t = 0.25)]
    pub padding: f32,

    #[command(flatten)]
    pub search: Search,

    #[command(flatten)]
    pub to: Output,

    #[command(flatten)]
    pub photos: Photos,
}

#[derive(Args, Debug, Clone)]
pub struct Boxes {
    #[command(flatten)]
    pub search: Search,

    #[command(flatten)]
    pub to: Output,

    #[command(flatten)]
    pub photos: Photos,
}

#[derive(Args, Debug, Clone)]
pub struct Cutout {
    /// Fill the background with a color, such as white, "#d0e8f0" or 208,232,240, and save a JPEG instead of a
    /// transparent PNG
    #[arg(long, value_name = "COLOR", alias = "background-color", value_parser = color)]
    pub background: Option<[u8; 3]>,

    /// Crop the result to the birds, leaving a margin of 5%
    #[arg(long)]
    pub trim: bool,

    /// Also save the mask, as a PNG with the birds in white
    #[arg(long, alias = "save-mask")]
    pub mask: bool,

    /// Cut out the main subject of the photo, even if it is not a bird
    #[arg(long)]
    pub any_subject: bool,

    #[command(flatten)]
    pub search: Search,

    #[command(flatten)]
    pub to: Output,

    #[command(flatten)]
    pub photos: Photos,

    #[command(flatten)]
    pub model: ModelArgs,
}

#[derive(Args, Debug, Clone)]
pub struct Cull {
    /// Maximum time between two consecutive shots of a series. A change in focal length by more than a factor of 2
    /// also starts a new series
    #[arg(long, value_name = "SECONDS", default_value_t = series::GAP)]
    pub gap: f64,

    /// Number of shots to keep from each series, best first
    #[arg(long, value_name = "N", default_value_t = series::KEEP, value_parser = clap::value_parser!(u16).range(1..))]
    pub keep: u16,

    /// Reject shots in which no head has at least this much detail, even if nothing is left of the series.
    /// `beaker detect` prints the detail. There is no limit by default: in our test, a limit of 11.5 rejected 78% of
    /// the blurry shots (95% confidence interval: 63 to 89%), but also 8% of the good ones (3 to 15%). It
    /// rejects many more good shots if the photos were scaled down.
    #[arg(long, value_name = "DETAIL")]
    pub min_detail: Option<f32>,

    /// Save an HTML page that shows the shots of each series side by side. Look at it before you delete anything,
    /// because beaker does not notice bad poses or hidden heads
    #[arg(long, value_name = "FILE")]
    pub sheet: Option<PathBuf>,

    /// Save star ratings to an XMP sidecar file (PHOTO.xmp) next to each photo: 5 for the photos to keep, 1 for the
    /// others, and none if there is no bird. Ratings that you set in beaker-gui are not changed
    #[arg(long)]
    pub xmp: bool,

    /// Copy the photos to keep to this directory, along with their raw files. The subdirectory structure is preserved
    #[arg(short, long, value_name = "DIR", value_parser = PathBufValueParser::new().try_map(folder))]
    pub output: Option<PathBuf>,

    #[command(flatten)]
    pub search: Search,

    #[command(flatten)]
    pub photos: Photos,

    #[command(flatten)]
    pub model: ModelArgs,
}

#[derive(Args, Debug, Clone)]
pub struct Identify {
    /// Location to assume for photos without GPS data, in degrees, such as 52.37,4.9 or -33.86,151.21. The
    /// identification is more accurate when the location is known
    #[arg(long, value_name = "LAT,LON", allow_hyphen_values = true, value_parser = place)]
    pub near: Option<Place>,

    /// Ignore where the photos were taken. Use this for birds in zoos and aviaries, and for pets
    #[arg(long, conflicts_with = "near")]
    pub anywhere: bool,

    /// Target accuracy of the reported names, in percent. With 95, beaker reports more species, but also more
    /// wrong ones. With 98, it falls back to the genus or family more often
    // Even at 95, a single name can be a guess: if the location is known, a probability of 42% is enough.
    #[arg(long, value_name = "PERCENT", default_value = species::SURE, value_parser = ["95", "98"])]
    pub sure: String,

    /// Only report these birds, and skip photos without them. Accepts English and scientific names, or whole
    /// words from them, such as osprey,"gray heron",larus
    #[arg(long, value_name = "NAMES", value_delimiter = ',', value_parser = bird_name)]
    pub only: Vec<String>,

    /// Write the English and scientific names of the species as keywords to an XMP sidecar file (PHOTO.xmp)
    /// next to each photo
    #[arg(long)]
    pub xmp: bool,

    #[command(flatten)]
    pub search: Search,

    #[command(flatten)]
    pub photos: Photos,

    #[command(flatten)]
    pub model: ModelArgs,
}

#[derive(Args, Debug, Clone)]
pub struct Collage {
    /// Save the collage here, as .png or .jpg; `-` is standard output
    #[arg(
        short,
        long,
        value_name = "FILE",
        default_value = "collage.png",
        value_parser = PathBufValueParser::new().try_map(picture)
    )]
    pub output: Target,

    /// Width and height in pixels. The collage gets smaller, in the same shape, rather than show
    /// birds larger than in their photos
    #[arg(long, value_name = "WIDTHxHEIGHT", default_value = "3000x2000", value_parser = size)]
    pub size: [u32; 2],

    /// A colour, such as white, "#d0e8f0" or 208,232,240, or transparent
    #[arg(long, value_name = "COLOUR", default_value = "white", value_parser = background)]
    pub background: Background,

    /// Another number gives another arrangement
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub seed: u64,

    #[command(flatten)]
    pub search: Search,

    #[command(flatten)]
    pub photos: Photos,
}

#[derive(Args, Debug, Clone)]
pub struct Quality {
    #[command(flatten)]
    pub photos: Photos,

    #[command(flatten)]
    pub model: ModelArgs,
}

#[derive(Args, Debug, Clone)]
pub struct Models {
    /// Download all models that have not been downloaded yet
    #[arg(long)]
    pub download: bool,
}

fn target(path: PathBuf) -> Result<Target, &'static str> {
    if path == Path::new("-") {
        Ok(Target::StandardOutput)
    } else if path.is_dir() {
        Ok(Target::Folder(path))
    } else if has_extension(&path, &["png", "jpg", "jpeg"]) {
        Ok(Target::File(path))
    } else if is_photo(&path) || is_unreadable(&path) || path.exists() {
        Err("expected a directory, or a file ending in .png or .jpg")
    } else {
        Ok(Target::Folder(path))
    }
}

fn folder(path: PathBuf) -> Result<PathBuf, &'static str> {
    match target(path) {
        Ok(Target::Folder(path)) => Ok(path),
        _ => Err("expected a directory, because this can be several photos"),
    }
}

fn picture(path: PathBuf) -> Result<Target, &'static str> {
    match target(path) {
        Ok(Target::Folder(_)) | Err(_) => Err("name the picture to make: end it in .png or .jpg"),
        picture => picture,
    }
}

/// One entry of `--part`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Parts {
    All,
    One(Class),
}

impl Parts {
    pub fn includes(self, class: Class) -> bool {
        self == Parts::All || self == Parts::One(class)
    }
}

fn parts(text: &str) -> Result<Parts, String> {
    let text = text.trim().to_lowercase();
    if text == "all" {
        return Ok(Parts::All);
    }
    Class::ALL
        .into_iter()
        .find(|class| class.name() == text)
        .map(Parts::One)
        .ok_or_else(|| "expected bird, head, eye, beak or all".to_string())
}

fn bird_name(text: &str) -> Result<String, String> {
    if species::words(text).is_empty() {
        return Err("expected the name of a bird, such as osprey".to_string());
    }
    Ok(text.trim().to_string())
}

fn fraction(text: &str) -> Result<f32, String> {
    match text.parse::<f32>() {
        Ok(value) if (0.0..=1.0).contains(&value) => Ok(value),
        _ => Err("expected a number from 0 to 1".to_string()),
    }
}

fn place(text: &str) -> Result<Place, String> {
    let degrees: Vec<f64> = (text.split(','))
        .map_while(|part| part.trim().parse().ok())
        .collect();
    match degrees[..] {
        [latitude, longitude] => Place::new(latitude, longitude),
        _ => None,
    }
    .ok_or("expected latitude and longitude in degrees, such as 52.37,4.9 or -33.86,151.21".into())
}

/// What is behind the birds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Background {
    Transparent,
    Plain([u8; 3]),
}

fn background(text: &str) -> Result<Background, String> {
    if text.trim().eq_ignore_ascii_case("transparent") {
        return Ok(Background::Transparent);
    }
    color(text).map(Background::Plain)
}

fn size(text: &str) -> Result<[u32; 2], String> {
    let sides: Vec<u32> = (text.split(['x', 'X']))
        .map_while(|side| side.trim().parse().ok())
        .collect();
    match sides[..] {
        [width, height] if width.min(height) < 100 => Err("at least 100x100".to_string()),
        // A JPEG cannot be longer.
        [width, height] if width.max(height) > 65_535 => Err("at most 65535 a side".to_string()),
        // More would need more memory than most machines have.
        [width, height] if u64::from(width) * u64::from(height) > 200_000_000 => {
            Err("at most 200 megapixels".to_string())
        }
        [width, height] => Ok([width, height]),
        _ => Err("expected width and height, such as 3000x2000".to_string()),
    }
}

/// Parses a color name, `#rgb`, `#rrggbb` or `r,g,b`.
fn color(text: &str) -> Result<[u8; 3], String> {
    let text = text.trim().to_lowercase();
    let named = [
        ("white", [255; 3]),
        ("black", [0; 3]),
        ("gray", [128; 3]),
        ("grey", [128; 3]),
        ("green", [0, 177, 64]),
        ("blue", [0, 71, 187]),
    ];
    if let Some((_, value)) = named.iter().find(|(name, _)| *name == text) {
        return Ok(*value);
    }
    let wrong = || "expected white, black, gray, green, blue, #rrggbb or r,g,b".to_string();
    let numbers: Vec<u8> = if let Some(hex) = text.strip_prefix('#') {
        let wide: String = match hex.len() {
            3 => hex.chars().flat_map(|c| [c, c]).collect(),
            6 => hex.to_string(),
            _ => return Err(wrong()),
        };
        let value = u32::from_str_radix(&wide, 16).map_err(|_| wrong())?;
        value.to_be_bytes()[1..].to_vec()
    } else {
        text.split(',')
            .map(|part| part.trim().parse::<u8>())
            .collect::<Result<_, _>>()
            .map_err(|_| wrong())?
    };
    numbers.try_into().map_err(|_| wrong())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_command_line_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn photos_can_come_from_stdin() {
        let parse = |line: &str, is_fed| {
            let words = Vec::from_iter(line.split(' ').map(OsString::from));
            super::parse(words, is_fed).map(|cli| match cli.command {
                Command::Cull(cull) => cull.photos.photos,
                _ => panic!(),
            })
        };
        for (line, photos) in [
            ("beaker cull --gap 5", "-"),
            ("beaker --no-color cull", "-"),
            ("beaker cull a.jpg", "a.jpg"),
        ] {
            assert_eq!(parse(line, true).unwrap(), [Path::new(photos)]);
        }
        for (line, hint) in [
            (
                "beaker --no-color cull",
                "beaker cull .\n\nUsage: beaker cull [OPTIONS]",
            ),
            (
                "beaker src",
                "To detect the birds in it, run: beaker detect src",
            ),
            ("beaker cul", "'cull'"),
        ] {
            let error = parse(line, false).unwrap_err();
            assert_eq!(error.exit_code(), 2);
            assert!(error.to_string().contains(hint), "{error}");
        }
    }

    #[test]
    fn general_options_go_before_or_after_the_command() {
        for line in [
            ["beaker", "--no-color", "detect", "a.jpg"],
            ["beaker", "detect", "a.jpg", "--no-color"],
        ] {
            assert!(Cli::try_parse_from(line).unwrap().general.no_color);
        }
    }

    #[test]
    fn there_are_never_more_threads_than_cores() {
        assert_eq!(threads("1"), Ok(1));
        assert_eq!(threads("65535"), Ok(cores()));
        for text in ["0", "-1", "two", ""] {
            assert!(threads(text).is_err(), "{text}");
        }
    }

    #[test]
    fn colors_in_every_notation() {
        for text in ["#d0e8f0", "208,232,240", " 208, 232, 240 "] {
            assert_eq!(color(text), Ok([208, 232, 240]));
        }
        assert_eq!(color("#FFF"), Ok([255; 3]));
        for text in ["", "#ff", "1,2", "1,2,3,4", "256,0,0", "whit", "#éé"] {
            assert!(color(text).is_err(), "{text}");
        }
    }

    #[test]
    fn sizes_have_limits() {
        assert_eq!(size("3000x2000"), Ok([3000, 2000]));
        assert_eq!(size("800 X 600"), Ok([800, 600]));
        for text in [
            "3000",
            "axb",
            "3x2x1",
            "-5x5",
            "20x3000",
            "99999x1000",
            "60000x60000",
            "3000x2000px",
        ] {
            assert!(size(text).is_err(), "{text}");
        }
    }

    #[test]
    fn a_place_may_be_south_or_west() {
        let near = |text| {
            let cli = Cli::try_parse_from(["beaker", "identify", "--near", text, "a.jpg"]);
            match cli.map(|cli| cli.command) {
                Ok(Command::Identify(identify)) => identify.near,
                _ => None,
            }
        };
        assert_eq!(near("-33.86,151.21"), Place::new(-33.86, 151.21));
        assert_eq!(near("40.7, -74"), Place::new(40.7, -74.0));
        for text in [
            "52", "52,4,3", "52,", "north,4", "91,0", "0,181", "nan,1", "0,0",
        ] {
            assert_eq!(near(text), None, "{text}");
        }
    }

    #[test]
    fn crops_accept_a_list() {
        let parts = |line: &str| match Cli::try_parse_from(line.split(' ')).map(|cli| cli.command) {
            Ok(Command::Crop(crop)) => Some(crop.part),
            _ => None,
        };
        let [bird, head, eye] = [Class::Bird, Class::Head, Class::Eye].map(Parts::One);
        assert_eq!(parts("beaker crop a.jpg"), Some(vec![bird]));
        let list = parts("beaker crop --part head,Eye a.jpg");
        assert_eq!(list, Some(vec![head, eye]));
        assert_eq!(parts("beaker crop --part wing a.jpg"), None);
    }
}
