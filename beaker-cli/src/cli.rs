//! Command-line arguments.

use std::collections::BTreeSet;
use std::ffi::OsString;
use std::iter::once;
use std::path::{Path, PathBuf};

use beaker::animation::live::Kind;
use beaker::animation::scene::Plot;
use beaker::animation::{self, Lively, Side, Wind, SECONDS};
use beaker::collage::dial::Scale;
use beaker::collage::page::Paper;
use beaker::collage::pattern::kaleidoscope::{Kaleidoscope, Way};
use beaker::collage::print::{Inks, Technique, INKS};
use beaker::collage::title::{Edge, Spot, Title};
use beaker::collage::{
    Decoration, Design, Dial, Gaze, Layout, Pattern, Point, Scenery, Shape, Typeface,
};
use beaker::detector::Class;
use beaker::models::{Choice, Role};
use beaker::photo::{has_extension, is_photo, is_unreadable, Place, INPUT};
use beaker::pipeline::cores;
use beaker::session::{Device, Options};
use beaker::{series, species};
use clap::builder::{PathBufValueParser, PossibleValue, PossibleValuesParser, TypedValueParser};
use clap::error::{ContextKind, ContextValue, ErrorKind};
use clap::parser::ValueSource;
use clap::{value_parser, Args, CommandFactory, Error, FromArgMatches, Id, Parser, Subcommand};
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

/// Like [`Cli::try_parse_from`], but [`Animate`] also knows which options somebody has typed.
fn read(line: &[OsString]) -> Result<Cli, Error> {
    let matches = Cli::command().try_get_matches_from(line)?;
    let cli = Cli::from_arg_matches(&matches);
    let mut cli = cli.map_err(|error| error.format(&mut Cli::command()))?;
    if let (Command::Animate(args), Some((_, matches))) = (&mut cli.command, matches.subcommand()) {
        let is_typed =
            |id: &&Id| matches.value_source(id.as_str()) == Some(ValueSource::CommandLine);
        args.typed = matches.ids().filter(is_typed).map(Id::to_string).collect();
    }
    Ok(cli)
}

/// Parses the command line. If no photos are given and stdin `is_fed`, the command reads them from stdin.
pub fn parse(mut line: Vec<OsString>, is_fed: bool) -> Result<Cli, Error> {
    let error = match read(&line) {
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
                return read(&line);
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
    /// For each photo, this prints the number of birds and how sharp the head is that shows the most: the blur score
    /// from 0 (sharp) to 100 (very blurry), and the detail, which is low for blurry heads as well as for small ones. If
    /// the head is clearly sharp or clearly blurred, it is labeled as such. This also prints whether the birds are
    /// flying, in water, on the ground, in vegetation or on a structure, and the habitat, unless they are uncertain.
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
    Collage(Box<Collage>),
    /// Make an animated GIF in which the birds of many photos move
    ///
    /// The birds move through a scene, and each one does what it did in its photo: some fly, and others swim, walk or sit on a
    /// wire. Their species decide how large they are and how they fly and walk. Beaker chooses a background that suits them. With
    /// --layout, they move in their places in a collage instead. Cutouts, which have transparent parts, are used as they are.
    Animate(Box<Animate>),
    /// Score the technical quality of whole photos from 0 to 100 (higher is better)
    Quality(Quality),
    /// List the models that beaker uses, or download them for offline use
    Models(Models),
    /// List the backgrounds and decorations that come with beaker, with their artists and sources
    Pictures(Pictures),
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
    /// What kind of file for a website it is, if it is one.
    pub fn live(&self) -> Option<Kind> {
        let is =
            |extension| matches!(self, Target::File(path) if has_extension(path, &[extension]));
        match (is("js"), is("html")) {
            (true, _) => Some(Kind::Script),
            (_, true) => Some(Kind::Page),
            _ => None,
        }
    }

    /// Whether it can only hold one image.
    pub fn is_single(&self) -> bool {
        !matches!(self, Target::Folder(_))
    }

    pub fn is_png(&self) -> bool {
        matches!(self, Target::File(path) if has_extension(path, &["png"]))
    }

    pub fn is_svg(&self) -> bool {
        matches!(self, Target::File(path) if has_extension(path, &["svg"]))
    }

    pub fn is_jpeg(&self) -> bool {
        matches!(self, Target::File(_)) && !self.is_png() && !self.is_svg()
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
            ..from_env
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
    /// is slower and gives more false positives. It has no effect if the longer side of the photo is 1150 pixels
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
    /// Also find the joints of each bird, such as its neck, feet and wing tips. They are only in the output of --json. This
    /// runs the detector again for every 8 birds and for each small bird, always on the CPU
    #[arg(long, requires = "json")]
    pub joints: bool,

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

    /// Split each series by how the bird holds itself, and keep the best shot of each pose. Shots in which it faces
    /// another way, or its head is somewhere else, become separate series. This keeps more photos (a third more in our
    /// test), and works best with one bird per photo. If you photograph one bird at a time, try it with --gap 30
    #[arg(long)]
    pub by_pose: bool,

    /// Number of shots to keep from each series, best first. With `all`, only --min-detail limits which ones are kept
    #[arg(long, value_name = "N|all", default_value_t = series::KEEP, value_parser = number_to_keep)]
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
    pub location: Option<Place>,

    /// Ignore where the photos were taken. Use this for birds in zoos and aviaries, and for pets
    #[arg(long, conflicts_with = "location")]
    pub ignore_location: bool,

    /// Target accuracy of the reported names, in percent. With 95, beaker reports more species, but also more
    /// wrong ones. With 98, it falls back to the genus or family more often
    // Even at 95, a single name can be a guess: if the location is known, a probability of 42% is enough.
    #[arg(long, value_name = "PERCENT", default_value = species::SURE, value_parser = ["95", "98"])]
    pub accuracy: String,

    /// Only report these birds, and skip photos without them. Accepts English and scientific names of species, genera and
    /// families, or whole words from them, such as osprey,"gray heron",parrot,larus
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
    /// Save the collage here, as .png, .jpg or .svg; `-` is standard output. In an SVG, each bird is an object that you can move in a drawing program
    #[arg(
        short,
        long,
        value_name = "FILE",
        default_value = "collage.png",
        value_parser = PathBufValueParser::new().try_map(collage)
    )]
    pub output: Target,

    /// Width and height in pixels. If the photos have too few pixels for this size, the
    /// collage is smaller and keeps its proportions, unless you use --print
    #[arg(long, value_name = "WIDTHxHEIGHT", default_value = "3000x2000", value_parser = size)]
    pub size: [u32; 2],

    /// How the birds are arranged. The last seven are patterns, which repeat the birds that suit them best.
    /// [default: rosette for one bird, pairs for two, packed for more]
    #[arg(long, value_parser = layout())]
    pub layout: Option<Arranged>,

    /// The letters or numbers that the birds fill with --layout text, such as 2026
    #[arg(long, value_name = "TEXT", required_if_eq("layout", "text"))]
    pub text: Option<String>,

    #[command(flatten)]
    pub title: Titling,

    /// Use the bird in this photo, which must be one of the PHOTOS, for the middle of --layout stare, the outline of
    /// silhouette, the large bird of mosaic, or as the only bird of another pattern. By default, beaker chooses the bird.
    /// Repeat the option for up to three birds in rosette, four in fit, and one for each row of border
    #[arg(long, value_name = "PHOTO", value_parser = PathBufValueParser::new().try_map(file))]
    pub main: Vec<PathBuf>,

    /// Fine-tune the layout, such as rings=2,lean=20
    #[arg(
        long,
        value_name = "NAME=VALUE",
        value_delimiter = ',',
        value_parser = adjustment,
        long_help = adjustments()
    )]
    pub adjust: Vec<(Dial, f32)>,

    /// Leave out the names below the birds with --layout class and plate, and don't identify the birds
    #[arg(long)]
    pub no_names: bool,

    /// Where the birds look: one-way (all to the same side), left, right, in (at the center, or at each
    /// other in pairs and on wires), out, around (one behind the other), as-photographed, or a point of the
    /// canvas. For example, 0.5,0 is the middle of the top edge. By default, this depends on the layout
    #[arg(long, value_name = "WHERE", value_parser = gaze)]
    pub gaze: Option<Gaze>,

    /// Turn birds by at most this many degrees, from 0 to 180, to make them look there or fit together. By default,
    /// this depends on the layout: 22 for packed, 45 for ring, 12 for fit
    #[arg(long, value_name = "DEGREES", value_parser = turn)]
    pub max_turn: Option<f32>,

    /// Never swap left and right in a bird. This does not work with --layout flower, and with tiles only if you --adjust
    /// symmetry=p6, p4 or p3
    #[arg(long)]
    pub no_mirror: bool,

    /// Gap between the birds, in percent of their size. With a negative number, such as -12, they
    /// overlap, but don't cover each other's faces. By default, this depends on the layout: 6 for packed,
    /// -40 for group and class, 12 for fit
    #[arg(long, value_name = "PERCENT", allow_negative_numbers = true, value_parser = spacing)]
    pub spacing: Option<f32>,

    /// How often a pattern repeats: birds in each ring of a rosette, petals of a flower, flowers from side to side with
    /// tiles, rows with border, or about how many birds with fit, escher and mosaic
    #[arg(long, value_name = "N", value_parser = value_parser!(u16).range(1..=5000))]
    pub copies: Option<u16>,

    /// The piece of the photo that --layout flower and tiles repeat. X,Y is the point that becomes the middle of a
    /// flower, and SIZE the length of a petal, all as fractions of the width of the photo, from its top left corner.
    /// ANGLE is the direction of the petal in the photo: 0 is right and 90 down. For example, 0.4,0.25,0.15,180. The
    /// symmetry of tiles can follow: p6m, the default, p6, p4m, p3m1, p4g, p31m, p4, p3, cmm or pmm. Without this option,
    /// beaker chooses the piece
    #[arg(long, value_name = "X,Y,SIZE,ANGLE", allow_hyphen_values = true, value_parser = piece)]
    pub piece: Option<Kaleidoscope>,

    /// Width of the white border around each bird, in percent of its size; 0 for none. [default: 2.2, 0.8 on a picture,
    /// or 0 in branch and patterns]
    #[arg(long, value_name = "PERCENT", value_parser = border)]
    pub border: Option<f32>,

    /// Darkness of the shadows, in percent; 0 for none. [default: 100, or 0 in branch and patterns]
    #[arg(long, value_name = "PERCENT", value_parser = shadow)]
    pub shadow: Option<f32>,

    /// A color, such as white, "#d0e8f0" or 208,232,240, two colors from top to bottom, such as "#8fb7d3 to white", transparent, or
    /// auto for a color that suits the birds.
    /// With --layout flower and tiles, auto is the background of the photo, with branch a painting, and with scene a landscape that
    /// suits the birds. Or a picture:
    /// one that comes with beaker, such as sky, river or snow (`beaker pictures` lists them), picture for one of these that suits
    /// the birds, or a file of your own
    #[arg(long, value_name = "COLOR|PICTURE", default_value = "auto", value_parser = background)]
    pub background: Background,

    /// Put plants and other things from old paintings around the birds: some that suit them (auto), or yours, such as
    /// reeds,moon. Beaker finds a place for each: lilies, reeds, marigold, iris, grass, phlox, mushrooms, campion,
    /// poppies, thistle, cactus, fern, pine, shells, log, stump, rock, larch, jessamine, winterberry, willow, alder,
    /// ardisia, nutmeg, apple, fir, oak, protium, mango, cacao, maple, kite, balloon or moon. With --layout scene, birds sit on
    /// them, so only some are possible
    #[arg(long, value_name = "auto|NAMES", value_parser = decorations)]
    pub decorations: Option<Decorations>,

    /// Color of the paper behind the birds with --layout heart, text and silhouette, and around the photo
    /// with --layout class. [default: red for shapes, white for class]
    #[arg(long, value_name = "COLOR", value_parser = color)]
    pub paper: Option<[u8; 3]>,

    /// Print the collage in a few inks, without borders and shadows
    #[arg(long, value_name = "TECHNIQUE", value_parser = technique())]
    pub print: Option<Technique>,

    /// How many inks or lines the print has, from 1 to 4, or which: colors such as "#1f3a93", or names of printing inks
    /// such as yellow,medium-blue. By default, they suit the birds
    #[arg(long, value_name = "N|COLORS", requires = "print", value_parser = inks)]
    pub inks: Option<Inks>,

    /// Another number gives another arrangement, and other inks
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub seed: u64,

    /// Also write beside the birds why they are there, so large and turned like that, as far as there is room. The output of
    /// --json has all reasons, also without this option, and those of the birds that are left out
    #[arg(long)]
    pub explain: bool,

    #[command(flatten)]
    pub page: PageOfCredits,

    #[command(flatten)]
    pub search: Search,

    #[command(flatten)]
    pub photos: Photos,
}

/// How the birds of a collage are arranged.
#[derive(Debug, Clone, PartialEq)]
pub enum Arranged {
    /// In places of a landscape that suit them, as in `beaker animate`.
    Scene,
    Design(Design),
}

impl Collage {
    pub fn is_scene(&self) -> bool {
        self.layout == Some(Arranged::Scene)
    }

    /// `None` for a scene, and if beaker chooses the design.
    pub fn design(&self) -> Option<&Design> {
        match &self.layout {
            Some(Arranged::Design(design)) => Some(design),
            _ => None,
        }
    }
}

/// What is written above or below the birds.
#[derive(Args, Debug, Clone, Default)]
pub struct Titling {
    /// Write a title above the birds, such as "Birds of 2026". Patterns have none
    #[arg(long, value_name = "TEXT")]
    title: Option<String>,

    /// Font of the title [default: book]
    #[arg(long, requires = "title", value_parser = one_of(Typeface::ALL, Typeface::name))]
    font: Option<Typeface>,

    /// Size of the title in percent of the usual one, from 50 to 300. A large title can have several lines, and a long one
    /// is smaller if it has to be
    #[arg(long, value_name = "PERCENT", requires = "title", value_parser = title_size)]
    title_size: Option<f32>,

    /// Color of the title. By default, it is dark or light, depending on the background
    #[arg(long, value_name = "COLOR", requires = "title", value_parser = color)]
    title_color: Option<[u8; 3]>,

    /// Where the title is [default: top]
    #[arg(long, requires = "title", value_parser = one_of(&Spot::ALL, Spot::name))]
    title_place: Option<Spot>,

    /// Put an outline or a shadow around the letters, so that they stand out [default: auto]
    #[arg(long, requires = "title", value_parser = one_of(&Edge::ALL, Edge::name))]
    title_edge: Option<Edge>,
}

impl Titling {
    pub fn title(&self) -> Option<Title> {
        let text = self.title.clone()?;
        Some(Title {
            text,
            font: self.font.unwrap_or_default(),
            size: self.title_size.unwrap_or(1.0),
            color: self.title_color,
            spot: self.title_place.unwrap_or_default(),
            edge: self.title_edge.unwrap_or_default(),
        })
    }
}

/// A page that names the parts of a collage.
#[derive(Args, Debug, Clone, Default)]
#[command(next_help_heading = "Page of credits")]
pub struct PageOfCredits {
    /// Also save a page to print and to lie beside the collage, as .pdf or .png. It shows the birds, and the whole plates and
    /// paintings that the plants and the background come from, and says who made them
    #[arg(
        long,
        value_name = "FILE",
        value_parser = PathBufValueParser::new().try_map(page)
    )]
    pub credits: Option<PathBuf>,

    /// Title of the page. By default, it is the one in the picture, or says what the picture shows
    #[arg(long, value_name = "TEXT", requires = "credits")]
    pub credits_title: Option<String>,

    /// A sentence below the title, for example for whom the collage is
    #[arg(long, value_name = "TEXT", requires = "credits")]
    pub credits_note: Option<String>,

    /// Who took the photos. Photos with a `credit` in their JSON records keep their own names
    #[arg(long, value_name = "NAME", requires = "credits")]
    pub credits_name: Option<String>,

    /// Size of the paper
    #[arg(
        long,
        requires = "credits",
        default_value = "a4",
        value_parser = one_of(&Paper::ALL, Paper::name)
    )]
    pub credits_paper: Paper,

    /// White paper, instead of a pale color that suits the collage
    #[arg(long, requires = "credits")]
    pub credits_white: bool,
}

/// What an option says about the birds of a scene, for example how many times as often as usual they move.
#[derive(Debug, Clone)]
pub struct Said<T> {
    /// The photo that shows these birds. `None` stands for all birds.
    pub photo: Option<PathBuf>,
    pub what: T,
}

#[derive(Args, Debug, Clone)]
#[command(mut_arg("photos", |photos| photos.required(false).required_unless_present("plan")))]
pub struct Animate {
    /// Save the animation here. A .gif can be used everywhere; `-` writes one to standard output. A .js is a script that draws the
    /// animation on a website, which is smaller, smoother and sharper, and an .html is a page with it. See
    /// docs/guide/website.md
    #[arg(
        short,
        long,
        value_name = "FILE",
        default_value = "animation.gif",
        value_parser = PathBufValueParser::new().try_map(animation)
    )]
    pub output: Target,

    /// Width and height in pixels, at most 2000 a side. Twice as many pixels make the file about twice as large
    #[arg(long, value_name = "WIDTHxHEIGHT", default_value = "840x560", value_parser = frame_size)]
    pub size: [u32; 2],

    /// Length of the animation, which then starts again. A GIF has at most 60 seconds. For a website, the default is 120
    #[arg(long, value_name = "SECONDS", default_value_t = SECONDS, value_parser = seconds)]
    pub seconds: f32,

    /// How often the birds do something, compared with what is usual: 2 is twice as often, and 0 is never, so that they only
    /// breathe, blink and sway a little. Usually, one of them does something every one or two seconds, no matter how many there are.
    /// For a single bird, add the photo that it is in, which must be one of the PHOTOS, such as osprey.jpg=3. This comes on
    /// top of the number for all birds, and the others don't move more often because of it
    #[arg(long, value_name = "[PHOTO=]TIMES", value_parser = often)]
    pub often: Vec<Said<f32>>,

    /// How large the movements of their bodies are, compared with what is usual, from 0 to 1.5. For a single bird, add its
    /// photo, such as osprey.jpg=1.5
    #[arg(long, value_name = "[PHOTO=]TIMES", value_parser = much)]
    pub much: Vec<Said<f32>>,

    /// How fast they move, compared with what is usual, from 0.25 to 2
    #[arg(long, value_name = "TIMES", value_parser = speed)]
    pub speed: Option<f32>,

    /// How strong the wind is, compared with what is usual, from 0 (none) to 3. It moves the plants on which birds sit, and the
    /// grass or the clouds in some of beaker's pictures
    #[arg(long, value_name = "TIMES", value_parser = wind)]
    pub wind: Option<f32>,

    /// What the bird in a photo does in the scene, such as osprey.jpg=circle. It can circle, pass (fly past), hover, approach
    /// (fly toward you), swim (to one side and back, together with others), drift (stay in its place on the water), walk (a few
    /// steps), wander (swim or walk its own way through the picture), stay, sit or leave (fly away once and come back to its
    /// place). What is possible depends on its photo and its species. The output of --json lists it as `ways`, and the first one
    /// is what it does by itself. With --layout, a bird can only stay or leave
    #[arg(long, value_name = "PHOTO=WAY", value_parser = way)]
    pub way: Vec<Said<animation::Way>>,

    /// Put the bird in a photo on the left or on the right side of the scene, such as osprey.jpg=left. Birds that circle, pass,
    /// approach or swim need the whole width, so they don't have a side
    #[arg(long, value_name = "PHOTO=SIDE", value_parser = side, conflicts_with = "layout")]
    pub side: Vec<Said<Side>>,

    /// What happens in the scene
    #[arg(long, default_value = "natural", value_parser = plot(), conflicts_with = "layout")]
    pub plot: Plot,

    /// Make a GIF of a flock from photos of whole birds in flight with both wings spread. Fly freely or trace
    /// a heart, the silhouette of a bird, or a word given with --text. Choose a background with open sky.
    /// The default is 1,000 birds over the harbor. Use --birds and --background to change them
    #[arg(long, value_parser = ["free", "heart", "silhouette", "text"], conflicts_with_all = [
        "layout", "plot", "plan", "input", "side", "way", "often", "much", "speed", "wind", "decorations", "explain"
    ])]
    pub flock: Option<String>,

    /// Number of birds in a flock, or the most birds in a scene (1 to 50). In a scene, beaker chooses the clearest ones, of as
    /// many species as possible. In photos of places, such as window or railing, a scene only has as many birds as have
    /// room there at their true size, unless you use this option: then, all birds get smaller until they fit
    #[arg(
        long,
        value_name = "N",
        default_value_t = 12,
        value_parser = value_parser!(u16).range(1..),
        conflicts_with = "layout"
    )]
    pub birds: u16,

    /// Arrange the birds like beaker collage, and let them move in their places
    #[arg(long, value_parser = layout_that_moves())]
    pub layout: Option<Layout>,

    /// Letters or numbers for --layout text or --flock text, such as 2026
    #[arg(
        long,
        value_name = "TEXT",
        required_if_eq("layout", "text"),
        required_if_eq("flock", "text")
    )]
    pub text: Option<String>,

    /// Don't identify the birds. Then, their species don't decide how large they are and how they move, and --layout class and
    /// plate have no names
    #[arg(long)]
    pub no_names: bool,

    /// The picture behind the birds: a photo of your own, or one that comes with beaker, such as sea, dunes or park. In photos of
    /// places, such as park, harbor or desert, birds are about as large as they would be there. By default, beaker chooses
    /// one that suits the birds. `beaker pictures` lists all backgrounds. Some are only for --layout, with which this can also
    /// be picture for one that suits the birds, a color, such as white, "#d0e8f0" or 208,232,240, or two, such as
    /// "#8fb7d3 to white", and by default, it is a color that suits the birds
    #[arg(long, value_name = "PICTURE|COLOR", default_value = "auto", value_parser = background)]
    pub background: Background,

    /// Put plants from old prints in front, on which birds sit: one that suits the birds (auto), or yours, such as ardisia,log.
    /// Beaker finds a place for each: log, stump, rock, larch, jessamine, winterberry, alder, ardisia, nutmeg, apple, fir,
    /// oak, protium, mango or cacao
    #[arg(long, value_name = "auto|NAMES", value_parser = plants, conflicts_with = "layout")]
    pub decorations: Option<Decorations>,

    /// A JSON file that describes where the water, the ground and the sky are in your own photo, if beaker does not find them.
    /// docs/guide/json.md explains its fields
    #[arg(long, value_name = "FILE", conflicts_with = "layout")]
    pub stage: Option<PathBuf>,

    /// How much of the light there the birds get in front of a photo of a place, such as farm, from 0 to 1. In low sun, they are
    /// darker.
    /// With 0, they look as in their photos [default: 1]
    #[arg(long, value_name = "AMOUNT", value_parser = light, conflicts_with = "layout")]
    pub light: Option<f32>,

    /// A plan: a JSON file that says the same as these options, and which birds are in the scene. An option that is typed has
    /// priority over it, and PHOTOS are only needed if it names none. Use - to read it from stdin. docs/guide/json.md explains
    /// its fields
    #[arg(long, value_name = "FILE", conflicts_with = "layout")]
    pub plan: Option<PathBuf>,

    /// A JSON file that says what happens while the birds move, such as [[45, {"handful": {"x": 0.7, "y": 0.9}}]]: after 45
    /// steps of 1/30 second, a handful of seeds falls, and birds that can get there come and eat them. With [[0, "open"]], the
    /// scene is empty at first, and birds come and leave. Only for a GIF. docs/guide/json.md explains all inputs
    #[arg(long, value_name = "FILE")]
    pub input: Option<PathBuf>,

    /// Also show how it is made: the bones of the birds, and why each one does what it does. In a scene, this also shows where
    /// the water and the ground are, and the routes. The output of --json has all reasons
    #[arg(long)]
    pub explain: bool,

    /// Another number gives another animation
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub seed: u64,

    #[command(flatten)]
    pub page: PageOfCredits,

    #[command(flatten)]
    pub search: Search,

    #[command(flatten)]
    pub photos: Photos,

    /// The options that somebody has typed, which a plan doesn't change.
    #[arg(skip)]
    pub typed: BTreeSet<String>,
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

#[derive(Args, Debug, Clone)]
pub struct Pictures {
    /// Print one line of JSON for each picture. docs/guide/json.md explains the fields
    #[arg(long)]
    pub json: bool,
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

fn collage(path: PathBuf) -> Result<Target, &'static str> {
    if has_extension(&path, &["svg"]) && !path.is_dir() {
        Ok(Target::File(path))
    } else {
        picture(path).map_err(|_| "name the picture to make: end it in .png, .jpg or .svg")
    }
}

fn page(path: PathBuf) -> Result<PathBuf, &'static str> {
    match has_extension(&path, &["pdf", "png"]) && !path.is_dir() {
        true => Ok(path),
        false => Err("name the page to make: end it in .pdf or .png"),
    }
}

fn animation(path: PathBuf) -> Result<Target, &'static str> {
    if path == Path::new("-") {
        Ok(Target::StandardOutput)
    } else if has_extension(&path, &["gif", "js", "html"]) && !path.is_dir() {
        Ok(Target::File(path))
    } else {
        Err("name the animation to make: end it in .gif, .js or .html")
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

fn number_to_keep(text: &str) -> Result<u16, String> {
    match text.parse() {
        _ if text == "all" => Ok(u16::MAX),
        Ok(number) if number > 0 => Ok(number),
        _ => Err("expected a number, or all".to_string()),
    }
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Background {
    /// A color chosen for the birds.
    Auto,
    /// A picture chosen for the birds.
    Picture,
    Transparent,
    Plain([u8; 3]),
    /// From the top to the bottom.
    Fade([[u8; 3]; 2]),
    Scenery(Scenery),
    File(PathBuf),
}

pub(crate) fn background(text: &str) -> Result<Background, String> {
    match text.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(Background::Auto),
        "picture" => Ok(Background::Picture),
        "transparent" => Ok(Background::Transparent),
        name => {
            let mut all = Scenery::ALL.iter();
            let path = Path::new(text);
            if let Some(scenery) = all.find(|scenery| scenery.name() == name) {
                Ok(Background::Scenery(*scenery))
            } else if is_photo(path) || path.is_file() {
                Ok(Background::File(path.into()))
            } else if let Some((top, bottom)) = name.split_once(" to ") {
                Ok(Background::Fade([color(top)?, color(bottom)?]))
            } else {
                let or = "two colors such as \"#8fb7d3 to white\", transparent, a picture that `beaker pictures` lists, \
                          or the path of a picture";
                color(text)
                    .map(Background::Plain)
                    .map_err(|colors| format!("{colors}, {or}"))
            }
        }
    }
}

/// What is around the birds of a collage.
#[derive(Debug, Clone, PartialEq)]
pub enum Decorations {
    /// Chosen for the birds and the background.
    Auto,
    These(Vec<Decoration>),
}

/// Those on which birds can sit.
fn plants(text: &str) -> Result<Decorations, String> {
    let chosen = decorations(text)?;
    hold_birds(&chosen)?;
    Ok(chosen)
}

/// An error if birds can't sit on one of these.
pub(crate) fn hold_birds(chosen: &Decorations) -> Result<(), String> {
    let has_bough = |one: &&Decoration| one.origin().bough.is_some();
    let Decorations::These(these) = chosen else {
        return Ok(());
    };
    match these.iter().find(|one| !has_bough(one)) {
        None => Ok(()),
        Some(other) => {
            let all = Decoration::ALL.iter().filter(has_bough);
            let all = Vec::from_iter(all.map(|one| one.name())).join(", ");
            Err(format!("birds can't sit on {other}, but on {all}"))
        }
    }
}

fn decorations(text: &str) -> Result<Decorations, String> {
    let text = text.to_ascii_lowercase();
    if text.trim() == "auto" {
        return Ok(Decorations::Auto);
    }
    let decoration = |name: &str| {
        let mut all = Decoration::ALL.iter();
        let known = all.find(|known| known.name() == name.trim()).copied();
        known.ok_or_else(|| {
            let names = Vec::from_iter(Decoration::ALL.iter().map(|known| known.name()));
            format!("expected auto or {}", names.join(", "))
        })
    };
    let all = text.split(',').map(decoration);
    Ok(Decorations::These(all.collect::<Result<_, _>>()?))
}

fn file(path: PathBuf) -> Result<PathBuf, &'static str> {
    if path.is_file() {
        Ok(path)
    } else {
        Err("there is no such photo")
    }
}

/// One of these, by its name.
fn one_of<T: Copy + Send + Sync>(
    all: &'static [T],
    name: fn(T) -> &'static str,
) -> impl TypedValueParser<Value = T> {
    let names = all.iter().map(|one| PossibleValue::new(name(*one)));
    PossibleValuesParser::new(names).map(move |text| {
        let mut all = all.iter();
        *all.find(|one| name(**one) == text)
            .expect("the parser knows the names")
    })
}

fn title_size(text: &str) -> Result<f32, String> {
    number(text, 50.0, 300.0).map(|percent| percent / 100.0)
}

fn adjustment(text: &str) -> Result<(Dial, f32), String> {
    let (name, value) = text.split_once('=').unwrap_or((text, ""));
    let dial = Dial::named(name.trim()).ok_or_else(|| {
        let names = Dial::ALL.map(|dial| dial.facts().name);
        format!("expected NAME=VALUE with {}", names.join(", "))
    })?;
    let value = dial.value(value.trim());
    let value = value.ok_or_else(|| format!("expected {}", dial.expected()))?;
    Ok((dial, value))
}

/// What can be adjusted, and in which layouts.
fn adjustments() -> String {
    let mut help = String::from("Fine-tune the layout, such as rings=2,lean=20:");
    let layouts = LAYOUTS.map(|(name, _, layout)| (name, Design::Layout(layout)));
    let patterns = PATTERNS.map(|(pattern, _)| (pattern.name(), Design::Pattern(pattern)));
    let designs = Vec::from_iter(layouts.into_iter().chain(patterns));
    for dial in Dial::ALL {
        let has = designs
            .iter()
            .filter(|(_, design)| Dial::of(design).contains(&dial));
        let scene = Dial::OF_SCENE.contains(&dial).then_some("scene");
        let places = Vec::from_iter(scene.into_iter().chain(has.map(|(name, _)| *name)));
        let places = places.join(", ");
        let facts = dial.facts();
        let [least, most, _] = facts.range;
        let values = match facts.scale {
            Scale::Words(words) => format!(": {}", words.join(", ")),
            Scale::Percent => format!(", {least} to {most} percent"),
            Scale::Degrees => format!(", {least} to {most} degrees"),
            Scale::Count => format!(", {least} to {most}"),
        };
        let usual = facts
            .usual
            .map(|usual| format!(" [default: {}]", dial.text(usual)));
        let usual = usual.unwrap_or_default();
        help += &format!(
            "\n- {} ({places}): {}{values}{usual}",
            facts.name,
            dial.help()
        );
    }
    help
}

fn layout() -> impl TypedValueParser<Value = Arranged> {
    let scene = (
        "scene",
        "In a landscape: on the ground, on the water, on a bough, in the sky",
        Arranged::Scene,
    );
    let layouts = LAYOUTS.map(|(name, help, layout)| (name, help, Design::Layout(layout)));
    let patterns = PATTERNS.map(|(pattern, help)| (pattern.name(), help, Design::Pattern(pattern)));
    let designs = layouts.into_iter().chain(patterns);
    let designs = designs.map(|(name, help, design)| (name, help, Arranged::Design(design)));
    let all = Vec::from_iter(once(scene).chain(designs));
    let names = all
        .iter()
        .map(|(name, help, _)| PossibleValue::new(*name).help(*help));
    PossibleValuesParser::new(names).map(move |name| {
        let named = all.iter().find(|(known, ..)| *known == name);
        named.expect("the parser knows the names").2.clone()
    })
}

fn layout_that_moves() -> impl TypedValueParser<Value = Layout> {
    let names = LAYOUTS.map(|(name, help, _)| PossibleValue::new(name).help(help));
    PossibleValuesParser::new(names).map(|name| {
        let named = LAYOUTS.into_iter().find(|(known, ..)| *known == name);
        named.map_or(Layout::Packed, |(.., layout)| layout)
    })
}

fn plot() -> impl TypedValueParser<Value = Plot> {
    let names = [
        PossibleValue::new("natural").help(
            "Each bird does what its photo shows: those that swim or walk go their own ways through the picture, and others \
             stay and look around",
        ),
        PossibleValue::new("roam").help("Birds circle, fly past, swim along together and walk around a little"),
        PossibleValue::new("rest").help(
            "Birds stay in their places and look around. If another photo shows one of them in flight, it flies away and \
             comes back",
        ),
    ];
    PossibleValuesParser::new(names).map(|name| match name.as_str() {
        "rest" => Plot::Rest,
        "roam" => Plot::Roam,
        _ => Plot::Natural,
    })
}

const PATTERNS: [(Pattern, &str); 7] = [
    (Pattern::Rosette, "One bird in a ring, or three in rings"),
    (
        Pattern::Flower,
        "A flower whose petals are heads, from the photo",
    ),
    (Pattern::Tiles, "Wallpaper from a piece of a photo"),
    (Pattern::Fit, "Birds that interlock"),
    (
        Pattern::Escher,
        "One bird that interlocks with itself, on light and dark",
    ),
    (Pattern::Mosaic, "A bird made of birds"),
    (Pattern::Border, "Friezes, one above the other"),
];

fn technique() -> impl TypedValueParser<Value = Technique> {
    let help = |technique| match technique {
        Technique::Inks => "Overlapping dots of two to four inks, as from a risograph",
        Technique::Lines => "One unbroken line for each color",
        Technique::Spiral => "A line that winds outward from an eye",
        Technique::Cyanotype => "White on blue, as from sunlight on treated paper",
        Technique::Engraving => "Lines that follow the plumage, as on a banknote",
    };
    let names = Technique::ALL.map(|known| PossibleValue::new(known.name()).help(help(known)));
    PossibleValuesParser::new(names).map(|name| {
        let named = Technique::ALL
            .into_iter()
            .find(|known| known.name() == name);
        named.unwrap_or(Technique::Inks)
    })
}

fn inks(text: &str) -> Result<Inks, String> {
    let most = beaker::collage::print::MOST;
    if let Ok(count) = text.trim().parse::<usize>() {
        let inks = (1..=most).contains(&count).then_some(Inks::Count(count));
        return inks.ok_or_else(|| format!("expected a number from 1 to {most}"));
    }
    let ink = |name: &str| {
        let name = name.trim().to_lowercase().replace(['-', '_'], " ");
        let named = INKS.iter().find(|(known, _)| known.to_lowercase() == name);
        named
            .map(|(_, ink)| *ink)
            .or_else(|| color(&name).ok())
            .ok_or_else(|| {
                let known = INKS
                    .iter()
                    .map(|(known, _)| known.to_lowercase().replace(' ', "-"));
                let known = Vec::from_iter(known).join(", ");
                format!("expected a number, colors such as #1f3a93, or some of these inks: {known}")
            })
    };
    let inks = text.split(',').map(ink).collect::<Result<Vec<_>, _>>()?;
    let count = inks.len();
    (count <= most)
        .then_some(Inks::These(inks))
        .ok_or_else(|| format!("expected at most {most} inks, not {count}"))
}

const LAYOUTS: [(&str, &str, Layout); 14] = [
    (
        "packed",
        "Side by side, all over the canvas",
        Layout::Packed,
    ),
    ("ring", "Around an oval, or around several", Layout::Ring),
    (
        "stare",
        "Around one bird, at which all others look",
        Layout::Stare(None),
    ),
    ("pairs", "Two by two, bill to bill", Layout::Pairs),
    (
        "group",
        "Close together, like a band in a photo",
        Layout::Group,
    ),
    (
        "class",
        "In rows, like a school class, with names",
        Layout::Class,
    ),
    (
        "plate",
        "Each with its name, as in a field guide",
        Layout::Plate,
    ),
    ("wires", "On wires, in small parties", Layout::Wires),
    (
        "branch",
        "A few of them on a bough from an old print",
        Layout::Branch,
    ),
    ("heart", "In a heart", Layout::Shape(Shape::Heart)),
    (
        "text",
        "In the letters or numbers of --text",
        Layout::Shape(Shape::Text(String::new())),
    ),
    (
        "silhouette",
        "In the outline of a bird",
        Layout::Shape(Shape::Bird(None)),
    ),
    (
        "repeat",
        "A pattern that continues at the opposite edge",
        Layout::Repeat,
    ),
    ("flock", "Along a curve, from small to large", Layout::FLOCK),
];

fn gaze(text: &str) -> Result<Gaze, String> {
    Ok(match text {
        "one-way" => Gaze::OneWay,
        "left" => Gaze::Left,
        "right" => Gaze::Right,
        "in" => Gaze::In,
        "out" => Gaze::Out,
        "around" => Gaze::Around,
        "as-photographed" => Gaze::AsPhotographed,
        _ => {
            let point = text.split_once(',').and_then(|(x, y)| {
                let [x, y] = [x, y].map(|number| number.trim().parse().ok());
                Some(Point::new(x?, y?))
            });
            let point = point.filter(|p| p.x.is_finite() && p.y.is_finite());
            let expected = "expected one-way, left, right, in, out, around, as-photographed, or a \
                            point such as 0.5,0.2: fractions of the width and height, from the top left";
            Gaze::At(point.ok_or(expected)?)
        }
    })
}

fn piece(text: &str) -> Result<Kaleidoscope, String> {
    let parts = Vec::from_iter(text.split(',').map(str::trim));
    let (numbers, way) = match parts[..] {
        [x, y, side, angle] => ([x, y, side, angle], Some(Way::P6m)),
        [x, y, side, angle, name] => {
            let way = Way::WALLPAPER.into_iter().find(|way| way.name() == name);
            ([x, y, side, angle], way)
        }
        _ => ([""; 4], None),
    };
    let [x, y, side, angle] =
        numbers.map(|number| number.parse().ok().filter(|n: &f32| n.is_finite()));
    let piece = || {
        Some(Kaleidoscope {
            way: way?,
            at: Point::new(x?, y?),
            side: side.filter(|side| (0.001..=10.0).contains(side))?,
            angle: angle?,
            scale: 1.0,
        })
    };
    let expected = "expected four numbers such as 0.4,0.25,0.15,180, and for tiles perhaps a symmetry such as p4m";
    piece().ok_or_else(|| expected.to_string())
}

fn number(text: &str, least: f32, most: f32) -> Result<f32, String> {
    let number = text.parse().ok();
    let number = number.filter(|number| (least..=most).contains(number));
    number.ok_or_else(|| format!("expected a number from {least} to {most}"))
}

fn turn(text: &str) -> Result<f32, String> {
    number(text, 0.0, 180.0)
}

/// These three are given in percent.
fn spacing(text: &str) -> Result<f32, String> {
    number(text, -60.0, 100.0).map(|percent| percent / 100.0)
}

fn border(text: &str) -> Result<f32, String> {
    number(text, 0.0, 20.0).map(|percent| percent / 100.0)
}

fn shadow(text: &str) -> Result<f32, String> {
    number(text, 0.0, 100.0).map(|percent| percent / 100.0)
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

pub(crate) fn frame_size(text: &str) -> Result<[u32; 2], String> {
    match size(text)? {
        [width, height] if width.max(height) > 2000 => Err("at most 2000 a side".to_string()),
        size => Ok(size),
    }
}

pub(crate) fn seconds(text: &str) -> Result<f32, String> {
    number(text, 2.0, 180.0)
}

pub(crate) fn often(text: &str) -> Result<Said<f32>, String> {
    times(text, Lively::LEAST.often, Lively::MOST.often)
}

pub(crate) fn much(text: &str) -> Result<Said<f32>, String> {
    times(text, Lively::LEAST.much, Lively::MOST.much)
}

/// A number for all birds, or for those in one photo.
fn times(text: &str, least: f32, most: f32) -> Result<Said<f32>, String> {
    let (photo, times) = match text.rsplit_once('=') {
        Some((photo, times)) => (Some(file(photo.into())?), times),
        None => (None, text),
    };
    let what = number(times, least, most)?;
    Ok(Said { photo, what })
}

/// The values of `--way` and `--side`.
pub const WAYS: [(animation::Way, &str); 11] = [
    (animation::Way::Circle, "circle"),
    (animation::Way::Pass, "pass"),
    (animation::Way::Hover, "hover"),
    (animation::Way::Approach, "approach"),
    (animation::Way::Swim, "swim"),
    (animation::Way::Drift, "drift"),
    (animation::Way::Walk, "walk"),
    (animation::Way::Wander, "wander"),
    (animation::Way::Stay, "stay"),
    (animation::Way::Sit, "sit"),
    (animation::Way::Leave, "leave"),
];
const SIDES: [(Side, &str); 2] = [(Side::Left, "left"), (Side::Right, "right")];

fn way(text: &str) -> Result<Said<animation::Way>, String> {
    of_photo(&WAYS, text)
}

fn side(text: &str) -> Result<Said<Side>, String> {
    of_photo(&SIDES, text)
}

/// A photo and one of these values.
fn of_photo<T: Copy>(values: &[(T, &str)], text: &str) -> Result<Said<T>, String> {
    let (photo, name) = text.rsplit_once('=').unwrap_or_default();
    let Some((what, _)) = values.iter().find(|(_, one)| *one == name) else {
        let names = Vec::from_iter(values.iter().map(|(_, name)| *name)).join(", ");
        let example = values[0].1;
        return Err(format!(
            "expected a photo and one of {names}, such as osprey.jpg={example}"
        ));
    };
    let photo = Some(file(photo.into())?);
    Ok(Said { photo, what: *what })
}

pub(crate) fn light(text: &str) -> Result<f32, String> {
    number(text, 0.0, 1.0)
}

pub(crate) fn speed(text: &str) -> Result<f32, String> {
    number(text, Lively::LEAST.speed, Lively::MOST.speed)
}

pub(crate) fn wind(text: &str) -> Result<f32, String> {
    let [least, most] = Wind::STRENGTHS;
    number(text, least, most)
}

/// How large a bird is, compared with its usual size.
pub(crate) fn scale(text: &str) -> Result<f32, String> {
    number(text, 0.2, 5.0)
}

/// How high a bird is, compared with the picture.
pub(crate) fn height(text: &str) -> Result<f32, String> {
    number(text, 0.01, 3.0)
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
    fn help_texts_only_mention_options_that_exist() {
        let mut all = Cli::command();
        all.build();
        for command in all.get_subcommands_mut() {
            let help = command.render_long_help().to_string();
            let is_end = |letter: char| !letter.is_ascii_alphabetic() && letter != '-';
            let words = help.split(is_end).filter(|word| word.starts_with("--"));
            for option in words.filter_map(|word| word.strip_prefix("--")) {
                let mut known = command.get_arguments().filter_map(|arg| arg.get_long());
                let name = command.get_name();
                assert!(known.any(|known| known == option), "{name}: --{option}");
            }
        }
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
    fn backgrounds_are_colors_or_pictures() {
        for scenery in Scenery::ALL {
            let name = scenery.name();
            assert_eq!(background(name), Ok(Background::Scenery(*scenery)));
            assert!(color(name).is_err(), "{name}");
        }
        assert_eq!(background("White"), Ok(Background::Plain([255; 3])));
        let fade = Background::Fade([[255; 3], [143, 183, 211]]);
        assert_eq!(background("White to #8fb7d3"), Ok(fade));
        assert!(background("white to sky").is_err());
        let own = Background::File("My sky.jpg".into());
        assert_eq!(background("My sky.jpg"), Ok(own));
        assert!(background("skye").unwrap_err().contains("picture"));
    }

    #[test]
    fn birds_can_look_anywhere() {
        assert_eq!(gaze("one-way"), Ok(Gaze::OneWay));
        assert_eq!(gaze("0.5, -1"), Ok(Gaze::At(Point::new(0.5, -1.0))));
        for text in ["", "up", "1", "1,2,3", "nan,1", "0.5,inf"] {
            assert!(gaze(text).is_err(), "{text}");
        }
        assert_eq!(spacing("-12"), Ok(-0.12));
        assert!(turn("-1").is_err() && turn("NaN").is_err() && border("x").is_err());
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
            let cli = Cli::try_parse_from(["beaker", "identify", "--location", text, "a.jpg"]);
            match cli.map(|cli| cli.command) {
                Ok(Command::Identify(identify)) => identify.location,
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
