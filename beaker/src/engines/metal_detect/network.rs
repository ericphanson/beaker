//! The passes of the detector on the GPU, in order: which shader, on which numbers, how many times.
//!
//! This is only a list. It is made without the GPU and without the model's file.

use anyhow::{ensure, Result};
use half::f16;
use rayon::prelude::*;

use super::weights::Onnx;

// Two things must hold for the memory of a photo:
// - Passes run at the same time unless their spans meet. So each span has to cover all that its pass touches.
// - Some numbers are read that nothing writes, and they must stay 0: the borders of the grids, and the last rows of `wide`.

/// Height and width of the photo.
pub const SIDE: usize = 576;
/// Boxes that the detector gives for each photo.
const ROWS: usize = 300;
const POSES: usize = 6;
const HABITATS: usize = 10;

/// The shapes of the outputs: boxes, logits, directions, poses, and the habitat of the photo.
pub const OUTPUTS: [&[usize]; 5] = [
    &[1, ROWS, 4],
    &[1, ROWS, 4],
    &[1, ROWS, 2],
    &[1, ROWS, POSES],
    &[1, HABITATS],
];

// As in shaders.metal
const GRID: usize = 36;
const WINDOW: usize = GRID / 2;
const TOKENS: usize = 1300;
/// Tokens, places and boxes, with some room so that tiles fit.
const ROOM: usize = 1312;
const PLACES: usize = 1440;
const ROWROOM: usize = 304;

/// Sizes in bytes, of 16-bit numbers: the tokens, a grid of 128 and of 256 channels, and the queries.
const X: usize = ROOM * 384 * 2;
const C128: usize = PLACES * 128 * 2;
const C256: usize = 2 * C128;
const Q: usize = ROWROOM * 256 * 2;
/// Columns that the pose and the habitat need for each patch. The pose uses 32 for the inside of a box and 32 for the area below it.
const SEEN: usize = 2 * 32 + HABITATS.next_multiple_of(4);
/// Sums and sums of squares of each row, in 12 parts.
const STATS: usize = ROOM * 12 * 8;

/// A place in one of the two buffers.
#[derive(Clone, Copy, PartialEq)]
pub struct At {
    pub buffer: Buffer,
    pub offset: usize,
}

#[derive(Clone, Copy, PartialEq)]
pub enum Buffer {
    /// The weights, which never change.
    Weights,
    /// What the passes write. Each photo that is on the GPU has its own.
    Work,
}

impl At {
    fn plus(self, bytes: usize) -> Self {
        let offset = self.offset + bytes;
        Self { offset, ..self }
    }
}

/// What a pass reads or writes.
pub struct Span {
    pub at: At,
    bytes: usize,
    is_written: bool,
}

pub struct Pass {
    /// The name of the shader.
    pub kernel: &'static str,
    pub spans: Vec<Span>,
    /// Bytes of memory that each group of threads shares.
    pub shared: Vec<usize>,
    pub groups: [usize; 3],
    /// Threads in a group.
    pub threads: usize,
    /// Whether it has to wait for passes before it.
    pub waits: bool,
}

pub struct Network {
    pub passes: Vec<Pass>,
    pub weights: Weights,
    /// Bytes that the passes need for a photo.
    pub work: usize,
    pub photo: At,
    /// Where the outputs are, as 32-bit numbers.
    pub outputs: [At; 5],
}

fn reads(at: At, bytes: usize) -> Span {
    Span {
        at,
        bytes,
        is_written: false,
    }
}

fn writes(at: At, bytes: usize) -> Span {
    Span {
        is_written: true,
        ..reads(at, bytes)
    }
}

// Weights -----------------------------------------------------------------------------------------------

type Floats = Vec<f32>;

/// Where each weight goes, and how to make it from the file.
#[derive(Default)]
pub struct Weights {
    parts: Vec<Part>,
    pub bytes: usize,
}

type Make = Box<dyn Fn(&Onnx) -> Result<Vec<Floats>> + Send + Sync>;

struct Part {
    pieces: Vec<(usize, Size)>,
    make: Make,
}

#[derive(Clone, Copy)]
enum Size {
    Halves(usize),
    Floats(usize),
}

impl Size {
    fn bytes(self) -> usize {
        match self {
            Size::Halves(count) => 2 * count,
            Size::Floats(count) => 4 * count,
        }
    }
}

impl Weights {
    /// Several at once, for those that come out of one calculation.
    fn add<const N: usize>(
        &mut self,
        sizes: [Size; N],
        make: impl Fn(&Onnx) -> Result<[Floats; N]> + Send + Sync + 'static,
    ) -> [Span; N] {
        let pieces = sizes.map(|size| {
            let at = self.bytes.next_multiple_of(256);
            self.bytes = at + size.bytes();
            (at, size)
        });
        self.parts.push(Part {
            pieces: pieces.to_vec(),
            make: Box::new(move |onnx| Ok(make(onnx)?.into())),
        });
        pieces.map(|(offset, size)| {
            let buffer = Buffer::Weights;
            reads(At { buffer, offset }, size.bytes())
        })
    }

    fn halves(
        &mut self,
        count: usize,
        make: impl Fn(&Onnx) -> Result<Floats> + Send + Sync + 'static,
    ) -> Span {
        let [span] = self.add([Size::Halves(count)], move |onnx| Ok([make(onnx)?]));
        span
    }

    fn floats(
        &mut self,
        count: usize,
        make: impl Fn(&Onnx) -> Result<Floats> + Send + Sync + 'static,
    ) -> Span {
        let [span] = self.add([Size::Floats(count)], move |onnx| Ok([make(onnx)?]));
        span
    }

    /// A whole number for a shader, which reads the same four bytes as such.
    fn integer(&mut self, value: u32) -> Span {
        self.floats(1, move |_| Ok(vec![f32::from_bits(value)]))
    }

    /// Writes all weights to `to`, which has `bytes` bytes.
    pub fn write(&self, onnx: &Onnx, mut to: &mut [u8]) -> Result<()> {
        let mut start = 0;
        let mut jobs = Vec::new();
        for part in &self.parts {
            let places = part.pieces.iter().map(|&(at, size)| {
                let rest = std::mem::take(&mut to).split_at_mut(at - start).1;
                let (place, rest) = rest.split_at_mut(size.bytes());
                (start, to) = (at + size.bytes(), rest);
                (size, place)
            });
            jobs.push((&part.make, places.collect::<Vec<_>>()));
        }
        jobs.into_par_iter().try_for_each(|(make, places)| {
            for ((size, place), values) in places.into_iter().zip(make(onnx)?) {
                match size {
                    Size::Halves(count) => {
                        ensure!(values.len() == count, "a weight has the wrong size");
                        for (to, value) in place.as_chunks_mut().0.iter_mut().zip(values) {
                            *to = f16::from_f32(value).to_le_bytes();
                        }
                    }
                    Size::Floats(count) => {
                        ensure!(values.len() == count, "a weight has the wrong size");
                        for (to, value) in place.as_chunks_mut().0.iter_mut().zip(values) {
                            *to = value.to_le_bytes();
                        }
                    }
                }
            }
            Ok(())
        })
    }
}

/// A matrix of `rows` x `columns` as tiles of `width` columns, one after another. The last may have columns of 0.
fn tiles(matrix: &[f32], rows: usize, columns: usize, width: usize) -> Floats {
    let mut tiles = Vec::with_capacity(rows * columns.next_multiple_of(width));
    for first in (0..columns).step_by(width) {
        for row in matrix.chunks_exact(columns).take(rows) {
            let end = columns.min(first + width);
            tiles.extend_from_slice(&row[first..end]);
            tiles.resize(tiles.len() + first + width - end, 0.0);
        }
    }
    tiles
}

/// `rows` x columns to columns x `rows`.
fn turned(matrix: &[f32], rows: usize) -> Floats {
    let columns = matrix.len() / rows;
    let across = (0..columns).flat_map(|c| (0..rows).map(move |r| r * columns + c));
    across.map(|k| matrix[k]).collect()
}

/// Matrices of `rows` rows, side by side.
fn beside(matrices: &[Floats], rows: usize) -> Floats {
    let of_row = |r: usize| {
        let parts = matrices.iter().map(move |matrix| {
            let columns = matrix.len() / rows;
            &matrix[r * columns..][..columns]
        });
        parts.flatten().copied()
    };
    (0..rows).flat_map(of_row).collect()
}

fn pairs(a: &[f32], b: &[f32]) -> Floats {
    a.iter().zip(b).flat_map(|(&a, &b)| [a, b]).collect()
}

fn padded(mut values: Floats, count: usize) -> Floats {
    values.resize(count, 0.0);
    values
}

/// Puts a layer norm into the matrix that follows it: `matrix` becomes diag(scale) matrix, and the pairs are
/// the sums of its columns, and bias + shift matrix.
fn fold(matrix: &mut [f32], bias: &[f32], scale: &[f32], shift: &[f32]) -> Floats {
    let columns = matrix.len() / scale.len();
    let (mut sums, mut shifts) = (vec![0.0_f64; columns], vec![0.0_f64; columns]);
    for ((row, &scale), &shift) in matrix.chunks_exact_mut(columns).zip(scale).zip(shift) {
        for ((value, sum), moved) in row.iter_mut().zip(&mut sums).zip(&mut shifts) {
            *moved += f64::from(shift) * f64::from(*value);
            *value *= scale;
            *sum += f64::from(*value);
        }
    }
    let sums: Floats = sums.into_iter().map(|sum| sum as f32).collect();
    let bias = bias.iter().zip(shifts);
    let bias: Floats = bias
        .map(|(&bias, moved)| (f64::from(bias) + moved) as f32)
        .collect();
    pairs(&sums, &bias)
}

fn scaled(mut values: Floats, by: f32) -> Floats {
    values.iter_mut().for_each(|value| *value *= by);
    values
}

fn product(onnx: &Onnx, layer: &str) -> Result<Floats> {
    onnx.of(&format!("{layer}/MatMul_output_0"))
}

fn sum(onnx: &Onnx, layer: &str) -> Result<Floats> {
    onnx.of(&format!("{layer}/Add_output_0"))
}

/// Weight and bias of a norm, in turns.
fn norm(onnx: &Onnx, name: &str) -> Result<Floats> {
    let of = |what: &str| onnx.values(&format!("{name}.{what}"));
    Ok(pairs(&of("weight")?, &of("bias")?))
}

/// The same for the norms of the projector.
fn norms(onnx: &Onnx, names: &[String]) -> Result<Floats> {
    let of = |what: &str| -> Result<Floats> {
        let parts = names
            .iter()
            .map(|name| onnx.of(&format!("{name}/{what}_output_0")));
        Ok(parts.collect::<Result<Vec<_>>>()?.concat())
    };
    Ok(pairs(&of("Mul")?, &of("Add_1")?))
}

/// The three layers of a small network that ends in `last` numbers.
fn layers(onnx: &Onnx, name: &str, last: usize) -> Result<Floats> {
    let layer = |k: usize| product(onnx, &format!("{name}.{k}"));
    let first = [
        tiles(&layer(0)?, 256, 256, 32),
        tiles(&layer(1)?, 256, 256, 32),
    ];
    Ok([first.concat(), tiles(&layer(2)?, 256, last, 8)].concat())
}

// Passes ------------------------------------------------------------------------------------------------

const BACKBONE: &str = "backbone.0.encoder.encoder";
const PROJECTOR: &str = "/backbone/backbone.0/projector/stages.0";

impl Network {
    pub fn new() -> Self {
        let start = At {
            buffer: Buffer::Work,
            offset: 0,
        };
        let mut network = Self {
            passes: Vec::new(),
            weights: Weights::default(),
            work: 0,
            photo: start,
            outputs: [start; 5],
        };
        // Numbers whose times do not overlap share memory: the less there is, the more of it the caches hold.
        // `wide` has the photo first, then in each layer the queries, keys and values together with the
        // result of attention, then the hidden numbers of the MLP. Nothing writes its last rows, which stay 0.
        let wide = network.space(ROOM * 1536 * 2 + (ROOM - TOKENS) * 768);
        network.photo = wide;
        let (features, stats) = network.backbone(wide);
        let memory = network.projector(features, stats);
        let seen = network.look(features, stats);
        let [boxes, logits, directions] = network.decoder(memory, wide);
        let [pose, habitat] = network.scene(boxes, seen);
        network.outputs = [boxes, logits, directions, pose, habitat];
        network
    }

    /// Room for numbers that a photo needs on its way.
    fn space(&mut self, bytes: usize) -> At {
        let offset = self.work;
        self.work += bytes.next_multiple_of(256);
        At {
            buffer: Buffer::Work,
            offset,
        }
    }

    fn pass(&mut self, kernel: &'static str, spans: Vec<Span>, groups: [usize; 3], threads: usize) {
        self.pass_sharing(kernel, spans, groups, threads, vec![]);
    }

    fn pass_sharing(
        &mut self,
        kernel: &'static str,
        spans: Vec<Span>,
        groups: [usize; 3],
        threads: usize,
        shared: Vec<usize>,
    ) {
        let meet = |a: &Span, b: &Span| {
            (a.is_written || b.is_written)
                && a.at.buffer == b.at.buffer
                && a.at.offset < b.at.offset + b.bytes
                && b.at.offset < a.at.offset + a.bytes
        };
        // A pass that waits does so for all before it
        let since = self.passes.iter().rposition(|pass| pass.waits).unwrap_or(0);
        let waits = self.passes[since..]
            .iter()
            .any(|pass| pass.spans.iter().any(|a| spans.iter().any(|b| meet(a, b))));
        self.passes.push(Pass {
            kernel,
            spans,
            shared,
            groups,
            threads,
            waits,
        });
    }

    /// The numbers of four layers of the backbone, and the sums of their rows.
    fn backbone(&mut self, wide: At) -> ([At; 4], At) {
        let kept = self.space(4 * STATS);
        let (stats, sums) = (self.space(STATS), self.space(STATS));
        let turn = self.space(X);
        let all = self.space(4 * X);
        let features = [0, 1, 2, 3].map(|k| all.plus(k * X));

        // The bias of each token holds its position too
        let table = |onnx: &Onnx| {
            let of = |name: &str| onnx.values(&format!("{BACKBONE}.embeddings.{name}"));
            let places = of("position_embeddings")?;
            let (class, bias) = (of("cls_token")?, of("patch_embeddings.projection.bias")?);
            let mut table = Vec::with_capacity(ROOM * 384);
            for token in 0..TOKENS {
                // Four windows, each with a token of its own before its patches
                let (window, place) = (token / (TOKENS / 4), token % (TOKENS / 4));
                let (place, extra) = match place.checked_sub(1) {
                    None => (0, &class),
                    Some(k) => {
                        let y = window / 2 * WINDOW + k / WINDOW;
                        (1 + y * GRID + window % 2 * WINDOW + k % WINDOW, &bias)
                    }
                };
                let place = &places[place * 384..][..384];
                table.extend(place.iter().zip(extra).map(|(a, b)| a + b));
            }
            Ok(padded(table, ROOM * 384))
        };
        let cut = features[0]; // and the next one
        self.pass(
            "cut",
            vec![reads(self.photo, 3 * SIDE * SIDE * 4), writes(cut, 2 * X)],
            [ROOM / 4, 1, 1],
            256,
        );
        let patches = self.weights.halves(768 * 384, |onnx| {
            let weight = format!("{BACKBONE}.embeddings.patch_embeddings.projection.weight");
            Ok(tiles(&turned(&onnx.values(&weight)?, 384), 768, 384, 32))
        });
        let nothing = self.weights.halves(384, |_| Ok(vec![0.0; 384]));
        let table = self.weights.halves(ROOM * 384, table);
        let spans = vec![
            reads(cut, 2 * X),
            patches,
            nothing,
            table,
            writes(turn, X),
            writes(stats, STATS),
        ];
        self.pass("patches", spans, [6, ROOM / 32, 1], 64);

        let (mut x, mut now) = (turn, stats);
        for l in 0..12 {
            let layer = format!("/backbone/backbone.0/encoder/encoder/encoder/layer.{l}/");
            let own = format!("{BACKBONE}.encoder.layer.{l}.");
            let is_kept = l % 3 == 2;
            let (z, next) = match is_kept {
                true => (features[l / 3], kept.plus(l / 3 * STATS)),
                false => (turn, stats),
            };

            let [weights, bias] = self.enter(1152, own.clone() + "norm1", {
                let attention = layer.clone() + "attention/attention/";
                move |onnx| {
                    let of = |part: &str| -> Result<(Floats, Floats)> {
                        let name = format!("{attention}{part}");
                        // For queries and keys together 1 / sqrt(64)
                        let by = if part == "value" {
                            1.0
                        } else {
                            0.125_f32.sqrt()
                        };
                        Ok((
                            scaled(product(onnx, &name)?, by),
                            scaled(sum(onnx, &name)?, by),
                        ))
                    };
                    let parts = [of("query")?, of("key")?, of("value")?];
                    let (weights, biases): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
                    Ok((beside(&weights, 384), biases.concat()))
                }
            });
            let spans = vec![
                reads(x, X),
                reads(now, STATS),
                weights,
                bias,
                writes(wide, ROOM * 1152 * 2),
            ];
            self.pass("project", spans, [18, ROOM / 32, 1], 64);

            let seen = wide.plus(ROOM * 1536 * 2 - TOKENS * 768);
            let heads = self.weights.integer(6);
            let spans = vec![
                reads(wide, ROOM * 768 * 2),
                writes(seen, X),
                heads,
                reads(wide.plus(ROOM * 768 * 2), X),
            ];
            match l {
                3 | 6 | 9 => self.pass("world", spans, [41, 6, 1], 64),
                _ => self.pass("window", spans, [7, 6, 4], 96),
            }

            let [weights, bias] = self.leave(
                384,
                layer.clone() + "attention/output/dense",
                own.clone() + "layer_scale1",
            );
            let spans = vec![
                reads(seen, X),
                weights,
                bias,
                reads(x, X),
                writes(turn, X),
                writes(sums, STATS),
            ];
            self.pass("join", spans, [6, ROOM / 32, 1], 64);

            let [weights, bias] = self.enter(1536, own.clone() + "norm2", {
                let name = layer.clone() + "mlp/fc1";
                move |onnx| Ok((product(onnx, &name)?, sum(onnx, &name)?))
            });
            let spans = vec![
                reads(turn, X),
                reads(sums, STATS),
                weights,
                bias,
                writes(wide, ROOM * 1536 * 2),
            ];
            self.pass("widen", spans, [12, ROOM / 32, 1], 128);

            let [weights, bias] = self.leave(1536, layer + "mlp/fc2", own + "layer_scale2");
            let spans = vec![
                reads(wide, ROOM * 1536 * 2),
                weights,
                bias,
                reads(turn, X),
                writes(z, X),
                writes(next, STATS),
            ];
            self.pass("narrow", spans, [6, ROOM / 32, 1], 64);
            (x, now) = (z, next);
        }
        (features, kept)
    }

    /// A matrix from 384 numbers to `columns`, with the norm before it.
    fn enter(
        &mut self,
        columns: usize,
        norm: String,
        make: impl Fn(&Onnx) -> Result<(Floats, Floats)> + Send + Sync + 'static,
    ) -> [Span; 2] {
        let sizes = [Size::Halves(384 * columns), Size::Floats(2 * columns)];
        self.weights.add(sizes, move |onnx| {
            let (mut matrix, bias) = make(onnx)?;
            let scale = onnx.values(&format!("{norm}.weight"))?;
            let shift = onnx.values(&format!("{norm}.bias"))?;
            let pairs = fold(&mut matrix, &bias, &scale, &shift);
            Ok([tiles(&matrix, 384, columns, 32), pairs])
        })
    }

    /// A matrix from `rows` numbers to 384, and its bias, each column with a scale.
    fn leave(&mut self, rows: usize, name: String, scale: String) -> [Span; 2] {
        let sizes = [Size::Halves(rows * 384), Size::Halves(384)];
        self.weights.add(sizes, move |onnx| {
            let scale = onnx.values(&format!("{scale}.lambda1"))?;
            let scaled = |mut values: Floats| {
                let scales = scale.iter().cycle();
                values
                    .iter_mut()
                    .zip(scales)
                    .for_each(|(value, scale)| *value *= scale);
                values
            };
            let matrix = scaled(product(onnx, &name)?);
            Ok([tiles(&matrix, rows, 384, 32), scaled(sum(onnx, &name)?)])
        })
    }

    /// The photo as a grid of 256 channels, from the features. Grids have a border of zeros, which nothing writes.
    fn projector(&mut self, features: [At; 4], stats: At) -> At {
        let first = format!("{PROJECTOR}/stages.0.0/");
        let base = self.space(C256); // two grids of 128 channels, of which the second goes on
        let sizes = [Size::Halves(4 * 384 * 256), Size::Floats(4 * 2 * 256)];
        let [weights, bias] = self.weights.add(sizes, {
            let name = first.clone() + "cv1/conv/Conv_output_0";
            move |onnx| {
                let scale = onnx.values(&format!("{BACKBONE}.layernorm.weight"))?;
                let shift = onnx.values(&format!("{BACKBONE}.layernorm.bias"))?;
                let (mut weights, mut biases) = (Vec::new(), Vec::new());
                for part in turned(&onnx.of(&name)?, 256)
                    .as_chunks_mut::<{ 384 * 256 }>()
                    .0
                {
                    biases.extend(fold(part, &[0.0; 256], &scale, &shift));
                    weights.extend(tiles(part, 384, 256, 32));
                }
                Ok([weights, biases])
            }
        });
        let scales = self.norms(256, vec![first.clone() + "cv1/bn"]);
        let mut spans: Vec<Span> = features.iter().map(|&at| reads(at, X)).collect();
        spans.extend([
            reads(stats, 4 * STATS),
            weights,
            bias,
            scales,
            writes(base, C256),
        ]);
        self.pass_sharing("gather", spans, [ROOM / 32, 1, 1], 256, vec![2048]);

        let mut y = base.plus(C128);
        let mut parts = Vec::new();
        for l in 0..3 {
            for part in ["cv1", "cv2"] {
                let name = format!("{first}m.{l}/{part}/");
                let weights = self.weights.halves(128 * 128 * 9, {
                    let name = name.clone() + "conv/Conv_output_0";
                    move |onnx| {
                        // Out x in x 3 x 3 to tiles of 16 columns, for each neighbour one after another
                        let from = onnx.of(&name)?;
                        let mut to = Vec::with_capacity(from.len());
                        for tile in (0..128).step_by(16) {
                            for k in 0..9 {
                                for i in 0..128 {
                                    to.extend(
                                        (tile..tile + 16).map(|n| from[(n * 128 + i) * 9 + k]),
                                    );
                                }
                            }
                        }
                        Ok(to)
                    }
                });
                let scales = self.norms(128, vec![name + "bn"]);
                let z = self.space(C128);
                let spans = vec![reads(y, C128), weights, scales, writes(z, C128)];
                self.pass_sharing("convolve", spans, [84, 1, 1], 256, vec![1024]);
                y = z;
            }
            parts.push(y);
        }

        let weights = self.weights.halves(640 * 256, {
            let name = first.clone() + "cv2/conv/Conv_output_0";
            move |onnx| Ok(tiles(&turned(&onnx.of(&name)?, 256), 640, 256, 32))
        });
        let scales = self.norms(
            512,
            vec![first + "cv2/bn", format!("{PROJECTOR}/stages.0.1")],
        );
        let memory = self.space(C256);
        let mut spans = vec![reads(base, C256)];
        spans.extend(parts.into_iter().map(|at| reads(at, C128)));
        spans.extend([weights, scales, writes(memory, C256)]);
        self.pass_sharing("fuse", spans, [42, 1, 1], 256, vec![2048]);
        memory
    }

    /// The first layer of the pose and habitat heads, for each patch. It can run at the same time as the projector.
    fn look(&mut self, features: [At; 4], stats: At) -> At {
        let to = self.space(TOKENS * SEEN * 4);
        let sizes = [Size::Halves(2 * 384 * SEEN), Size::Floats(2 * 2 * SEEN)];
        let [weights, bias] = self.weights.add(sizes, |onnx| {
            let scale = onnx.values(&format!("{BACKBONE}.layernorm.weight"))?;
            let shift = onnx.values(&format!("{BACKBONE}.layernorm.bias"))?;
            let (mut weights, mut biases) = (Vec::new(), Vec::new());
            for [pose, habitat] in [["MatMul_25", "MatMul_165"], ["MatMul_29", "MatMul_169"]] {
                let of = |name: &str| onnx.of(&format!("heads/{name}"));
                let mut matrix = beside(&[of(pose)?, of(habitat)?], 384);
                let columns = matrix.len() / 384;
                let pairs = fold(&mut matrix, &vec![0.0; columns], &scale, &shift);
                biases.extend(padded(pairs, 2 * SEEN));
                weights.extend(tiles(&matrix, 384, columns, 4));
            }
            Ok([weights, biases])
        });
        let spans = vec![
            reads(features[2], X),
            reads(features[3], X),
            reads(stats.plus(2 * STATS), 2 * STATS),
            weights,
            bias,
            writes(to, TOKENS * SEEN * 4),
        ];
        let groups = (TOKENS * SEEN / 4).div_ceil(32);
        self.pass("look", spans, [groups, 1, 1], 32);
        to
    }

    /// The pose of each box, and the habitat of the photo.
    fn scene(&mut self, boxes: At, seen: At) -> [At; 2] {
        let pose = self.space(ROWS * POSES * 4);
        let bias = self.weights.floats(32 + 8, |onnx| {
            let bias = [onnx.of("heads/Add_146")?, onnx.of("heads/Add_158")?];
            Ok(padded(bias.concat(), 32 + 8))
        });
        let weights = self.weights.floats(32 * POSES, |onnx| {
            Ok(turned(&onnx.of("heads/MatMul_156")?, 32))
        });
        let spans = vec![
            reads(boxes, ROWS * 16),
            reads(seen, TOKENS * SEEN * 4),
            bias,
            weights,
            writes(pose, ROWS * POSES * 4),
        ];
        self.pass("pose", spans, [ROWS, 1, 1], 32);
        let habitat = self.space(HABITATS * 4);
        let room = HABITATS.next_multiple_of(4);
        let bias = self.weights.floats(room, move |onnx| {
            Ok(padded(onnx.of("heads/Add_173")?, room))
        });
        let spans = vec![
            reads(seen, TOKENS * SEEN * 4),
            bias,
            writes(habitat, HABITATS * 4),
        ];
        self.pass("habitat", spans, [1, 1, 1], 32);
        [pose, habitat]
    }

    fn norms(&mut self, count: usize, names: Vec<String>) -> Span {
        self.weights
            .floats(2 * count, move |onnx| norms(onnx, &names))
    }

    /// A square matrix of 256 and its bias.
    fn dense(&mut self, name: String, width: usize) -> [Span; 2] {
        let sizes = [Size::Halves(256 * 256), Size::Floats(256)];
        self.weights.add(sizes, move |onnx| {
            let matrix = tiles(&product(onnx, &name)?, 256, 256, width);
            Ok([matrix, sum(onnx, &name)?])
        })
    }

    fn norm(&mut self, name: String) -> Span {
        self.weights.floats(2 * 256, move |onnx| norm(onnx, &name))
    }

    /// Boxes, scores and directions.
    fn decoder(&mut self, memory: At, wide: At) -> [At; 3] {
        const DECODER: &str = "/transformer/decoder";
        let values: Vec<At> = (0..4)
            .map(|l| {
                let to = self.space(C256);
                let name = format!("{DECODER}/layers.{l}/cross_attn/value_proj");
                let [weights, bias] =
                    (self.weights).add([Size::Halves(256 * 256), Size::Halves(256)], move |onnx| {
                        let matrix = tiles(&product(onnx, &name)?, 256, 256, 32);
                        Ok([matrix, sum(onnx, &name)?])
                    });
                let spans = vec![reads(memory, C256), weights, bias, writes(to, C256)];
                self.pass("values", spans, [4, 84, 1], 64);
                to
            })
            .collect();

        let (encoded, scores) = (self.space(C256), self.space(PLACES * 4));
        let [weights, bias] = self.dense("/transformer/enc_output.0".into(), 64);
        let scales = self.norm("transformer.enc_output_norm.0".into());
        let spans = vec![
            reads(memory, C256),
            weights,
            bias,
            scales,
            writes(encoded, C256),
        ];
        self.pass_sharing("encode", spans, [84, 1, 1], 128, vec![512]);
        const CLASS: &str = "/transformer/enc_out_class_embed.0";
        let weights = self.weights.floats(256 * 4, |onnx| product(onnx, CLASS));
        let bias = self.weights.floats(4, |onnx| sum(onnx, CLASS));
        let spans = vec![
            reads(encoded, C256),
            weights,
            bias,
            writes(scores, PLACES * 4),
        ];
        self.pass("score", spans, [1, 1344, 1], 32);
        let chosen = self.space(ROWS * 4);
        let spans = vec![reads(scores, PLACES * 4), writes(chosen, ROWS * 4)];
        self.pass("choose", spans, [1, 1344, 1], 32);

        // The queries that the decoder starts with are the same for each photo
        const QUERIES: &str = "onnx::Expand_4797";
        let start = self.weights.halves(ROWROOM * 256, |onnx| {
            Ok(padded(onnx.values(QUERIES)?, ROWROOM * 256))
        });
        let start = start.at;
        let (boxes, position, both) = (self.space(ROWS * 16), self.space(Q), self.space(Q));
        const BOX: &str = "/transformer/enc_out_bbox_embed.0/layers";
        const POINT: &str = "/transformer/decoder/ref_point_head/layers";
        let sizes = [
            Size::Halves((2 * 256 + 8 + 512 + 256) * 256),
            Size::Floats(4 * 256 + 8),
        ];
        let [weights, bias] = self.weights.add(sizes, |onnx| {
            let point = |k: usize, rows: usize| {
                Ok::<_, anyhow::Error>(tiles(
                    &product(onnx, &format!("{POINT}.{k}"))?,
                    rows,
                    256,
                    32,
                ))
            };
            let bias = |name: &str, k: usize| sum(onnx, &format!("{name}.{k}"));
            Ok([
                [layers(onnx, BOX, 4)?, point(0, 512)?, point(1, 256)?].concat(),
                [
                    bias(BOX, 0)?,
                    bias(BOX, 1)?,
                    padded(bias(BOX, 2)?, 8),
                    bias(POINT, 0)?,
                    bias(POINT, 1)?,
                ]
                .concat(),
            ])
        });
        let learned = self
            .weights
            .floats(ROWS * 4, |onnx| onnx.values("onnx::Expand_4815"));
        let divisors = self.weights.floats(128, |onnx| {
            onnx.values("/transformer/decoder/Constant_7_output_0")
        });
        let spans = vec![
            reads(encoded, C256),
            reads(chosen, ROWS * 4),
            weights,
            bias,
            learned,
            divisors,
            reads(start, Q),
            writes(boxes, ROWS * 16),
            writes(position, Q),
            writes(both, Q),
        ];
        let shared = vec![16 * 512 * 2, 16 * 256 * 2, 16 * 32];
        self.pass_sharing("refer", spans, [19, 1, 1], 256, shared);

        let heads = self.space(ROWROOM * 768 * 2);
        let (seen, raw) = (self.space(Q), self.space(Q));
        let mut x = start;
        for (l, values) in values.into_iter().enumerate() {
            let layer = format!("{DECODER}/layers.{l}/");
            let own = format!("transformer.decoder.layers.{l}.");
            let attention = layer.clone() + "self_attn/";
            let sizes = [Size::Halves(256 * 512), Size::Floats(512)];
            let [weights, bias] = self.weights.add(sizes, {
                let attention = attention.clone();
                move |onnx| {
                    // For queries and keys together 1 / sqrt(32)
                    let of = |what: &str| -> Result<Floats> {
                        let values = onnx.of(&format!("{attention}{what}_output_0"))?;
                        Ok(scaled(values, 32_f32.powf(-0.25)))
                    };
                    let matrix = beside(&[of("MatMul")?, of("MatMul_1")?], 256);
                    Ok([
                        tiles(&matrix, 256, 512, 32),
                        [of("Add")?, of("Add_1")?].concat(),
                    ])
                }
            });
            let spans = vec![
                reads(both, Q),
                weights,
                bias,
                writes(heads, ROWROOM * 512 * 2),
            ];
            self.pass("dense_heads", spans, [8, 19, 1], 64);

            let value = move |onnx: &Onnx| -> Result<[Floats; 2]> {
                let of = |what: &str| onnx.of(&format!("{attention}{what}_output_0"));
                Ok([of("MatMul_2")?, of("Add_2")?])
            };
            let own_values = if l == 0 {
                // They come from the first queries alone, so they are the same for each photo too
                self.weights.halves(ROWROOM * 256, move |onnx| {
                    let ([matrix, bias], queries) = (value(onnx)?, onnx.values(QUERIES)?);
                    let mut values = vec![0.0; ROWROOM * 256];
                    for (r, query) in queries.as_chunks::<256>().0.iter().enumerate() {
                        for c in 0..256 {
                            let mut sum = f64::from(bias[c]);
                            for (k, &from) in query.iter().enumerate() {
                                sum += f64::from(from) * f64::from(matrix[k * 256 + c]);
                            }
                            values[(c / 32 * ROWROOM + r) * 32 + c % 32] = sum as f32;
                        }
                    }
                    Ok(values)
                })
            } else {
                let sizes = [Size::Halves(256 * 256), Size::Floats(256)];
                let [weights, bias] = self.weights.add(sizes, move |onnx| {
                    let [matrix, bias] = value(onnx)?;
                    Ok([tiles(&matrix, 256, 256, 32), bias])
                });
                let to = heads.plus(ROWROOM * 512 * 2);
                let spans = vec![reads(x, Q), weights, bias, writes(to, Q)];
                self.pass("dense_heads", spans, [4, 19, 1], 64);
                reads(to, Q)
            };
            let count = self.weights.integer(8);
            let spans = vec![
                reads(heads, ROWROOM * 512 * 2),
                writes(seen, Q),
                count,
                own_values,
            ];
            self.pass("queries", spans, [10, 8, 1], 64);

            let (z, next) = (self.space(Q), self.space(Q));
            let cross = layer.clone() + "cross_attn/";
            let sizes = [Size::Halves(256 * 256), Size::Floats(256)];
            let [out, out_bias] = self.weights.add(sizes, {
                let name = own.clone() + "self_attn.out_proj";
                move |onnx| {
                    let matrix = turned(&onnx.values(&format!("{name}.weight"))?, 256);
                    Ok([
                        tiles(&matrix, 256, 256, 32),
                        onnx.values(&format!("{name}.bias"))?,
                    ])
                }
            });
            let norm1 = self.norm(own.clone() + "norm1");
            let [look, look_bias] = self
                .weights
                .add([Size::Halves(256 * 96), Size::Floats(96)], {
                    let names =
                        ["sampling_offsets", "attention_weights"].map(|name| cross.clone() + name);
                    move |onnx| {
                        let [offsets, weights] = &names;
                        let matrix =
                            beside(&[product(onnx, offsets)?, product(onnx, weights)?], 256);
                        let bias = [sum(onnx, offsets)?, sum(onnx, weights)?].concat();
                        Ok([tiles(&matrix, 256, 96, 32), bias])
                    }
                });
            let [end, end_bias] = self.dense(cross + "output_proj", 32);
            let norm2 = self.norm(own.clone() + "norm2");
            let spans = vec![
                reads(seen, Q),
                reads(x, Q),
                reads(position, Q),
                out,
                out_bias,
                norm1,
                look,
                look_bias,
                reads(boxes, ROWS * 16),
                reads(values, C256),
                end,
                end_bias,
                norm2,
                writes(z, Q),
            ];
            let shared = vec![1024, 16 * 256 * 2, 16 * 256 * 2, 16 * 96 * 4];
            self.pass_sharing("cross", spans, [19, 1, 1], 256, shared);

            let sizes = [Size::Halves(256 * 2048), Size::Floats(2048)];
            let [weights, bias] = self.weights.add(sizes, {
                let name = layer.clone() + "linear1";
                move |onnx| {
                    Ok([
                        tiles(&product(onnx, &name)?, 256, 2048, 32),
                        sum(onnx, &name)?,
                    ])
                }
            });
            let spans = vec![reads(z, Q), weights, bias, writes(wide, ROWROOM * 2048 * 2)];
            self.pass("dense_relu", spans, [16, 19, 1], 128);
            let sizes = [Size::Halves(2048 * 256), Size::Floats(256)];
            let [weights, bias] = self.weights.add(sizes, {
                let name = layer + "linear2";
                move |onnx| {
                    Ok([
                        tiles(&product(onnx, &name)?, 2048, 256, 32),
                        sum(onnx, &name)?,
                    ])
                }
            });
            let spans = vec![
                reads(wide, ROWROOM * 2048 * 2),
                weights,
                bias,
                reads(z, Q),
                writes(raw, Q),
            ];
            self.pass("shrink", spans, [4, 19, 1], 64);
            let norm3 = self.norm(own + "norm3");
            let spans = vec![
                reads(raw, Q),
                norm3,
                reads(position, Q),
                writes(next, Q),
                writes(both, Q),
            ];
            self.pass("normal", spans, [1, ROWROOM, 1], 32);
            x = next;
        }

        let last = self.norm("transformer.decoder.norm".into());
        const PLACE: &str = "/bbox_embed/layers";
        const WAY: &str = "/orient_embed/layers";
        let sizes = [
            Size::Halves(2 * (2 * 256 + 8) * 256 + 256 * 8),
            Size::Floats(2 * (2 * 256 + 8) + 8),
        ];
        let [weights, bias] = self.weights.add(sizes, |onnx| {
            let class = tiles(&product(onnx, "/class_embed")?, 256, 4, 8);
            let bias = |name: &str, k: usize| sum(onnx, &format!("{name}.{k}"));
            Ok([
                [layers(onnx, PLACE, 4)?, layers(onnx, WAY, 2)?, class].concat(),
                [
                    bias(PLACE, 0)?,
                    bias(PLACE, 1)?,
                    padded(bias(PLACE, 2)?, 8),
                    bias(WAY, 0)?,
                    bias(WAY, 1)?,
                    padded(onnx.of("directions")?, 8),
                    padded(onnx.of("logits")?, 8),
                ]
                .concat(),
            ])
        });
        let outputs = [ROWS * 16, ROWS * 16, ROWS * 8].map(|bytes| self.space(bytes));
        let [better, logits, directions] = outputs;
        let spans = vec![
            reads(x, Q),
            last,
            weights,
            bias,
            reads(boxes, ROWS * 16),
            writes(better, ROWS * 16),
            writes(logits, ROWS * 16),
            writes(directions, ROWS * 8),
        ];
        let shared = vec![16 * 256 * 2, 16 * 256 * 2, 16 * 256 * 2, 2 * 16 * 32];
        self.pass_sharing("answer", spans, [19, 2, 1], 256, shared);
        outputs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Network {
        /// Where nothing may be written: the borders of the grids, and the last rows of `wide`.
        pub fn zeros(&self) -> Vec<(At, usize)> {
            const LINE: usize = GRID + 1;
            let mut zeros = vec![];
            for pass in &self.passes {
                let last = &pass.spans[pass.spans.len() - 1];
                let (at, channels) = match pass.kernel {
                    "gather" => {
                        zeros.extend(borders(last.at.plus(C128), 128));
                        (last.at, 128)
                    }
                    "convolve" => (last.at, 128),
                    "fuse" => (last.at, 256),
                    _ => continue,
                };
                zeros.extend(borders(at, channels));
            }
            let rows = (ROOM - TOKENS) * 768;
            zeros.push((self.photo.plus(ROOM * 1536 * 2), rows));
            fn borders(grid: At, channels: usize) -> impl Iterator<Item = (At, usize)> {
                let row = LINE * channels * 2;
                let above = (grid, row + channels * 2);
                let right = (1..=GRID).map(move |y| {
                    let end = (y * LINE + 1 + GRID) * channels * 2;
                    (grid.plus(end), channels * 2)
                });
                // The last also has the row below
                right.chain([above, (grid.plus((GRID + 1) * row), row)])
            }
            zeros
        }
    }

    #[test]
    fn everything_is_within_its_buffer() {
        let network = Network::new();
        for pass in &network.passes {
            for span in &pass.spans {
                let end = span.at.offset + span.bytes;
                match span.at.buffer {
                    Buffer::Weights => assert!(end <= network.weights.bytes && !span.is_written),
                    Buffer::Work => assert!(end <= network.work, "{}", pass.kernel),
                }
                assert_eq!(span.at.offset % 256, 0);
            }
            assert_eq!(pass.threads % 32, 0);
        }
        assert_eq!(network.photo.offset % 256, 0);
    }

    #[test]
    fn passes_wait_for_what_they_read() {
        let mut network = Network::new();
        network.passes.clear();
        let [a, b, c] = [0, 256, 512].map(|offset| At {
            buffer: Buffer::Work,
            offset,
        });
        let mut waits = |from: At, to: At| {
            network.pass("test", vec![reads(from, 256), writes(to, 256)], [1; 3], 32);
            network.passes[network.passes.len() - 1].waits
        };
        assert!(!waits(a, b));
        assert!(!waits(a, c), "both only read a");
        assert!(waits(b, a), "it reads what the first has written");
        assert!(!waits(c, b.plus(512)), "the wait before was for this too");
        assert!(waits(c, a), "both write a");
    }

    #[test]
    fn matrices_are_cut_into_tiles() {
        let matrix = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let expected = [1.0, 2.0, 4.0, 5.0, 3.0, 0.0, 6.0, 0.0];
        assert_eq!(tiles(&matrix, 2, 3, 2), expected);
        assert_eq!(turned(&matrix, 2), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        let both = beside(&[matrix.to_vec(), vec![7.0, 8.0]], 2);
        assert_eq!(both, [1.0, 2.0, 3.0, 7.0, 4.0, 5.0, 6.0, 8.0]);
    }

    #[test]
    fn a_norm_goes_into_the_matrix_after_it() {
        // x, its norm, and the product after it, once in two steps and once in one
        let (x, scale, shift) = ([3.0_f32, -1.0], [2.0, 0.5], [0.25, -4.0]);
        let (matrix, bias) = ([1.0_f32, 2.0, 3.0, 4.0], [10.0, 20.0]);
        let (mean, by) = (1.0_f32, 0.5);
        let normal = [0, 1].map(|k| (x[k] - mean) * by * scale[k] + shift[k]);
        let two = [0, 1].map(|n| normal[0] * matrix[n] + normal[1] * matrix[2 + n] + bias[n]);
        let mut folded = matrix;
        let pairs = fold(&mut folded, &bias, &scale, &shift);
        let one = [0, 1].map(|n| {
            let product = x[0] * folded[n] + x[1] * folded[2 + n];
            by * (product - mean * pairs[2 * n]) + pairs[2 * n + 1]
        });
        assert_eq!(one, two);
    }
}
