//! Matrix products, which take most of the time. Convolutions are products, too: each pixel of the output is a row.

use crate::math::*;
use crate::{Reader, Tiles};

/// Strips of the second matrix have this many columns, and blocks of it this many rows. A strip of a block fits into the first
/// cache of all processors, and stays there while it is multiplied with `ROWS` rows.
const COLUMNS: usize = 16;
const DEPTH: usize = 384;
const ROWS: usize = 256;
/// Tiles for several threads have at least this many multiplications.
const LEAST: usize = 1 << 19;

/// Memory for a strip
#[repr(align(64))]
struct Strip([core::mem::MaybeUninit<f32>; COLUMNS * DEPTH]);

impl Strip {
    #[inline(always)]
    fn new() -> Strip {
        Strip([core::mem::MaybeUninit::uninit(); COLUMNS * DEPTH])
    }
}

/// The second matrix, of which one strip after the other is unpacked
#[derive(Clone, Copy)]
enum Right {
    /// 8-bit weights in strips, with a factor for each column, and another for each row. Larger weights have more bits in `high`:
    /// 128 times these is added.
    Weights {
        values: *const i8,
        high: Option<*const i8>,
        columns: *const f32,
        rows: Option<*const f32>,
    },
    /// Numbers that the model has computed, and one factor for all. If there are several matrices, they are `batch` numbers apart.
    Numbers {
        values: *const f32,
        batch: usize,
        next_row: usize,
        next_column: usize,
        factor: f32,
    },
}

impl Right {
    unsafe fn read(reader: &mut Reader) -> Right {
        if reader.next() == 0 {
            let (values, high) = (reader.weights().unwrap_unchecked(), reader.weights());
            return Right::Weights {
                values,
                high,
                columns: reader.place(),
                rows: reader.optional(),
            };
        }
        let (values, [batch, next_row, next_column]) = (reader.place(), reader.array());
        Right::Numbers {
            values,
            batch,
            next_row,
            next_column,
            factor: reader.number(),
        }
    }

    /// Writes `depth` rows of a strip, from row `first`. The whole matrix has `all_rows` rows.
    #[inline(never)]
    unsafe fn unpack(
        &self,
        number: usize,
        strip: usize,
        first: usize,
        depth: usize,
        all_rows: usize,
        width: usize,
        to: *mut f32,
    ) {
        match *self {
            Right::Weights {
                values,
                high,
                columns,
                rows,
            } => {
                let columns = columns.add(strip * COLUMNS);
                let columns: [v128; 4] =
                    core::array::from_fn(|j| v128_load(columns.add(4 * j).cast()));
                let start = (strip * all_rows + first) * COLUMNS;
                for row in 0..depth {
                    let read = |from: *const i8| {
                        let bytes = v128_load(from.add(start + row * COLUMNS).cast());
                        [
                            i16x8_extend_low_i8x16(bytes),
                            i16x8_extend_high_i8x16(bytes),
                        ]
                    };
                    let mut two = read(values);
                    if let Some(high) = high {
                        let high = read(high);
                        two = core::array::from_fn(|j| i16x8_add(two[j], i16x8_shl(high[j], 7)));
                    }
                    let four = [
                        i32x4_extend_low_i16x8(two[0]),
                        i32x4_extend_high_i16x8(two[0]),
                        i32x4_extend_low_i16x8(two[1]),
                        i32x4_extend_high_i16x8(two[1]),
                    ];
                    let factor = rows.map(|rows| v128_load32_splat(rows.add(first + row).cast()));
                    for j in 0..4 {
                        let mut value = f32x4_mul(f32x4_convert_i32x4(four[j]), columns[j]);
                        if let Some(factor) = factor {
                            value = f32x4_mul(value, factor);
                        }
                        v128_store(to.add(row * COLUMNS + 4 * j).cast(), value);
                    }
                }
            }
            Right::Numbers {
                values,
                batch,
                next_row,
                next_column,
                factor,
            } => {
                let values =
                    values.add(number * batch + first * next_row + strip * COLUMNS * next_column);
                for column in 0..width {
                    let (mut from, mut to) = (values.add(column * next_column), to.add(column));
                    for _ in 0..depth {
                        *to = *from * factor;
                        (from, to) = (from.add(next_row), to.add(COLUMNS));
                    }
                }
                // Nobody uses the columns after these
            }
        }
    }
}

/// What a block of a product adds to, and what happens after the last one. The bias comes last, because sums that start with a large
/// number are less exact.
#[derive(Clone, Copy)]
struct Ends {
    is_first: bool,
    bias: Option<*const f32>,
    limits: (f32, f32),
}

/// A part of the numbers of a row: how many of the first ones to leave out, and how many to use
#[derive(Clone, Copy)]
struct Range {
    first: usize,
    count: usize,
}

/// The innermost loop. As a part of `multiply`, it would take 1.5 times as long in Firefox, which then keeps fewer sums in registers.
#[inline(never)]
unsafe fn add_products<const R: usize, const V: usize>(
    all: &mut [[v128; V]; R],
    mut rows: [*const f32; R],
    mut strip: *const f32,
    count: usize,
) {
    let mut sums = *all;
    for _ in 0..count {
        let values: [v128; V] = core::array::from_fn(|j| v128_load(strip.add(4 * j).cast()));
        for r in 0..R {
            let factor = v128_load32_splat(rows[r].cast());
            for j in 0..V {
                sums[r][j] = madd(values[j], factor, sums[r][j]);
            }
            rows[r] = rows[r].add(1);
        }
        strip = strip.add(COLUMNS);
    }
    *all = sums;
}

/// Adds the products of R rows and a strip of V * 4 columns. `parts` are the places of the numbers of a row: offsets and lengths.
#[inline(never)]
unsafe fn multiply<const R: usize, const V: usize>(
    rows: *const *const f32,
    parts: &[u32],
    range: Range,
    mut strip: *const f32,
    outputs: *const *mut f32,
    ends: Ends,
    width: usize,
) {
    let mut sums = [[f32x4_splat(0.0); V]; R];
    let is_whole = width >= 4 * V;
    let mut rest = [[0f32; COLUMNS]; R];
    let output: [*mut f32; R] = core::array::from_fn(|r| {
        if is_whole {
            *outputs.add(r)
        } else {
            rest[r].as_mut_ptr()
        }
    });
    if !ends.is_first {
        for r in 0..R {
            if !is_whole {
                core::ptr::copy_nonoverlapping(*outputs.add(r), output[r], width);
            }
            for j in 0..V {
                sums[r][j] = v128_load(output[r].add(4 * j).cast());
            }
        }
    }
    let Range {
        mut first,
        mut count,
    } = range;
    let mut part = parts.as_ptr();
    while count > 0 {
        let (offset, length) = (*part as usize, *part.add(1) as usize);
        part = part.add(2);
        if first >= length {
            first -= length;
            continue;
        }
        let row = core::array::from_fn(|r| (*rows.add(r)).add(offset + first));
        let here = (length - first).min(count);
        add_products(&mut sums, row, strip, here);
        strip = strip.add(here * COLUMNS);
        (first, count) = (0, count - here);
    }
    if let Some(bias) = ends.bias {
        for j in 0..V {
            let bias = v128_load(bias.add(4 * j).cast());
            for r in 0..R {
                sums[r][j] = f32x4_add(sums[r][j], bias);
            }
        }
    }
    if ends.limits.0 > f32::NEG_INFINITY || ends.limits.1 < f32::INFINITY {
        let (low, high) = (f32x4_splat(ends.limits.0), f32x4_splat(ends.limits.1));
        for r in 0..R {
            for j in 0..V {
                sums[r][j] = f32x4_pmin(high, f32x4_pmax(low, sums[r][j]));
            }
        }
    }
    for r in 0..R {
        for j in 0..V {
            v128_store(output[r].add(4 * j).cast(), sums[r][j]);
        }
        if !is_whole {
            core::ptr::copy_nonoverlapping(output[r], *outputs.add(r), width);
        }
    }
}

type Multiply =
    unsafe fn(*const *const f32, &[u32], Range, *const f32, *const *mut f32, Ends, usize);

/// How many rows to multiply at a time, and the functions for that many rows and fewer
fn loops(vectors: usize, has_many_registers: bool) -> (usize, &'static [Multiply; 6]) {
    macro_rules! loops {
        ($v:literal) => {
            &[
                multiply::<1, $v>,
                multiply::<2, $v>,
                multiply::<3, $v>,
                multiply::<4, $v>,
                multiply::<5, $v>,
                multiply::<6, $v>,
            ]
        };
    }
    let all: &'static [Multiply; 6] = match vectors {
        1 => loops!(1),
        2 => loops!(2),
        3 => loops!(3),
        _ => loops!(4),
    };
    let most = match (vectors, has_many_registers) {
        (4, false) => 2,
        (3, false) => 3,
        (2, false) => 4,
        (4 | 3, true) => 4,
        _ => 6,
    };
    (most, all)
}

/// A function of each number, after a product or by itself
#[derive(Clone, Copy)]
pub enum After {
    Limits(f32, f32),
    Sigmoid,
    /// x * sigmoid(x)
    Silu,
    Gelu,
}

impl After {
    pub unsafe fn read(reader: &mut Reader) -> After {
        let (kind, low, high) = (reader.next(), reader.number(), reader.number());
        match kind {
            0 => After::Limits(low, high),
            1 => After::Sigmoid,
            2 => After::Silu,
            _ => After::Gelu,
        }
    }

    /// The limits that the loops of this file can apply
    fn limits(self) -> (f32, f32) {
        if let After::Limits(low, high) = self {
            (low, high)
        } else {
            (f32::NEG_INFINITY, f32::INFINITY)
        }
    }

    #[inline(never)]
    pub unsafe fn apply(self, from: *const f32, to: *mut f32, count: usize) {
        match self {
            After::Limits(low, high) => {
                let (low, high) = (f32x4_splat(low), f32x4_splat(high));
                map(from, to, count, |x| f32x4_pmin(high, f32x4_pmax(low, x)))
            }
            After::Sigmoid => map(from, to, count, sigmoid),
            After::Silu => map(from, to, count, |x| f32x4_mul(x, sigmoid(x))),
            After::Gelu => map(from, to, count, gelu),
        }
    }
}

/// One or several products. The rows of the first matrix and of the output are in a grid of `height` rows and `columns` columns,
/// like the pixels of a photo. The steps are the distances between the products, the rows and the columns of the grid.
pub unsafe fn product(reader: &mut Reader, tiles: &Tiles) -> bool {
    let [batch, height, columns, width] = reader.array();
    let (left, left_steps) = (reader.place(), reader.array::<3>());
    let (output, output_steps) = (reader.place(), reader.array::<3>());
    let bias = reader.optional();
    let after = After::read(reader);
    let parts = reader.list();
    let right = Right::read(reader);
    let has_many_registers = reader.model.has_many_registers;

    let depth: usize = parts
        .as_chunks()
        .0
        .iter()
        .map(|&[_, depth]| depth as usize)
        .sum();
    // Blocks of the parts, all of about the same size
    let block = depth.div_ceil(depth.div_ceil(DEPTH));
    // Tiles with some rows, and as many strips as make them large enough
    let (rows, strips) = (height * columns, width.div_ceil(COLUMNS));
    let (mut tile_rows, mut tile_strips) = (rows.min(ROWS), strips);
    if reader.model.threads > 1 {
        let wanted =
            (batch * rows * depth * width / (4 * reader.model.threads as usize)).max(LEAST);
        tile_strips = (wanted / (tile_rows * depth * COLUMNS)).clamp(1, strips);
        if tile_strips == 1 {
            tile_rows = (wanted / (depth * COLUMNS))
                .clamp(1, tile_rows)
                .next_multiple_of(12)
                .min(tile_rows);
        }
    }
    let (down, across) = (rows.div_ceil(tile_rows), strips.div_ceil(tile_strips));
    tiles.run(batch * down * across, |tile| {
        let (number, tile) = (tile / (down * across), tile % (down * across));
        let first_row = tile / across * tile_rows;
        let first_strip = tile % across * tile_strips;
        let last_strip = (first_strip + tile_strips).min(strips);
        let count = tile_rows.min(rows - first_row);
        let mut strip = Strip::new();
        let strip = strip.0.as_mut_ptr() as *mut f32;
        let mut lefts = [core::ptr::null::<f32>(); ROWS];
        let mut outputs = [core::ptr::null_mut::<f32>(); ROWS];
        let (mut line, mut column) = (first_row / columns, first_row % columns);
        for row in 0..count {
            lefts[row] =
                left.add(number * left_steps[0] + line * left_steps[1] + column * left_steps[2]);
            outputs[row] = output
                .add(number * output_steps[0] + line * output_steps[1] + column * output_steps[2]);
            column += 1;
            if column == columns {
                (line, column) = (line + 1, 0);
            }
        }
        for first in (0..depth).step_by(block) {
            let range = Range {
                first,
                count: block.min(depth - first),
            };
            let is_last = first + block >= depth;
            let limits = if is_last {
                after.limits()
            } else {
                (f32::NEG_INFINITY, f32::INFINITY)
            };
            for strip_number in first_strip..last_strip {
                let column = strip_number * COLUMNS;
                let here = (width - column).min(COLUMNS);
                right.unpack(number, strip_number, first, range.count, depth, here, strip);
                let bias = bias.filter(|_| is_last).map(|bias| bias.add(column));
                let ends = Ends {
                    is_first: first == 0,
                    bias,
                    limits,
                };
                let (most, loops) = loops(here.div_ceil(4), has_many_registers);
                let mut row = 0;
                while row < count {
                    let now = most.min(count - row);
                    let places: [*mut f32; 6] = core::array::from_fn(|r| {
                        if r < now {
                            outputs[row + r].add(column)
                        } else {
                            core::ptr::null_mut()
                        }
                    });
                    loops[now - 1](
                        lefts.as_ptr().add(row),
                        parts,
                        range,
                        strip,
                        places.as_ptr(),
                        ends,
                        here,
                    );
                    row += now;
                }
            }
        }
        if !matches!(after, After::Limits(..)) {
            let (from, to) = (first_strip * COLUMNS, (last_strip * COLUMNS).min(width));
            for &output in &outputs[..count] {
                after.apply(output.add(from), output.add(from), to - from);
            }
        }
    })
}

/// A convolution of each channel by itself
pub unsafe fn per_channel(reader: &mut Reader, tiles: &Tiles) -> bool {
    let [height, columns, width] = reader.array();
    let (input, input_steps) = (reader.place(), reader.array::<2>());
    let (output, output_steps) = (reader.place(), reader.array::<2>());
    let bias = reader.optional();
    let after = After::read(reader);
    let points = reader.list();
    let right = Right::read(reader);
    let (low, high) = after.limits();
    let (low, high) = (f32x4_splat(low), f32x4_splat(high));
    tiles.split(height, 1, |first, last| {
        let mut strip = Strip::new();
        let strip = strip.0.as_mut_ptr() as *mut f32;
        for column in (0..width).step_by(COLUMNS) {
            let here = (width - column).min(COLUMNS);
            right.unpack(
                0,
                column / COLUMNS,
                0,
                points.len(),
                points.len(),
                here,
                strip,
            );
            let bias: [v128; 4] = core::array::from_fn(|j| {
                bias.map_or(f32x4_splat(0.0), |bias| {
                    v128_load(bias.add(column + 4 * j).cast())
                })
            });
            for row in first..last {
                let mut input = input.add(row * input_steps[0] + column) as *const f32;
                let mut output = output.add(row * output_steps[0] + column);
                for _ in 0..columns {
                    let mut sums = [f32x4_splat(0.0); 4];
                    let mut weights = strip as *const f32;
                    if here == COLUMNS {
                        for &point in points {
                            for j in 0..4 {
                                let values = v128_load(input.add(point as usize + 4 * j).cast());
                                sums[j] =
                                    madd(values, v128_load(weights.add(4 * j).cast()), sums[j]);
                            }
                            weights = weights.add(COLUMNS);
                        }
                        for j in 0..4 {
                            v128_store(
                                output.add(4 * j).cast(),
                                f32x4_pmin(high, f32x4_pmax(low, f32x4_add(sums[j], bias[j]))),
                            );
                        }
                    } else {
                        for j in 0..here.div_ceil(4) {
                            for (k, &point) in points.iter().enumerate() {
                                let values = load(input.add(point as usize + 4 * j), here - 4 * j);
                                sums[j] = madd(
                                    values,
                                    v128_load(weights.add(k * COLUMNS + 4 * j).cast()),
                                    sums[j],
                                );
                            }
                            store(
                                output.add(4 * j),
                                f32x4_pmin(high, f32x4_pmax(low, f32x4_add(sums[j], bias[j]))),
                                here - 4 * j,
                            );
                        }
                    }
                    (input, output) = (input.add(input_steps[1]), output.add(output_steps[1]));
                }
            }
        }
        if !matches!(after, After::Limits(..)) {
            for row in first..last {
                for column in 0..columns {
                    let output = output.add(row * output_steps[0] + column * output_steps[1]);
                    after.apply(output, output, width);
                }
            }
        }
    })
}
